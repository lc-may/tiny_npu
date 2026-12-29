"""Audit routed bitstreams, UART logs, tensors and fixed-shape probe coverage."""
import json
import zlib
from statistics import mean
from collections import Counter

from audit import REPORTS, save
from p1_models import ROOT
from step05_report import routed, read_csv, ROOT as P0


STAGES=['pool','dw5','lut','mul','full']
SUITES=[(s,s) for s in STAGES]+[('mul','lite0'),('full','mbv3'),('full','lite0'),
                               ('full','unary')]+[(s,'native') for s in STAGES]


def check_suite(stage,suite,build):
    variant='p1_'+stage
    vww=suite=='native'
    root=P0 if vww else ROOT/suite
    folder=root/('board-'+variant+('-native' if vww else ''))
    log=(folder/'uart.log').read_text()
    assert build['sha256']+' repeat=2' in log.lower() and 'BOOT=True' in log
    assert 'FreeRTOS V11.3.3 sram+yolo tick PASS' in log
    plan=json.loads((root/('native.json' if vww else 'plan.json')).read_text())
    if vww:
        refs={r['name']:r for r in read_csv('npu_step05_rtl.csv') if r['mode']=='native'}
    else:
        refs={r.get('sample',r.get('probe')):r for r in read_csv(f'npu_p1_{suite}_rtl.csv')}
    assert set(refs)=={p['name'] for p in plan['cases']}
    for p in [plan,*plan['cases']]:
        for key in ('cmd','params','params2','image','rhs'):
            if not p.get(key):
                continue
            packet=p[key]
            b=(root/packet['file']).read_bytes()
            assert zlib.crc32(b)==packet['crc'] and len(b)==packet['length']
            line='W {} addr=0x{:08X} bytes={} crc={:08X} PASS'.format(
                packet['file'],0x30000000+packet['offset'],len(b),packet['crc'])
            assert line in log, line
    for case in plan['cases']:
        name=case['name']
        ref=refs[name]
        model=plan if vww else case
        count=model['count']
        assert count==int(ref['commands'])
        for trial in (1,2):
            stem=name+('-native' if vww else '-npu')+('' if trial==1 else '-r2')
            stats=json.loads((folder/(stem+'.json')).read_text())
            raw=(folder/(stem+'.raw')).read_bytes()
            assert raw==(root/(name+'.gold')).read_bytes()
            assert len(raw)==sum(h['bytes'] for h in model['heads'])
            assert f'{stem} matched={len(raw)} bytes PASS' in log
            assert stats['rc']==0 and stats['status']==2 and stats['index']==count-1
            assert stats['hz']==54000000 and stats['cycles']==stats['exec']+stats['fetch']+count
            assert all(stats[k]==int(ref[k]) for k in ['reads','writes'])
            yield dict(variant=variant,suite=suite,sample=name,trial=trial,commands=count,
                       cycles=stats['cycles'],ms=round(stats['cycles']/54000,6),
                       reads=stats['reads'],writes=stats['writes'],checked_bytes=len(raw),
                       crc32=f'{zlib.crc32(raw):08X}')
    (REPORTS/f'npu_p1_{stage}_{suite}_uart.txt').write_text(log)


def probes(rows):
    sim={r['probe']:r for r in read_csv('npu_p1_full_rtl.csv')}
    paths=dict(rgb3_s2='CONV3',dw3_s2='DW',dw5='DW5',mul_channel='MUL',
               hard_swish='LUT',avg2_s2='AVGPOOL',max3_s2='MAXPOOL',bilinear2='UP2+AVGPOOL')
    for old in read_csv('cnn_u55_probes.csv'):
        name=old['probe']
        assert old['vela_graph']=='ethos-u'
        row={k:old[k] for k in ['probe','op','inputs','output','vela_graph']}
        row['baseline']=old['tiny_mapping']
        row['tiny_path_or_limit']=paths.get(name,old['tiny_path_or_limit'])
        if name in sim:
            data=sim[name]
            samples=[r for r in rows if r['suite']=='full' and r['sample']==name]
            assert len(samples)==2 and int(data['max_lsb'])<=1
            row.update(data,board_mean_cycles=mean(r['cycles'] for r in samples),
                       board_ms=round(mean(r['ms'] for r in samples),6))
        yield row


def main():
    builds={s:routed('p1_'+s) for s in STAGES}
    rows=[]
    for stage,suite in SUITES:
        checked=list(check_suite(stage,suite,builds[stage]))
        rows.extend(checked)
        print(stage,suite,len(checked),round(mean(r['ms'] for r in checked),6),
              sum(r['checked_bytes'] for r in checked))
    save('npu_p1_board.csv',rows)
    base=routed('same_upper')
    baseline=[r for r in read_csv('npu_step05_board.csv') if r['variant']=='same_upper' and r['model']=='VWW']
    for variant in [base,*builds.values()]:
        group=baseline if variant is base else [r for r in rows if r['variant']==variant['variant'] and r['suite']=='native']
        assert len(group)==10 and all(int(r['commands'])==29 for r in group)
        variant['vww_ms']=round(mean(int(r['cycles']) for r in group)/54000,6)
    save('npu_p1_fpga.csv',[base,*builds.values()])
    table=list(probes(rows))
    assert Counter(r.get('commands') for r in table)=={'1':16,'2':2,None:2}
    save('npu_p1_probes.csv',table)
    print('PASS',len(rows),'board returns checked')


if __name__=='__main__':
    main()
