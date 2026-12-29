"""Verify SRAM board returns, routed timing and P2 stage comparisons."""
import argparse
import csv
import json
from statistics import mean
from collections import defaultdict
import zlib

from audit import REPORTS, save
from p1_models import ROOT
from step05_report import routed, ROOT as P0


def read_csv(name):
    with (REPORTS/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def collect(variant, suite, build, trial_count=2):
    vww=suite=='native'
    folder=P0 if vww else ROOT/suite
    board=folder/('board-'+variant+('-native' if vww else ''))
    plan=json.loads((folder/('native.json' if vww else 'plan.json')).read_text())
    log=(board/'uart.log').read_text()
    assert build['sha256']+' repeat='+str(trial_count) in log.lower() and 'BOOT=True' in log
    assert 'FreeRTOS V11.3.3 sram+yolo tick PASS' in log
    if vww:
        refs={r['name']:r for r in read_csv('npu_step05_rtl.csv') if r['mode']=='native'}
    elif suite in ('full','unary','mbv3','lite0'):
        refs={r.get('sample',r.get('probe')):r for r in read_csv('npu_p1_'+suite+'_rtl.csv')}
    else:
        refs={(r.get('probe') or r.get('sample') or r.get('case')):r
              for r in read_csv('npu_'+suite+'_rtl.csv')}
    assert set(refs)=={c['name'] for c in plan['cases']}
    for model in [plan,*plan['cases']]:
        for key in ('cmd','params','params2','image','rhs'):
            if not model.get(key):
                continue
            p=model[key]
            data=(folder/p['file']).read_bytes()
            assert len(data)==p['length'] and zlib.crc32(data)==p['crc']
            assert ('W {} addr=0x{:08X} bytes={} crc={:08X} PASS'.format(
                p['file'],0x30000000+p['offset'],len(data),p['crc'])) in log
    results=[]
    for case in plan['cases']:
        model=plan if vww else case
        name=case['name']
        # p2_real/p2_tiles with the reuse variant use different counters.
        # The RTL/reference data is regenerated for that separate suite.
        ref=refs[name]
        assert model['count']==int(ref['commands'])
        for trial in range(1,trial_count+1):
            stem=name+('-native' if vww else '-npu')+('' if trial==1 else f'-r{trial}')
            stats=json.loads((board/(stem+'.json')).read_text())
            raw=(board/(stem+'.raw')).read_bytes()
            assert raw==(folder/(name+'.gold')).read_bytes()
            assert len(raw)==sum(h['bytes'] for h in model['heads'])
            assert f'{stem} matched={len(raw)} bytes PASS' in log
            assert stats['rc']==0 and stats['status']==2 and stats['index']==model['count']-1
            assert stats['hz']==54000000 and stats['cycles']==stats['exec']+stats['fetch']+model['count']
            assert stats['reads']==int(ref['reads']) and stats['writes']==int(ref['writes'])
            results.append(dict(variant=variant,suite=suite,sample=name,trial=trial,
                                commands=model['count'],cycles=stats['cycles'],
                                ms=round(stats['cycles']/54000,6),reads=stats['reads'],
                                writes=stats['writes'],cpu_ticks=stats['cpu_ticks'],
                                cpu_ms=round(stats['cpu_ticks']/27000,6),
                                checked_bytes=len(raw),crc32=f'{zlib.crc32(raw):08X}'))
    (REPORTS/f'npu_{variant}_{suite}_uart.txt').write_text(log,encoding='utf8')
    if suite=='p2_final':
        by_name={c['name']:c for c in plan['cases']}
        for r in results:
            test=by_name[r['sample']]
            r.update(suite=test['suite'],sample=test['sample'])
    print(variant,suite,len(results),round(mean(r['ms'] for r in results),6),
          sum(r['checked_bytes'] for r in results),flush=True)
    return results


def summarize(rows,base):
    groups=defaultdict(list)
    for r in [*base,*rows]:
        groups[r['variant'],r['suite'],r['sample']].append(r)
    for (variant,suite,sample),group in groups.items():
        count=len(group)
        result=dict(variant=variant,suite=suite,sample=sample,trials=count,
                    commands=group[0]['commands'],
                    cycles=mean(int(r['cycles']) for r in group),
                    ms=round(mean(int(r['cycles']) for r in group)/54000,6),
                    reads=int(group[0]['reads']),writes=int(group[0]['writes']))
        if 'cpu_ticks' in group[0]:
            result['cpu_ms']=round(mean(int(r['cpu_ticks']) for r in group)/27000,6)
        yield result


def final_coverage(summary,variant):
    """Update the P1 fixed-shape comparison using the selected P2 bitstream."""
    board={(r['suite'],r['sample']):r for r in summary if r['variant']==variant}
    extra={
        'dense3_c256':('p2_reuse','DENSE3',next(
            r for r in read_csv('npu_p2_reuse_rtl.csv') if r['case']=='dense3_c256')),
        'softmax':('p2_softmax','SOFTMAX',next(
            r for r in read_csv('npu_p2_softmax_rtl.csv') if r['probe']=='softmax'))
    }
    original=read_csv('npu_p1_probes.csv')
    pipe={(r['suite'],r['probe']):r for r in read_csv('npu_p2_full_pipe_rtl.csv')} \
        if variant=='p2_full_pipe' else {}
    rows=[]
    for row in original:
        name=row['probe']
        entry=extra.get(name)
        suite=entry[0] if entry else 'full'
        stats=board.get((suite,name))
        assert stats is not None,(variant,suite,name)
        if entry:
            ref=entry[2]
            row['tiny_path_or_limit']=entry[1]
            row['commands']=ref['commands']
            row['cycles']=ref['cycles']
            row['reads']=ref['reads']
            row['writes']=ref['writes']
            row['elements']=ref['elements']
            row['unequal']=ref.get('litert_unequal',ref.get('unequal'))
            row['max_lsb']=ref.get('litert_max_lsb',ref.get('max_lsb'))
        simulation=pipe.get((suite,name))
        if simulation:
            assert int(simulation['reads'])==stats['reads'] and int(simulation['writes'])==stats['writes']
            row['cycles']=simulation['cycles']
            row['rtl_variant']=variant
        else:
            row['rtl_variant']='p2_reuse' if name=='dense3_c256' else 'p2_full' if name=='softmax' else 'p1_full'
        row.update(board_mean_cycles=stats['cycles'],board_ms=stats['ms'],variant=variant)
        assert row['commands'] and int(row['max_lsb'])<=1
        rows.append(row)
    assert len(rows)==20
    save('npu_p2_probes.csv',rows)
    coverage=read_csv('npu_p1_u55_ops.csv')
    for row in coverage:
        if row['operator']=='CONV_2D':
            row.update(scope='DENSE3 Cin≤1280，Cin≤452 的宽卷积可驻留权重组；3×3 SAME 可由SDK空间分块')
        if row['operator']=='SOFTMAX':
            row.update(evidence='单算子实测',path='SOFTMAX',scope='INT8 1×1×C，1≤C≤1280，固定 Q0.8 输出，表由输入尺度与 beta 生成')
    save('npu_p2_u55_ops.csv',coverage)


def main(suites,final,fit):
    builds={'p1_full':routed('p1_full')}
    all_rows=[]
    for pair in suites:
        variant,suite=pair.split(':')
        if variant not in builds:
            builds[variant]=routed(variant)
        all_rows.extend(collect(variant,suite,builds[variant]))
    for variant in fit:
        if variant not in builds:
            builds[variant]=routed(variant)
    baseline=[r for r in read_csv('npu_p1_board.csv') if r['variant']=='p1_full' and
              r['suite'] in ('native','full')]
    summary=list(summarize(all_rows,baseline))
    for variant,build in builds.items():
        rows=[r for r in summary if r['variant']==variant and r['suite']=='native']
        if rows:
            build['vww_ms']=round(mean(r['cycles'] for r in rows)/54000,6)
    order=['p1_full','p2_timing','p2_dense','p2_reuse','p2_full','p2_full_timed','p2_full_pipe']
    save('npu_p2_fpga.csv',[builds[v] for v in order if v in builds])
    save('npu_p2_board.csv',all_rows)
    save('npu_p2_compare.csv',summary)
    if final:
        final_coverage(summary,final)
    print('PASS',len(all_rows),'board returns',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('suites',nargs='+',help='variant:suite, e.g. p2_timing:native')
    p.add_argument('--final',help='P2 bitstream having all 20 fixed probes')
    p.add_argument('--fit',action='append',default=[],help='Include routed resource data for an additional build')
    args=p.parse_args()
    main(args.suites,args.final,args.fit)
