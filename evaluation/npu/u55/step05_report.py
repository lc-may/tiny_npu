"""Validate the two bitstreams, routed timing and board return data before reporting."""
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

from audit import REPORTS, save
from step05 import ROOT

SOC = Path(__file__).resolve().parents[3]
OLD, NEW = 'post_overlap', 'same_upper'
PED = ROOT.parent/'ped'
records = []


def read_csv(name):
    with (REPORTS/name).open() as f:
        return list(csv.DictReader(f))


def routed(variant):
    folder = SOC/'fpga'/variant/'impl/pnr'
    base = folder/('tangnano20k_'+variant)
    pins = base.with_suffix('.rpt.txt').read_text()
    rpt = Path(str(base)+'_tr_content.html').read_text()
    timing = ' '.join(re.sub('<[^>]+>', ' ', rpt).split())
    def path_slack(kind):
        return float(re.search(kind+r' Paths Table Report.*?Data Delay 1 ([\d.-]+)',timing)[1])
    row = dict(variant=variant, sha256=hashlib.sha256(base.with_suffix('.fs').read_bytes()).hexdigest())
    for metric in ['Logic','Register','CLS','BSRAM','DSP']:
        row[metric]=re.search(r'^\s*'+metric+r'\s*\|\s*([\d./]+)',pins,re.M)[1]
    row.update(fmax_mhz=re.search(r'54\.000\(MHz\) ([\d.]+)\(MHz\)',timing)[1],
               setup_ns=path_slack('Setup'),hold_ns=path_slack('Hold'))
    assert min(row['setup_ns'],row['hold_ns'])>=0
    return row


def log_for(folder, variant, kind):
    text=(folder/'uart.log').read_text()
    assert builds[variant]['sha256'] in text.lower() and 'FreeRTOS V11.3.3 sram+yolo tick PASS' in text
    (REPORTS/f'npu_step05_{kind}_uart.txt').write_text(text)
    return text


def collect(model, variant, sample, count, stats, length):
    assert stats.get('status',2)==2 and stats.get('rc',0)==0 and stats.get('index',count-1)==count-1
    assert stats['hz']==54000000 and stats['cycles']==stats['exec']+stats['fetch']+count
    records.append(dict(model=model,variant=variant,sample=sample,commands=count,cycles=stats['cycles'],
                        reads=stats['reads'],writes=stats['writes'],checked_bytes=length,
                        ms=round(stats['cycles']/54000,6)))


def classifier(key):
    variant = OLD if key=='offset' else NEW
    folder = ROOT/f'board-{variant}-{key}'
    log = log_for(folder,variant,key)
    plan = json.loads((ROOT/f'{key}.json').read_text())
    if key in ('native','offset'):
        sim={r['name']:r for r in read_csv('npu_step05_rtl.csv') if r['mode']==key}
    else:
        sim={key+'_'+r['sample']:r for r in read_csv(f'npu_{key}_rtl.csv')}
    for part in [plan['params'],plan['cmd']]+[case['image'] for case in plan['cases']]:
        crc=f"crc={part['crc']:08X} PASS"
        assert any('W '+part['file']+' ' in line and crc in line for line in log.splitlines())
    for case in plan['cases']:
        name=case['name']
        for suffix in ('','-r2'):
            stem=f'{name}-{key}'+suffix
            stats=json.loads((folder/(stem+'.json')).read_text())
            raw=(folder/(stem+'.raw')).read_bytes()
            assert raw==(ROOT/(name+'.gold')).read_bytes()
            assert f'{stem} matched={len(raw)} bytes PASS' in log
            for metric in ('reads','writes'):
                assert stats[metric]==int(sim[name][metric])
            collect('VWW' if key in ('offset','native') else key,variant,stem,plan['count'],stats,len(raw))


def synthetic(variant):
    if variant==OLD:
        text=(REPORTS/'npu_dw_pw_full_post_overlap.txt').read_text()
    else:
        data=(ROOT/'full.log').read_bytes()
        text=data.decode('utf-16' if data.startswith(b'\xff\xfe') else 'utf-8-sig')
        text=text.replace('\r\n','\n')
        text=text[text.index('TN v1'):].strip()+'\n'
        (REPORTS/'npu_step05_full_uart.txt').write_text(text)
    assert text.count('LOGITS PASS count=1000')==3 and 'NPU PASS' in text
    runs=re.findall(r'^FULL54 (.*)$',text,re.M)
    assert len(runs)==3
    for idx,line in enumerate(runs):
        counters={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}
        counters.update(hz=counters['npu_hz'],reads=counters['rd_words'],writes=counters['wr_words'])
        collect('synthetic',variant,str(idx+1),54,counters,1000)


def detector(variant):
    if variant==OLD:
        text=(REPORTS/'npu_dw_pw_ped_post_overlap.txt').read_text()
    else:
        folder=PED/'board-same_upper-step05'
        text=log_for(folder,variant,'ped')
    runs=re.findall(r'^(\w+-silu(?:-r2)?) (rc=.*)$',text,re.M)
    assert len(runs)==6
    for stem,line in runs:
        if variant==NEW:
            raw=(folder/(stem+'.raw')).read_bytes()
            assert len(raw)==20580 and raw==(PED/(stem.split('-')[0]+'.gold')).read_bytes()
        assert f'{stem} matched=20580 bytes PASS' in text
        collect('ped',variant,stem,99,{k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)},20580)


if __name__=='__main__':
    builds={v:routed(v) for v in (OLD,NEW)}
    for variant in builds:
        print(builds[variant])
        synthetic(variant)
        detector(variant)
    for name in ('offset','native','resnet8','mbv2'):
        classifier(name)
    assert len(records)==50
    save('npu_step05_fpga.csv',list(builds.values()))
    save('npu_step05_board.csv',records)
    for model,variant in sorted(set((r['model'],r['variant']) for r in records)):
        rows=[r for r in records if r['model']==model and r['variant']==variant]
        times=[r['cycles']/54000 for r in rows]
        print(model,variant,len(times),round(mean(times),6),min(times),max(times))
