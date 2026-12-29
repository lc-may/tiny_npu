"""Reproduce the final 42-case pipeline regression from existing reference plans."""
import argparse
import shutil

from audit import save
from p1_models import ROOT
from step05_report import ROOT as P0

SUITES=('full','p2_reuse','p2_softmax','p2_lite0_softmax','mbv3','mbv2')
PHOTO='FudanPed00001'
DEST=ROOT/'p2_pipe_sim'


def run(compare):
    rows=[]
    for suite in SUITES:
        source=P0/'mbv2' if suite=='mbv2' else ROOT/suite
        paths=[source/(PHOTO+'.cmd')] if suite in ('p2_lite0_softmax','mbv3','mbv2') else sorted(source.glob('*.cmd'))
        folder=DEST/suite
        folder.mkdir(parents=True,exist_ok=True)
        for old in paths:
            p=folder/old.name
            if not compare:
                shutil.copyfile(old,p)
                for ext in ('.cmd.params','.cmd.params2','.cmd.rgbx','.cmd.rhs'):
                    data=old.with_suffix(ext)
                    if data.is_file():
                        shutil.copyfile(data,p.with_suffix(ext))
                continue
            assert p.read_bytes()==old.read_bytes()
            count,size,cycles,reads,writes=map(int,p.with_suffix('.cmd.stats').read_text().split())
            gold_path=P0/('mbv2_'+p.stem+'.gold') if suite=='mbv2' else old.with_suffix('.gold')
            gold=gold_path.read_bytes()
            raw=p.with_suffix('.cmd.tensors').read_bytes()
            old_count,_,prior,r,w=map(int,old.with_suffix('.cmd.stats').read_text().split())
            assert count==old_count and size==len(raw) and (reads,writes)==(r,w)
            assert raw[-len(gold):]==gold,p
            rows.append(dict(suite=suite,probe=p.stem,commands=count,cycles=cycles,ms=cycles/54000,
                             reference_cycles=prior,reads=reads,writes=writes,
                             final_checked_bytes=len(gold),all_tensor_bytes=size))
    if compare:
        assert len(rows)==42
        save('npu_p2_full_pipe_rtl.csv',rows)
        print('PASS',len(rows),'cases',sum(r['all_tensor_bytes'] for r in rows),'tensor bytes')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compare',action='store_true')
    run(p.parse_args().compare)
