"""Fixed-quantization INT8 Softmax, compared with LiteRT and a Q20 oracle."""
import argparse
import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from audit import save
from p1_cases import descriptor, make_plan, probe
from p1_models import ROOT
from probes import build, tensor
from vww import BASE, SLOTS

A,B=SLOTS
FOLDER=ROOT/'p2_softmax'


def samples():
    case,[x],reference=probe('softmax')
    yield 'softmax',x.ravel(),float(case[4][0][2]),0,reference.ravel()
    rng=np.random.default_rng(28012)
    for n,s,z,name in [(1,.125,0,'single'),(3,.25,-31,'tail3'),
                       (10,1/16,0,'equal'),(17,.0625,77,'tail17'),
                       (257,.125,-20,'tail257'),(1000,.03125,-128,'classes1000'),
                       (1280,.125,0,'classes1280')]:
        x=rng.integers(-128,128,n,dtype=np.int8)
        if name=='equal':
            x[:]=3
        if name=='single':
            x[:]=-128
        if name=='tail3':
            x[:]=[-128,127,127]
        case=(name,'','','SOFTMAX',[tensor((1,n),scale=s,zp=z)],
              tensor((1,n),None,1/256,-128),'SoftmaxOptions',dict(Beta=1.0))
        it=Interpreter(model_content=build(case),
                       experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
        it.allocate_tensors()
        it.set_tensor(it.get_input_details()[0]['index'],x[None])
        it.invoke()
        ref=it.get_tensor(it.get_output_details()[0]['index']).ravel()
        yield name,x,s,z,ref


def run(compare):
    FOLDER.mkdir(parents=True,exist_ok=True)
    plan,rows=[],[]
    for name,x,s,z,ref in samples():
        n=len(x)
        table=np.rint((1<<20)*np.exp(-np.arange(256)*s)).astype('<u4')
        # Positive Q20 weights and an exact half-up integer division.
        e=table[int(x.max())-x.astype(int)].astype(np.int64)
        total=int(e.sum())
        expected=np.clip((256*e+total//2)//total-128,-128,127).astype(np.int8)
        tail=(-n)%4
        image=np.pad(x,(0,tail),constant_values=127).tobytes()
        gold=np.pad(expected,(0,tail),constant_values=-128)
        cmd=descriptor(20,1,1,n,n,weights=BASE,qparams=BASE,zeros=(z,-128,0,-128))
        prefix=FOLDER/(name+'.cmd')
        if not compare:
            make_plan(FOLDER,name,cmd,table.tobytes(),image,B,gold.tobytes())
            continue
        count,size,cycles,reads,writes=map(int,Path(str(prefix)+'.stats').read_text().split())
        raw=np.fromfile(str(prefix)+'.tensors',np.int8)
        assert np.array_equal(raw,gold)
        assert reads==256+3*((n+3)//4) and writes==(n+3)//4
        assert count==1 and size==raw.size
        diff=np.abs(raw[:n].astype(int)-ref.astype(int))
        assert diff.max()<=1,(name,diff.max())
        row=dict(probe=name,channels=n,commands=1,cycles=cycles,reads=reads,writes=writes,
                 elements=n,unequal=int(np.count_nonzero(diff)),max_lsb=int(diff.max()))
        rows.append(row)
        plan.append(make_plan(FOLDER,name,cmd,table.tobytes(),image,B,raw.tobytes()))
        print(row,flush=True)
    if compare:
        save('npu_p2_softmax_rtl.csv',rows)
        (FOLDER/'plan.json').write_text(json.dumps(dict(cases=plan),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compare',action='store_true')
    run(p.parse_args().compare)
