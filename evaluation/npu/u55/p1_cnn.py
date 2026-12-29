"""End-to-end P1 classifier tests for pinned TFLite exports, through logits."""
import argparse
import json
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from audit import DEST, save
from p1_models import ROOT, SOURCES
from p1_cases import packet
from public_cnn import compile_graph, A
from vww import BASE, CASES


def run(key,compare,softmax=False):
    suite='p2_lite0_softmax' if softmax else key
    assert not softmax or key=='lite0'
    folder=ROOT/suite
    folder.mkdir(parents=True,exist_ok=True)
    extra=bytearray()
    if key=='lite0':
        data,cmd,params,layers,out,schedule=compile_graph(key,extra=extra,with_softmax=softmax)
    else:
        from p1_mbv3 import lower
        data,cmd,params,layers,out,schedule=lower()
    it=Interpreter(model_content=data,experimental_preserve_all_tensors=True,
                   experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    picinfo=it.get_input_details()[0]
    samples,errors,results=[],[],[]
    for name in CASES[:3]:
        rgbx=np.fromfile(DEST.parent/'ped'/(name+'.rgbx'),dtype=np.int8).reshape(224,224,4)
        if key=='lite0':
            inp=(rgbx[None,:,:,:3].astype(np.int16)+128).astype(np.uint8)
        else:
            from p1_mbv3 import preprocess
            rgbx,inp=preprocess(rgbx)
        files={'.cmd':cmd,'.cmd.params':params,'.cmd.rgbx':rgbx.tobytes()}
        if extra:
            files['.cmd.params2']=extra
        for suffix,content in files.items():
            path=folder/(name+suffix)
            if not compare:
                path.write_bytes(content)
            else:
                assert path.read_bytes()==content
        if not compare:
            continue
        it.set_tensor(picinfo['index'],inp)
        it.invoke()
        trace=np.fromfile(folder/(name+'.cmd.tensors'),dtype=np.int8)
        count,size,cycles,reads,writes=map(int,(folder/(name+'.cmd.stats')).read_text().split())
        assert trace.size==size==4*writes and count==len(layers)
        cursor=0
        for i,(tensor,length,_) in enumerate(layers):
            raw=trace[cursor:cursor+length]
            cursor+=length
            if tensor<0:
                continue
            ref=it.get_tensor(tensor).ravel()
            assert ref.dtype==np.int8 and ref.size==length
            diff=np.abs(raw.astype(np.int16)-ref)
            errors.append(dict(sample=name,cmd=i,tensor=tensor,elements=length,
                               unequal=int(np.count_nonzero(diff)),max_lsb=int(diff.max()),
                               mae=round(float(diff.mean()),6)))
        assert cursor==size and ref.size==raw.size==1000
        raw.tofile(folder/(name+'.gold'))
        samples.append(dict(name=name,count=count,cmd=packet(folder,name+'.cmd',0x750000),
                            image=packet(folder,name+'.cmd.rgbx',A-BASE),
                            heads=[dict(address=out,bytes=len(raw),stride=1)]))
        top=lambda x: set(map(int,np.argsort(-x.astype(int),kind='stable')[:5]))
        results.append(dict(sample=name,commands=count,params=len(params),params2=len(extra),
                            cycles=cycles,reads=reads,writes=writes,ref_top1=int(ref.argmax()),
                            rtl_top1=int(raw.argmax()),top5_common=len(top(raw)&top(ref)),
                            max_lsb=int(diff.max()),mae=round(float(diff.mean()),6)))
        print(key,results[-1])
    if compare:
        f=CASES[0]+'.cmd.params'
        plan=dict(model=key,params=packet(folder,f,0),cases=samples)
        if extra:
            plan['params2']=packet(folder,f+'2',0x630000)
        (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        for label,rows in [('schedule',schedule),('lite',errors),('rtl',results)]:
            prefix='npu_'+suite if softmax else 'npu_p1_'+key
            save(f'{prefix}_{label}.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=SOURCES)
    p.add_argument('--compare',action='store_true')
    p.add_argument('--softmax',action='store_true')
    args=p.parse_args()
    run(args.key,args.compare,args.softmax)
