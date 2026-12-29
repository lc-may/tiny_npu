"""Lower the two same_upper classifiers and the P1 EfficientNet-Lite0 export.

This intentionally narrow frontend defaults to logits. With `with_softmax=True`
it emits P2 Softmax using the model's quantization and beta. UINT8 boundary
encoding is outside the NPU. Every arithmetic op must have an explicit lowering.
"""
from pathlib import Path
import sys
import argparse
import json
import struct
from collections import Counter

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from ethosu.vela.tflite.AddOptions import AddOptions

# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .audit import ACTS, DEST, MODELS, OPTIONS, SLOT, TYPES, graph, save, shape, verified, weighted
from .common import STEP05_ROOT as ROOT, packet, write_vectors
from .vww import BASE, CASES, SLOTS, q, quantized_weights, sequence, softmax_table

MODELS_BY_KEY = {'resnet8': 'pretrainedResnet_quant', 'mbv2': 'tf2_mobilenet_v2_1.0_224_ptq'}
A, B = SLOTS
C = B+SLOT


def ratio(value):
    """Largest legal fractional shift for the positive 31-bit scale field."""
    for shift in range(31, -1, -1):
        mul = int(round(value*(1 << shift)))
        if 0 < mul < 1 << 31:
            return mul, shift
    raise ValueError(f'Unsupported scale {value}')


def compile_graph(key, *, extra=None, with_softmax=False):
    if key=='lite0':
        from .p1_models import fixture
        data=fixture(key)
        assert extra is not None and not extra
    else:
        spec = next(s for s in MODELS if s['name']==MODELS_BY_KEY[key])
        data = (DEST/(spec['name']+'.tflite')).read_bytes()
        if not verified(spec, data):
            raise ValueError('Run fetch.py before converting classifiers')
    m, g, nodes = graph(data)
    uses = Counter(op.Inputs(j) for _, op in nodes for j in range(op.InputsLength()))
    tensor = g.Tensors
    # One command produces one tensor. Negative IDs are temporary NPU-only values.
    steps, alias = [], {}
    image = g.Inputs(0)
    for i, (kind, op) in enumerate(nodes):
        x, y = op.Inputs(0), op.Outputs(0)
        if kind == 'SOFTMAX':
            assert i == len(nodes)-1 or (i == len(nodes)-2 and nodes[-1][0]=='QUANTIZE')
            logits = alias.get(x,x)
            if with_softmax:
                _,zx=q(tensor(x))
                sy,zy=q(tensor(y))
                classes=shape(tensor(x))[-1]
                assert sy==1/256 and zy==-128
                table=softmax_table(op, tensor(x), tensor(y))
                steps.append(dict(node=i,code=20,src=logits,dst=y,rhs=None,
                                  h=1,w=1,ci=classes,co=classes,stride=1,zx=zx,zy=zy,
                                  opts=dict(lut=table)))
                logits=y
            break
        if kind == 'QUANTIZE':
            a, b = tensor(x), tensor(y)
            assert i==0 and TYPES[a.Type()]=='UINT8' and TYPES[b.Type()]=='INT8'
            assert a.Quantization().Scale(0)==q(b)[0] and a.Quantization().ZeroPoint(0)-128==q(b)[1]
            image=y
            continue
        tx, ty = tensor(x), tensor(y)
        (sx,zx), (sy,zy) = q(tx), q(ty)
        if kind == 'RESHAPE':
            assert q(tx)==q(ty) and shape(tx)==(1,1,1,shape(ty)[-1])
            alias[y]=alias.get(x,x)
            continue
        _,h,w,ci = shape(tx) if len(shape(tx))==4 else (1,1,1,shape(tx)[-1])
        co = shape(ty)[-1]
        src = alias.get(x,x)
        dst = y
        tmp = -1-i

        def push(code, source, target, *, rhs=None, step=1, ih=h, iw=w, channels=co,
                 zero=zy, **opts):
            steps.append(dict(node=i, code=code, src=source, dst=target, rhs=rhs,
                              h=ih, w=iw, ci=ci, co=channels, stride=step, zx=zx, zy=zero, opts=opts))

        if kind in OPTIONS:
            info = weighted(m, g, kind, op)
            code = {'CONV3':1, 'PW':2, 'DW':3, 'FC':7, 'DENSE3':14}[info['path']]
            step = int(info['stride'][0])
            if key=='lite0' and code==3 and info['kernel']=='5x5':
                assert info['dilation']=='1x1' and info['rejected_by']=='kernel' and ci==co
                code=17
            elif code==2 and (h,w)==(1,1) and co%4:
                # FC has an explicit tail mask, unlike the 1x1 PW opcode.
                assert info['rejected_by']=='align4' and step==1
                code=7
            elif code==2 and step==2:
                # Even coordinates: center tap in a conventional symmetric p1 window.
                assert info['rejected_by']=='stride'
                select = np.zeros((ci,9),dtype=np.int8)
                select[:,4] = 1
                push(3,src,tmp,step=2,channels=ci,zero=zx,weights=select,quant=np.tile([0,1,0],(ci,1)))
                src, h, w, step = tmp, (h+1)//2, (w+1)//2, 1
            else:
                assert info['rejected_by'] in ('-', 'same_upper')
            a, table = quantized_weights(m,g,op,code,co,sx,sy)
            act = info['fused']
            assert act in ('NONE','RELU','RELU6')
            # ReLU is already implied when the output INT8 lower endpoint represents 0.
            clip = None
            if act == 'RELU6' or (act=='RELU' and zy!=-128):
                assert code in (1,2,3,17)
                clip = (zy, min(127, zy+round(6/sy)) if act=='RELU6' else 127)
            push(code, src, dst, step=step, ih=h, iw=w, weights=a, quant=table,
                 same_upper=(code in (1,3,14,17)), relu=clip is not None, clip=clip)
        elif kind=='ADD':
            r = op.Inputs(1)
            sr,zr = q(tensor(r))
            assert shape(tx)==shape(tensor(r))==shape(ty)
            attr=op.BuiltinOptions()
            if attr:
                cfg=AddOptions()
                cfg.Init(attr.Bytes,attr.Pos)
                act=ACTS[cfg.FusedActivationFunction()]
                assert act=='NONE' or (act=='RELU' and zy==-128)
            prev = steps[-1]
            if (prev['code']==2 and prev['dst']==r and uses[r]==1 and
                    not prev['opts']['relu'] and prev['rhs'] is None):
                # Merge projection PW + ADD. Scale and saturate PW before joining the shortcut.
                prev.update(dst=y, rhs=src, zy=zy, join=(zr,zx,(*ratio(sr/sy),*ratio(sx/sy))))
            else:
                push(4,src,y,rhs=r)
                steps[-1]['join']=(zx,zr,(*ratio(sx/sy),*ratio(sr/sy)))
        elif kind in ('AVERAGE_POOL_2D','MEAN'):
            assert shape(ty)==(1,1,1,ci)
            if kind=='MEAN':
                axes = tensor(op.Inputs(1))
                assert set(np.frombuffer(m.Buffers(axes.Buffer()).DataAsNumpy(),dtype='<i4'))=={1,2}
            push(6,src,y if q(tx)==q(ty) else tmp,zero=zx)
            if q(tx)!=q(ty):
                # Mean is rounded in the input domain. ADD then rescales one operand,
                # with a zero multiplier on the second copy. This can introduce double rounding.
                push(4,tmp,y,ih=1,iw=1,rhs=tmp)
                steps[-1]['join']=(zx,zx,(*ratio(sx/sy),0,0))
        else:
            raise ValueError(f'Unhandled {i} {kind}')
    else:
        raise ValueError('Missing output boundary')

    # Static liveness. Never overwrite even the last-use source. The P1 path
    # reserves part of C for constants and has additional compact scratch slots.
    last = {s[k]: i for i,s in enumerate(steps) for k in ('src','rhs') if s[k] is not None}
    live = {image:A}
    emit, cmd, params, layers = sequence()
    schedule=[]
    for i,s in enumerate(steps):
        src, dst, rhs = s['src'], s['dst'], s['rhs']
        slots=(A,B,C)
        if key=='lite0':
            # Reserve C+128 KiB..LIST for four whole PW layers. Keep the
            # short skip tensor in C so expansion and depthwise use A/B.
            if s['node'] in (42,43,57,58):
                s['opts']['bank']=(C+0x20000,extra,0x30750000)
            size=np.prod(shape(tensor(dst))) if dst>=0 else s['ci']
            if size>0x20000:
                slots=(A,B)
            elif last.get(dst,i)>i+1:
                # Consecutive residual joins can require two simultaneously
                # live shortcuts. The small ones also fit extended slots.
                slots=(0x30760000,0x30770000,C,A,B) if size<=65536 else (C,A,B)
        out = next((a for a in slots if a not in live.values()),None)
        if out is None:
            raise ValueError(f'No free tensor slot at node {s["node"]}')
        join = None if rhs is None else (live[rhs],*s['join'])
        emit(s['code'],s['h'],s['w'],s['ci'],s['co'],s['stride'],s['zx'],s['zy'],dst,
             addresses=(live[src],out), residual=join, **s['opts'])
        if key=='lite0' and out==C:
            assert layers[-1][1]<=0x20000
        schedule.append(dict(cmd=i, node=s['node'], opcode=s['code'], tensor=dst, x=hex(live[src]),
                             y=hex(out), rhs=hex(live[rhs]) if rhs is not None else '-',
                             bytes=layers[-1][1]))
        for arg in {src,rhs} - {None}:
            if last[arg]==i:
                del live[arg]
        live[dst]=out
    assert list(live)==[logits] and len(cmd)==len(layers)*64
    return data,cmd,params,layers,live[logits],schedule


def run(key, compare):
    data, cmd, params, layers, out, schedule = compile_graph(key)
    (ROOT/key).mkdir(exist_ok=True, parents=True)
    interp = Interpreter(model_content=data, experimental_preserve_all_tensors=True,
                         experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    interp.allocate_tensors()
    info = interp.get_input_details()[0]
    _,h,w,c = map(int,info['shape'])
    assert h==w and c==3
    sample = ((2*np.arange(h)+1)*224)//(2*h)
    summary, errors, cases = [], [], []
    for name in CASES[:3]:
        photo = np.fromfile(DEST.parent/'ped'/(name+'.rgbx'),dtype=np.int8).reshape(224,224,4)
        rgbx = photo[sample[:,None],sample[None,:],:]
        stem = f'{key}/{name}'
        if not compare:
            write_vectors(ROOT, stem, cmd, params, rgbx.tobytes())
            continue
        path = ROOT/(stem+'.cmd')
        assert path.read_bytes()==cmd and path.with_suffix('.cmd.params').read_bytes()==params
        assert path.with_suffix('.cmd.rgbx').read_bytes()==rgbx.tobytes()
        inp = rgbx[None,:,:,:3].copy()
        if info['dtype']==np.uint8:
            inp = (inp.astype(np.int16)+128).astype(np.uint8)
        interp.set_tensor(info['index'],inp)
        interp.invoke()
        trace = np.fromfile(path.with_suffix('.cmd.tensors'),dtype=np.int8)
        count,size,cycles,reads,writes = map(int,path.with_suffix('.cmd.stats').read_text().split())
        assert trace.size==size==4*writes and count==len(layers)
        cursor=0
        for i,(tensor,length,_) in enumerate(layers):
            raw = trace[cursor:cursor+length]
            cursor+=length
            if tensor<0:
                continue
            ref = interp.get_tensor(tensor).ravel()
            values = raw[:ref.size]
            assert ref.dtype==np.int8 and length-ref.size in (0,1,2,3)
            diff = np.abs(values.astype(np.int16)-ref)
            errors.append(dict(sample=name,cmd=i,tensor=tensor,elements=ref.size,
                               unequal=int(np.count_nonzero(diff)),max_lsb=int(diff.max()),
                               mae=round(float(diff.mean()),6)))
        assert cursor==size and ref.size==(10 if key=='resnet8' else 1001)
        raw.tofile(ROOT/f'{key}_{name}.gold')
        cases.append(dict(name=key+'_'+name,image=packet(ROOT, stem+'.cmd.rgbx',A-BASE)))
        summary.append(dict(sample=name,commands=count,params=len(params),cycles=cycles,reads=reads,
                            writes=writes,classes=ref.size,ref_top1=int(ref.argmax()),
                            rtl_top1=int(values.argmax()),max_lsb=int(diff.max()),
                            mae=round(float(diff.mean()),6)))
        print(key,summary[-1])
    if compare:
        first=f'{key}/{CASES[0]}.cmd'
        plan = dict(model=key, count=count, cmd=packet(ROOT, first,0x750000), params=packet(ROOT, first+'.params',0),
                    heads=[dict(address=out,bytes=len(raw),stride=1)], cases=cases)
        (ROOT/f'{key}.json').write_text(json.dumps(plan,indent=2)+'\n')
        save(f'npu_{key}_schedule.csv',schedule)
        save(f'npu_{key}_lite.csv',errors)
        save(f'npu_{key}_rtl.csv',summary)
    else:
        print(key, len(layers), 'commands',len(params),'parameter bytes')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--model',choices=list(MODELS_BY_KEY))
    args = parser.parse_args()
    for key in ([args.model] if args.model else MODELS_BY_KEY):
        run(key,args.compare)
