"""Static INT8 lowering of the pinned Arm MobileNetV3-Small mixed graph.

All calibration runs ahead of inference. Neither intermediate LiteRT tensors nor
per-image scales enter a board packet. Only the three FP activations without an
adjacent quantizer need calibration. See p1_cnn.py for the original FP oracle.
"""
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from ethosu.vela.tflite.AddOptions import AddOptions

from audit import ACTS, DEST, OPTIONS, TYPES, graph, shape
from p1_models import fixture
from public_cnn import A, B, C, ratio
from vww import CASES, q, quantized_weights, sequence

CALIBRATION=[f'FudanPed{i:05d}' for i in (11,16,21,26,31,36)]
INPUT_SCALE, INPUT_ZERO = 0.02, -15


def preprocess(image):
    # Fixed ImageNet RGB normalization on both paths. Preserve letterbox.
    rgb=(image[:,:,:3].astype(np.float32)+128)/255
    x=((rgb-[0.485,0.456,0.406])/[0.229,0.224,0.225]).astype(np.float32)
    out=np.zeros_like(image)
    out[:,:,:3]=np.clip(np.rint(x/INPUT_SCALE)+INPUT_ZERO,-128,127).astype(np.int8)
    return out,x.transpose(2,0,1)[None].copy()


def calibrate(data):
    assert not set(CALIBRATION).intersection(CASES)
    it=Interpreter(model_content=data,experimental_preserve_all_tensors=True,
                   experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    bounds={i:(np.inf,-np.inf) for i in [77,78,305]}
    for name in CALIBRATION:
        image=np.fromfile(DEST.parent/'ped'/(name+'.rgbx'),dtype=np.int8).reshape(224,224,4)
        _,x=preprocess(image)
        it.set_tensor(it.get_input_details()[0]['index'],x)
        it.invoke()
        for idx,(lo,hi) in bounds.items():
            z=it.get_tensor(idx)
            axes=None if idx==305 else (0,1,2)
            bounds[idx]=np.minimum(lo,z.min(axis=axes)),np.maximum(hi,z.max(axis=axes))
    # Recenter each Conv output in its own bias. There is no spatial padding
    # between that convolution and its LUT. The following DW *does* need one
    # common exact zero for border taps, with per-channel scales folded into M.
    lo,hi=bounds[77]
    scale=np.maximum((hi-lo)/255,1e-8)
    center=lo+128*scale
    lo,hi=bounds[78]
    zero=-80
    post=np.maximum(np.maximum(-lo/(128+zero),hi/(127-zero)),1e-8)
    lo,hi=bounds[305]
    return {77:(scale,0),78:(post,zero),305:((hi-lo)/255,round(-128-255*lo/(hi-lo)))},center


def lower():
    data=fixture('mbv3')
    m,g,nodes=graph(data)
    assert len(nodes)==187 and g.Outputs(0)==311
    calibrated,center=calibrate(data)
    t=g.Tensors
    def const(idx,typ='<f4'):
        return np.frombuffer(m.Buffers(t(idx).Buffer()).DataAsNumpy(),dtype=typ)
    def spec(idx):
        if idx==75:
            return INPUT_SCALE,INPUT_ZERO
        return calibrated[idx] if idx in calibrated else q(t(idx))
    def dims(idx):
        s=shape(t(idx))
        return s[1:] if len(s)==4 else (1,1,s[-1])
    def attr(cls,op):
        a=cls()
        u=op.BuiltinOptions()
        if u:
            a.Init(u.Bytes,u.Pos)
        return a
    def table(src,dst,fn):
        sx,zx=spec(src)
        sy,zy=spec(dst)
        r=np.arange(256,dtype=np.uint8).view(np.int8).astype(float)-zx
        if src==77:
            r=r*sx[:,None]+center[:,None]
            sy=sy[:,None]
        else:
            r=r*sx
        return np.clip(np.rint(fn(r)/sy)+zy,-128,127).astype(np.int8).tobytes()
    def stem(op,code,co,sx,sy):
        w=const(op.Inputs(1)).astype(float)
        w=w.reshape(-1,co).T if code==3 else w.reshape(co,-1)
        sw=np.abs(w).max(axis=1)/127
        sw[sw==0]=1e-8
        a=np.rint(w/sw[:,None]).astype(np.int8)
        bias=const(op.Inputs(2))-(center if code==1 else 0.)
        b=np.rint(bias/(sx*sw)).astype(np.int64)
        assert np.all(abs(b)+np.abs(a.astype(int)).sum(1)*255 < (1<<31))
        return a,np.array([(bias,*ratio(factor)) for bias,factor in zip(b,sw*sx/sy)])
    # The pinned graph uses explicit symmetric padding before strided layers.
    # PAD and RESHAPE change metadata only. Fold FP arithmetic between
    # quantizers into one LUT, and SUM plus reciprocal into GAP + rescale.
    alias={}
    steps=[]
    def push(code,src,dst,*,rhs=None,join=None,stride=1,**opts):
        h,w,ci=dims(src) if src>=0 else (1,1,dims(dst)[2])
        sx,zx=spec(src if src>=0 else pooled_from)
        sy,zy=spec(dst if dst>=0 else src)
        co=dims(dst)[2] if dst>=0 else ci
        if dst>=0:
            assert dims(dst)[:2]==((h-1)//stride+1,(w-1)//stride+1)
        steps.append((i,src,dst,rhs,join,(code,h,w,ci,co,stride,zx,zy),opts))
    i=1
    while i<len(nodes):
        kind,op=nodes[i]
        x,y=op.Inputs(0),op.Outputs(0)
        src=alias.get(x,x)
        if kind in ('RESHAPE','DEQUANTIZE','PAD'):
            if kind=='PAD':
                p=const(op.Inputs(1),'<i4')
                assert list(p)==[0,0,p[2],p[2],p[2],p[2],0,0] and p[2] in (1,2)
            if kind=='RESHAPE':
                assert q(t(x))==q(t(y)) and dims(src)==dims(y)
            alias[y]=src
        elif kind in OPTIONS:
            a=attr(OPTIONS[kind],op)
            step=1 if kind=='FULLY_CONNECTED' else a.StrideH()
            side=1 if kind=='FULLY_CONNECTED' else shape(t(op.Inputs(1)))[1]
            code=(7 if kind=='FULLY_CONNECTED' else 17 if side==5 else 3
                  if kind=='DEPTHWISE_CONV_2D' else 1 if side==3 else 2)
            if i==5:
                alias[y]=81
                y=81
                i+=1
            sx,_=spec(src)
            sy,zy=spec(y)
            co=dims(y)[2]
            weights,quant=(stem(op,code,co,sx,sy) if i<=6 else
                           quantized_weights(m,g,op,code,co,sx,sy))
            act=ACTS[a.FusedActivationFunction()] if op.BuiltinOptions() else 'NONE'
            assert act in ('NONE','RELU')
            clip=act=='RELU' and zy!=-128
            push(code,src,y,stride=step,weights=weights,quant=quant,relu=clip)
        elif kind=='HARD_SWISH' or (kind=='ADD' and TYPES[t(y).Type()]=='FLOAT32'):
            if kind=='HARD_SWISH':
                fn=lambda x:x*np.clip(x+3,0,6)/6
                if i+1<len(nodes) and nodes[i+1][0]=='QUANTIZE':
                    i+=1
                    alias[y]=nodes[i][1].Outputs(0)
                    y=alias[y]
            else:
                assert ACTS[attr(AddOptions,op).FusedActivationFunction()]=='RELU6'
                assert const(op.Inputs(1))[0]==3 and nodes[i+1][0]=='MUL'
                assert np.isclose(const(nodes[i+1][1].Inputs(1))[0],1/6)
                assert nodes[i+2][0]=='QUANTIZE'
                i+=2
                y=nodes[i][1].Outputs(0)
                fn=lambda x:np.clip(x+3,0,6)/6
            push(18,src,y,lut=table(src,y,fn))
        elif kind=='SUM':
            assert list(const(op.Inputs(1),'<i4'))==[2,1]
            assert nodes[i+1][0]=='MUL' and nodes[i+2][0]=='QUANTIZE'
            assert np.isclose(const(nodes[i+1][1].Inputs(1))[0],1/np.prod(dims(src)[:2]))
            pooled_from=src
            push(6,src,-i)
            y=nodes[i+2][1].Outputs(0)
            push(18,-i,y,lut=table(src,y,lambda x:x))
            i+=2
        elif kind in ('MUL','ADD'):
            rhs=op.Inputs(1)
            if kind=='MUL':
                src,rhs=rhs,src
                assert dims(rhs)==(1,1,dims(src)[2])
            else:
                assert dims(src)==dims(rhs)
            sx,zx=spec(src)
            sr,zr=spec(rhs)
            sy,_=spec(y)
            scales=(*ratio(sx*sr/sy),1,0) if kind=='MUL' else (*ratio(sx/sy),*ratio(sr/sy))
            push(19 if kind=='MUL' else 4,src,y,rhs=rhs,join=(zx,zr,scales))
        else:
            raise ValueError((i,kind))
        i+=1

    # Live shortcuts, SE input and pooled vectors can coexist. Use the
    # compact 64 KiB slots first, keeping full-size slots for large features.
    emit,cmd,params,layers=sequence()
    live={75:A}
    last={v:j for j,(_,x,_,r,*_) in enumerate(steps) for v in (x,r) if v is not None}
    schedule=[]
    for j,(node,src,dst,rhs,join,args,opts) in enumerate(steps):
        code,h,w,ci,co,step,zx,zy=args
        size=co if code==6 else ((h-1)//step+1)*((w-1)//step+1)*co
        slots=list(range(0x30760000,0x30800000,65536)) if size<=65536 else []
        out=next(a for a in slots+[A,B,C] if a not in live.values())
        residual=None if rhs is None else (live[rhs],*join)
        emit(*args,dst,addresses=(live[src],out),residual=residual,**opts)
        assert layers[-1][1]==size
        tensor=dst if dst not in calibrated else -1000-dst
        layers[-1]=(tensor,*layers[-1][1:])
        schedule.append(dict(cmd=j,node=node,opcode=code,tensor=dst,x=hex(live[src]),
                             y=hex(out),rhs=hex(live[rhs]) if rhs is not None else '-',bytes=size))
        for v in {src,rhs}-{None}:
            if last[v]==j:
                del live[v]
        live[dst]=out
    assert list(live)==[311]
    return data,cmd,params,layers,out,schedule
