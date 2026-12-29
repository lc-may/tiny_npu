"""Compile fixed-quantization INT8 unary functions into 256-entry LUTs.

No sample values are used to choose the mapping. A fresh permutation of all
codes verifies the packed lookup and the per-channel table selector.
"""
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from probes import build, tensor

KINDS='ABS NEG EXP LOGISTIC TANH LEAKY_RELU PRELU RELU RELU6 RELU_N1_TO_1 RELU_0_TO_1 GELU HARD_SWISH QUANTIZE RSQRT LOG'.split()
SHAPE=(1,4,4,16)


def unary(kind):
    opts,attrs={'LEAKY_RELU':('LeakyReluOptions',dict(Alpha=0.125)),
                'GELU':('GeluOptions',dict(Approximate=False))}.get(kind,(None,{}))
    # Use nonnegative inputs for the two domain-restricted operations.
    # Zero follows the reference kernel's saturation convention.
    zx=-128 if kind in ('RSQRT','LOG') else 0
    sy,zy={'LOGISTIC':(1/256,-128),'TANH':(1/128,0),'QUANTIZE':(0.13,12)}.get(kind,(1/16,0))
    inputs=[tensor(SHAPE,zp=zx)]
    if kind=='PRELU':
        inputs.append(tensor((1,),np.array([2],dtype=np.int8)))
    case=(kind,'','',kind,inputs,tensor(SHAPE,scale=sy,zp=zy),opts,attrs)
    it=Interpreter(model_content=build(case),experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    def apply(x):
        it.set_tensor(it.get_input_details()[0]['index'],x.reshape(SHAPE))
        it.invoke()
        return it.get_tensor(it.get_output_details()[0]['index']).reshape(-1)
    codes=np.arange(256,dtype=np.uint8).view(np.int8)
    table=apply(codes)
    x=np.random.default_rng(91).permutation(codes)
    return zx,zy,table,x,apply(x)


def tests(descriptor,base):
    tables,images,refs=[],[],[]
    for kind in KINDS:
        zx,zy,t,x,ref=unary(kind)
        cmd=descriptor(18,4,4,16,16,weights=base,qparams=base,zeros=(zx,0,0,zy))
        yield kind.lower(),cmd,t.tobytes(),x.tobytes(),ref.tobytes()
        tables.append(t)
        images.append(x)
        refs.append(ref)
    # Stress all 16 independent tables with the same code at each pixel.
    cmd=descriptor(18,16,16,16,16,weights=base,qparams=base,scales=(16,0,0,0))
    yield ('lut16',cmd,np.stack(tables).tobytes(),np.stack(images,1).tobytes(),np.stack(refs,1).tobytes())
