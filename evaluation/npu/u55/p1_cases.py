"""INT8 comparison with the original Vela probe shapes, plus boundary cases."""
import argparse
import json
import struct

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from audit import save
from sdk.app.u55_models.tools.common import packet
from p1_models import ROOT
from probes import build, cases
from vww import BASE, SLOTS

A, B = SLOTS
STAGES = ['pool','dw5','lut','mul','full','unary']


def descriptor(code, h, w, ci, co, *, step=1, pads=(0,0,0,0), out=None, x=A, y=B,
               rhs=0, weights=0, qparams=0, zeros=(0,0,0,0), scales=(0,0,0,0),
               flags=0, clip=(-128,127)):
    oh,ow = out or ((h-1)//step+1,(w-1)//step+1)
    return struct.pack('<6I6H4B6bH4I', 0x01000000|(step<<16)|code|flags,
                       x,rhs,y,weights,qparams,h,w,ci,co,oh,ow,*pads,*zeros,*clip,0,*scales)


def probe(name):
    case = next(s for s in cases() if s[0]==name)
    ref = Interpreter(model_content=build(case), experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    ref.allocate_tensors()
    rng = np.random.default_rng(32)
    inputs=[]
    for t in ref.get_input_details():
        x = rng.integers(-128,128,t['shape'],dtype=np.int8)
        inputs.append(x)
        ref.set_tensor(t['index'],x)
    ref.invoke()
    return case,inputs,ref.get_tensor(ref.get_output_details()[0]['index'])


def pool_tests():
    for name,k,code in [('max3_s2',3,15),('avg2_s2',2,16)]:
        _,[x],ref = probe(name)
        cmd=descriptor(code,16,16,16,16,step=2,out=ref.shape[1:3],scales=(257*k,0,0,0))
        yield name,cmd,b'',x.tobytes(),ref.tobytes()
    for code in (15,16):
        for h,w,kh,kw,s in [(3,4,5,5,1),(8,9,3,3,2),(6,7,2,3,2),(5,4,1,5,1),(5,7,1,1,2)]:
            x=np.random.default_rng(12).integers(-128,128,(h,w,8),dtype=np.int8)
            x[:,:,0]=-128
            x[:,:,1]=127
            oh,ow=(h-1)//s+1,(w-1)//s+1
            ph,pw=max(0,(oh-1)*s+kh-h),max(0,(ow-1)*s+kw-w)
            pads=(ph//2,ph-ph//2,pw//2,pw-pw//2)
            ref=np.empty((oh,ow,8),dtype=np.int8)
            for i,j in np.ndindex(oh,ow):
                a,b=i*s-pads[0],j*s-pads[2]
                win=x[max(0,a):a+kh,max(0,b):b+kw].astype(np.float64)
                m=win.mean((0,1))
                ref[i,j]=win.max((0,1)) if code==15 else np.sign(m)*np.floor(abs(m)+0.5)
            cmd=descriptor(code,h,w,8,8,step=s,pads=pads,out=(oh,ow),scales=(256*kh+kw,0,0,0),
                           zeros=(-17,-17,0,-17))
            yield f'pool{code}_{kh}x{kw}_s{s}',cmd,b'',x.tobytes(),ref.tobytes()


def dw5_tests():
    case,[x],ref=probe('dw5')
    w=case[4][1][1].reshape(25,16).T
    def pack(a):
        return a.reshape(len(a)//4,4,-1).transpose(0,2,1).tobytes()
    cmd=descriptor(17,16,16,16,16,pads=(2,2,2,2),weights=BASE,qparams=BASE+w.size)
    yield 'dw5',cmd,pack(w)+struct.pack('<3I',0,1,7)*16,x.tobytes(),ref.tobytes()
    rng=np.random.default_rng(67)
    for h,w in [(9,10),(10,9),(10,10),(224,224)]:
        x=rng.integers(-128,128,(h,w,4),dtype=np.int8)
        weight=rng.integers(-7,8,(4,5,5),dtype=np.int8)
        pads=(1+h%2,2,1+w%2,2)
        padded=np.pad(x.astype(int)+7,((pads[0],2),(pads[2],2),(0,0)))
        windows=np.lib.stride_tricks.sliding_window_view(padded,(5,5),axis=(0,1))
        acc=(windows[::2,::2]*weight).sum((-1,-2))
        ref=np.clip(np.sign(acc)*((abs(acc)+16)//32),0,96).astype(np.int8)
        cmd=descriptor(17,h,w,4,4,step=2,pads=pads,weights=BASE,qparams=BASE+100,
                       flags=256,clip=(0,96),zeros=(-7,0,0,0))
        yield f'dw5_{h}x{w}',cmd,pack(weight)+struct.pack('<3I',0,1,5)*4,x.tobytes(),ref.tobytes()


def lut_tests():
    case,[x],ref=probe('hard_swish')
    it=Interpreter(model_content=build(case),experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    codes=np.arange(256,dtype=np.uint8).view(np.int8)
    it.set_tensor(it.get_input_details()[0]['index'],np.resize(codes,x.shape))
    it.invoke()
    table=it.get_tensor(it.get_output_details()[0]['index']).reshape(-1)[:256]
    cmd=descriptor(18,16,16,16,16,weights=BASE,qparams=BASE)
    yield 'hard_swish',cmd,table.tobytes(),x.tobytes(),ref.tobytes()
    for name,f,z in [('sigmoid',lambda r:256/(1+np.exp(-r)),-128),
                     ('tanh',lambda r:128*np.tanh(r),0),
                     ('leaky_relu',lambda r:16*np.maximum(r,r*0.125),-3)]:
        table=np.clip(np.rint(f((codes.astype(float)+11)/16))+z,-128,127).astype(np.int8)
        cmd=descriptor(18,4,4,16,16,weights=BASE,qparams=BASE,zeros=(-11,0,0,z))
        yield name,cmd,table.tobytes(),codes.tobytes(),table.tobytes()


def mul_tests():
    _,[x,r],ref=probe('mul_channel')
    c=16
    gate=0x30760000
    # Keep the original two independent LiteRT inputs. A zero-weight PW
    # materializes the second vector via its biases, outside the MUL itself.
    gap=descriptor(6,16,16,c,c,out=(1,1))
    pw=descriptor(2,1,1,c,c,x=B,y=gate,weights=BASE,qparams=BASE+c*c)
    params=bytes(c*c)+b''.join(struct.pack('<iII',int(v),1,0) for v in r.ravel())
    mul=descriptor(19,16,16,c,c,rhs=gate,scales=(1,4,1,0))
    yield 'mul_channel',gap+pw+mul,params,x.tobytes(),ref.tobytes()
    for mode,m,s in [(0,123456789,31),(2,1,5),(0,2147483647,0)]:
        cmd=descriptor(19,16,16,c,c,rhs=A,scales=(m,s,mode,0),zeros=(-17,0,41,3))
        lhs=x.astype(np.int64)
        p=(lhs+17)*((lhs if mode==0 else lhs.flat[0])-41)*m
        ref=np.clip(3+np.sign(p)*((np.abs(p)+(1<<s)//2)>>s),-128,127).astype(np.int8)
        yield f'mul_{mode}_s{s}',cmd,b'',x.tobytes(),ref.tobytes()
    # SE branch with a data-dependent gate: GAP -> PW -> ReLU -> PW ->
    # hard sigmoid LUT -> broadcast product. First 4 channels feed the bottleneck.
    reduce=descriptor(2,1,1,16,4,x=B,y=gate,weights=BASE,qparams=BASE+64,flags=256,clip=(0,127))
    expand=descriptor(2,1,1,4,16,x=gate,y=B,weights=BASE+112,qparams=BASE+176)
    lut=descriptor(18,1,1,16,16,x=B,y=gate,weights=BASE+368,qparams=BASE+368,zeros=(0,0,0,-128))
    mul=descriptor(19,16,16,16,16,rhs=gate,scales=(1,8,1,0),zeros=(0,0,-128,0))
    table=np.clip(np.rint(np.arange(256,dtype=np.uint8).view(np.int8).astype(float)*256/96),-128,127)
    params=np.eye(16,4,dtype=np.int8).tobytes()+struct.pack('<3I',0,1,0)*4
    params+=np.tile(3*np.eye(4,dtype=np.int8),(4,1)).tobytes()+struct.pack('<3I',0,1,0)*16
    params+=table.astype(np.int8).tobytes()
    v=x.astype(int).sum((0,1,2))[:4]
    idx=np.tile(np.minimum(127,3*((np.maximum(v,0)+128)//256)),4)
    p=x.astype(int)*(table[idx].astype(int)+128)
    ref=(np.sign(p)*((abs(p)+128)//256)).astype(np.int8)
    yield 'se',gap+reduce+expand+lut+mul,params,x.tobytes(),ref.tobytes()


def full_tests():
    """Re-run the original fixed shapes with independent binary inputs."""
    from tiny_probes import CODES, lower
    for case in cases():
        name=case[0]
        if name in ('dense3_c256','softmax'):
            continue
        _,xs,ref=probe(name)
        x=xs[0].tobytes()
        params=b''
        if name in ('rgb3_s2','dw3_s2'):
            cmd,params,x,_,_=lower(case)
            cmd=cmd[:64]
            struct.pack_into('<I',cmd,0,0x01020000|CODES[name])
            struct.pack_into('<2H4B',cmd,32,8,8,0,1,0,1)
            params=params[:(27+12)*8 if name=='rgb3_s2' else (9+12)*16]
        elif name in ('add','concat','mul_channel'):
            code={'add':4,'concat':9,'mul_channel':19}[name]
            scales=(1,4,1,0) if code==19 else (1,0,1,0) if code==4 else (0,0,0,0)
            cmd=descriptor(code,16,16,16,ref.shape[-1],rhs=0x30610000,scales=scales)
        elif name in CODES:
            cmd,params,x,_,_=lower(case)
        elif name=='bilinear2':
            # With both coordinate flags false, even samples coincide with
            # X, odd samples are midpoints. Exclude the trailing padded tap.
            cmd=descriptor(8,16,16,16,16,y=0x30610000,out=(32,32))
            cmd+=descriptor(16,32,32,16,16,x=0x30610000,pads=(0,1,0,1),scales=(514,0,0,0))
        else:
            group={'avg2_s2':pool_tests,'max3_s2':pool_tests,'dw5':dw5_tests,'hard_swish':lut_tests}
            yield next(test for test in group[name]() if test[0]==name)
            continue
        yield name,cmd,params,x,ref.tobytes()


def make_plan(folder,name,cmd,params,image,gold_address,expected):
    for ext,data in [('.cmd',cmd),('.cmd.params',params),('.cmd.rgbx',image),('.gold',expected)]:
        (folder/(name+ext)).write_bytes(data)
    row=dict(name=name,count=len(cmd)//64,cmd=packet(folder,name+'.cmd',0x750000),
             image=packet(folder,name+'.cmd.rgbx',A-BASE),
             heads=[dict(address=gold_address,bytes=len(expected),stride=1)])
    if params:
        row['params']=packet(folder,name+'.cmd.params',0)
    return row


def run(stage,compare):
    folder=ROOT/stage
    folder.mkdir(exist_ok=True,parents=True)
    tests={'pool':pool_tests,'dw5':dw5_tests,'lut':lut_tests,'mul':mul_tests,'full':full_tests}
    if stage=='unary':
        from p1_unary import tests as unary_tests
        tests['unary']=lambda: unary_tests(descriptor,BASE)
    plan,rows=[],[]
    for name,cmd,params,image,ref in tests[stage]():
        output=struct.unpack_from('<I',cmd,len(cmd)-64+12)[0]
        rhs=stage=='full' and name in ('add','concat','mul_channel')
        if rhs:
            binary=probe(name)[1][1].tobytes()
            path=folder/(name+'.cmd.rhs')
            if compare:
                assert path.read_bytes()==binary
            else:
                path.write_bytes(binary)
        if not compare:
            make_plan(folder,name,cmd,params,image,output,ref)
            continue
        for ext,data in [('.cmd',cmd),('.cmd.params',params),('.cmd.rgbx',image)]:
            assert (folder/(name+ext)).read_bytes()==data
        count,size,cycles,reads,writes=map(int,(folder/(name+'.cmd.stats')).read_text().split())
        raw=(folder/(name+'.cmd.tensors')).read_bytes()
        assert count==len(cmd)//64 and size==len(raw)==4*writes
        out=raw[-((len(ref)+3)//4*4):]
        diff=np.abs(np.frombuffer(out[:len(ref)],np.int8).astype(int)-np.frombuffer(ref,np.int8))
        assert diff.max()<= int(stage=='full' or name in ('dw5','mul_channel')),(name,diff.max())
        rows.append(dict(probe=name,commands=count,cycles=cycles,reads=reads,writes=writes,
                         elements=diff.size,unequal=int((diff!=0).sum()),max_lsb=int(diff.max())))
        row=make_plan(folder,name,cmd,params,image,output,out)
        if rhs:
            row['rhs']=packet(folder,path.name,0x610000)
        plan.append(row)
    if compare:
        (folder/'plan.json').write_text(json.dumps(dict(cases=plan),indent=2)+'\n')
        save('npu_p1_'+stage+'_rtl.csv',rows)
        print('PASS',stage,len(rows),'cases',sum(r['elements'] for r in rows),'bytes')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=STAGES)
    parser.add_argument('--compare',action='store_true')
    args=parser.parse_args()
    run(args.stage,args.compare)
