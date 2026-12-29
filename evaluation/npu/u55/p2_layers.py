"""P2 real ResNet50 convolution layers and spatial halo tiling.

The ResNet50 input activations are captured from the pinned original graph
on a real photo. The board runs the selected layers, which fit in SDRAM.
The tile suite runs the SDK tile loop on the board and independently
stitches RTL output from each packed tile for comparison.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from audit import DEST, MODELS, graph, save, shape, verified, weighted
from p1_cases import descriptor, make_plan, packet
from p1_models import ROOT
from p2_cases import DenseCase
from vww import BASE, SLOTS, q, quantized_weights

PHOTO = 'FudanPed00001'
RESNET = 'tfhub_tf2_resnet_50_imagenet_ptq'
MOBILE = 'tf2_mobilenet_v2_1.0_224_ptq'
A, B = SLOTS
TILE_X, TILE_Y = BASE + 0x100000, BASE + 0x200000


def pinned(name):
    spec = next(s for s in MODELS if s['name'] == name)
    data = (DEST / (name + '.tflite')).read_bytes()
    assert verified(spec, data)
    return data


def photo():
    return np.fromfile(DEST.parent / 'ped' / (PHOTO + '.rgbx'),
                       dtype=np.int8).reshape(224, 224, 4)[..., :3]


@dataclass
class Layer:
    name: str
    image: np.ndarray
    weights: np.ndarray
    quant: np.ndarray
    code: int
    step: int
    zx: int
    zy: int
    clip: tuple
    ref: np.ndarray
    model: str
    node: int

    @property
    def pads(self):
        h, w = self.image.shape[:2]
        return (1-int(self.step==2 and h%2==0), 1,
                1-int(self.step==2 and w%2==0), 1)

    @property
    def params(self):
        co = self.weights.shape[0]
        w = self.weights.reshape(co//4, 4, -1).transpose(0, 2, 1).tobytes()
        return w + np.asarray(self.quant, dtype='<i4').tobytes()

    def command(self, image, *, x=A, y=B, pads=None):
        h, w, ci = image.shape
        co = self.weights.shape[0]
        return descriptor(self.code,h,w,ci,co,step=self.step,
                          pads=self.pads if pads is None else pads,
                          x=x,y=y,weights=BASE,qparams=BASE+self.weights.size,
                          zeros=(self.zx,self.zy,0,self.zy),
                          flags=256,clip=self.clip)

    def packed_image(self, image):
        if self.code == 1:
            image = np.pad(image, ((0,0),(0,0),(0,1)), constant_values=self.zx)
        return image.tobytes()


def resnet_layers():
    data = pinned(RESNET)
    m,g,nodes = graph(data)
    it = Interpreter(model_content=data,experimental_preserve_all_tensors=True,
                     experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                     num_threads=4)
    it.allocate_tensors()
    inp=(photo().astype(np.int16)+128).astype(np.uint8)[None]
    it.set_tensor(it.get_input_details()[0]['index'],inp)
    it.invoke()
    for index in (38,67):
        kind,op = nodes[index]
        info = weighted(m,g,kind,op)
        assert kind=='CONV_2D' and info['kernel']=='3x3' and info['fused']=='RELU'
        tx,ty = g.Tensors(op.Inputs(0)),g.Tensors(op.Outputs(0))
        sx,zx=q(tx); sy,zy=q(ty)
        img=it.get_tensor(op.Inputs(0))[0]
        ref=it.get_tensor(op.Outputs(0))[0]
        co=ref.shape[-1]
        a,table=quantized_weights(m,g,op,14,co,sx,sy)
        step=int(info['stride'][0])
        yield Layer(f'resnet50_node{index}',img,a.reshape(co,3,3,img.shape[-1]),table,
                    14,step,zx,zy,(zy,127),ref,RESNET,index)


def rgb_layer():
    """320x256 RGB image and first eight actual MBV2 stem filters."""
    m,g,nodes=graph(pinned(MOBILE))
    kind,op=nodes[1]
    assert kind=='CONV_2D'
    tx,ty=g.Tensors(op.Inputs(0)),g.Tensors(op.Outputs(0))
    sx,zx=q(tx); sy,zy=q(ty)
    co=shape(ty)[-1]
    a,table=quantized_weights(m,g,op,1,co,sx,sy)
    p=photo()
    img=p[(np.arange(256)*224//256)[:,None],(np.arange(320)*224//320)[None,:]]
    weights=a[:8].reshape(8,3,3,3)
    clip=(zy,min(127,zy+round(6/sy)))
    quant=table[:8].astype(np.int64)
    ref=DenseCase('rgb320',img,weights,quant,2,zx,zy,clip).reference()
    return Layer('rgb_256x320_s2',img,weights,quant,1,2,zx,zy,clip,ref,MOBILE,1)


def dw_layer():
    """Odd dimensions, stride one and nonzero quantization zero points."""
    rng=np.random.default_rng(451)
    img=rng.integers(-128,128,(225,229,4),dtype=np.int8)
    weights=rng.integers(-7,8,(4,3,3),dtype=np.int8)
    zx,zy=-23,-12
    quant=np.array([[91,1,5],[-122,3,6],[0,1,4],[61,2,6]],dtype=np.int64)
    padded=np.pad(img.astype(np.int64)-zx,((1,1),(1,1),(0,0)))
    patches=np.lib.stride_tricks.sliding_window_view(padded,(3,3),axis=(0,1))
    value=((patches*weights).sum((-1,-2))+quant[:,0])*quant[:,1]
    denominator=1<<quant[:,2]
    out=np.sign(value)*((np.abs(value)+denominator//2)//denominator)+zy
    ref=np.clip(out,zy,90).astype(np.int8)
    return Layer('dw_225x229_s1',img,weights[...,None],quant,3,1,zx,zy,
                 (zy,90),ref,'synthetic',-1)


def load_sim(prefix):
    count,size,cycles,reads,writes=map(int,Path(str(prefix)+'.stats').read_text().split())
    raw=np.fromfile(str(prefix)+'.tensors',dtype=np.int8)
    assert count==1 and size==raw.size==4*writes
    return raw,cycles,reads,writes


def comparison(layer,raw):
    delta=np.abs(raw.astype(np.int16)-layer.ref.astype(np.int16))
    assert delta.max()<=1,(layer.name,delta.max(),delta.mean())
    return dict(elements=delta.size,unequal=int(np.count_nonzero(delta)),
                max_lsb=int(delta.max()),mae=float(delta.mean()))


def real(compare,variant):
    suite='p2_real' if variant=='dense' else 'p2_real_reuse'
    folder=ROOT/suite
    folder.mkdir(parents=True,exist_ok=True)
    plan,rows=[],[]
    for layer in resnet_layers():
        name,cmd,params=layer.name,layer.command(layer.image),layer.params
        prefix=folder/(name+'.cmd')
        if not compare:
            make_plan(folder,name,cmd,params,layer.packed_image(layer.image),B,layer.ref.tobytes())
            continue
        assert prefix.read_bytes()==cmd
        raw,cycles,reads,writes=load_sim(prefix)
        row=comparison(layer,raw.reshape(layer.ref.shape))
        plan.append(make_plan(folder,name,cmd,params,layer.packed_image(layer.image),B,raw.tobytes()))
        rows.append(dict(probe=name,model=layer.model,node=layer.node,commands=1,
                         h=layer.image.shape[0],w=layer.image.shape[1],ci=layer.image.shape[2],
                         co=layer.ref.shape[-1],cycles=cycles,reads=reads,writes=writes,**row))
        print(rows[-1],flush=True)
    if compare:
        save('npu_'+suite+'_rtl.csv',rows)
        (folder/'plan.json').write_text(json.dumps(dict(cases=plan),indent=2)+'\n')


def tile_parts(layer,tile_h,tile_w):
    """Match SDK pack/crop coordinates. No intermediate host image quantization."""
    h,w,ci=layer.image.shape
    oh,ow,_=layer.ref.shape
    pt,_,pl,_=layer.pads
    s=layer.step
    for oy in range(0,oh,tile_h):
        for ox in range(0,ow,tile_w):
            hh,ww=min(tile_h,oh-oy),min(tile_w,ow-ox)
            tile=np.full((s*hh+2,s*ww+2,ci),layer.zx,dtype=np.int8)
            top,left=s*oy-pt-(s-1),s*ox-pl-(s-1)
            y0,x0=max(top,0),max(left,0)
            y1,x1=min(top+tile.shape[0],h),min(left+tile.shape[1],w)
            tile[y0-top:y1-top,x0-left:x1-left]=layer.image[y0:y1,x0:x1]
            yield oy,ox,hh,ww,tile


def tiles(compare,variant,only_dw=False):
    suite='p2_tiles_dw' if only_dw else 'p2_tiles' if variant=='dense' else 'p2_tiles_reuse'
    folder=ROOT/suite
    parts=folder/'parts'
    parts.mkdir(parents=True,exist_ok=True)
    plan,rows=[],[]
    # Exercise an input exceeding 224 on both axes, and a real wide layer.
    cases=[(dw_layer(),113,109)] if only_dw else [(rgb_layer(),64,70),(next(resnet_layers()),7,6)]
    for layer,th,tw in cases:
        name,params=layer.name,layer.params
        stitched=np.empty_like(layer.ref)
        cycles=reads=writes=count=0
        for oy,ox,hh,ww,t in tile_parts(layer,th,tw):
            prefix=parts/f'{name}_{oy}_{ox}.cmd'
            cmd=layer.command(t,pads=(1,1,1,1))
            if not compare:
                prefix.write_bytes(cmd)
                Path(str(prefix)+'.params').write_bytes(params)
                Path(str(prefix)+'.rgbx').write_bytes(layer.packed_image(t))
            else:
                assert prefix.read_bytes()==cmd
                raw,c,r,w=load_sim(prefix)
                s=layer.step
                local=raw.reshape((t.shape[0]+s-1)//s,(t.shape[1]+s-1)//s,-1)
                stitched[oy:oy+hh,ox:ox+ww]=local[1:hh+1,1:ww+1]
                cycles+=c; reads+=r; writes+=w
            count+=1
        if compare:
            info=comparison(layer,stitched)
            cmd=layer.command(layer.image,x=TILE_X,y=TILE_Y)
            row=make_plan(folder,name,cmd,params,layer.packed_image(layer.image),
                          TILE_Y,stitched.tobytes())
            row.update(count=count,image=packet(folder,name+'.cmd.rgbx',TILE_X-BASE),
                       tile=dict(h=th,w=tw))
            plan.append(row)
            rows.append(dict(probe=name,model=layer.model,node=layer.node,commands=count,
                             h=layer.image.shape[0],w=layer.image.shape[1],ci=layer.image.shape[2],
                             co=layer.ref.shape[-1],tile_h=th,tile_w=tw,
                             cycles=cycles,reads=reads,writes=writes,**info))
            print(rows[-1],flush=True)
    if compare:
        save('npu_'+suite+'_rtl.csv',rows)
        (folder/'plan.json').write_text(json.dumps(dict(cases=plan),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('suite',choices=('real','tiles','tiles_dw'))
    p.add_argument('--variant',choices=('dense','reuse'),default='dense')
    p.add_argument('--compare',action='store_true')
    args=p.parse_args()
    if args.suite=='real':
        real(args.compare,args.variant)
    else:
        tiles(args.compare,args.variant,args.suite=='tiles_dw')
