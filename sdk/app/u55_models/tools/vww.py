"""Experimental lowering of just the pinned MLCommons VWW graph to TinyNPU ABI v1.

The 'offset' path implements TF SAME on even stride-2 inputs without RTL changes.
The deliberately incorrect 'symmetric' path is a negative control only.
"""
from pathlib import Path
import sys
import argparse
import hashlib
import struct

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from ethosu.vela.tflite.SoftmaxOptions import SoftmaxOptions

# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .audit import DEST, MODELS, OPTIONS, PARAMS, SLOT, TYPES, graph, save, shape, verified, weighted

SPEC = next(s for s in MODELS if s['name'] == 'vww_96_int8')
MODEL = DEST/(SPEC['name']+'.tflite')
OUT = DEST/'vww'
BASE = 0x30000000
SLOTS = [BASE+PARAMS, BASE+PARAMS+SLOT]
CASES = ['FudanPed00001', 'FudanPed00006', 'PennPed00002', 'black', 'noise']


def inputs(name):
    if name == 'noise':
        return np.random.default_rng(55).integers(-128, 128, (96, 96, 3), dtype=np.int8)
    if name == 'black':
        return np.full((96, 96, 3), -128, dtype=np.int8)
    rgbx = np.fromfile(DEST.parent/'ped'/(name+'.rgbx'), dtype=np.int8).reshape(224, 224, 4)
    sample = ((2*np.arange(96)+1)*224)//192
    return rgbx[sample[:, None], sample[None, :], :3]


def q(t):
    assert TYPES[t.Type()] == 'INT8' and t.Quantization().ScaleLength() == 1
    return t.Quantization().Scale(0), t.Quantization().ZeroPoint(0)


def sequence():
    """ABI emitter for fixed probes and classifiers. Defaults to ping-pong A/B."""
    params, commands, layers = bytearray(), bytearray(), []

    def emit(code, h, w, ci, co, stride, zx, zy, output, weights=None, quant=None, relu=False,
             same_upper=False, *, addresses=None, residual=None, clip=None, bank=None, lut=None):
        spatial = code in (1, 3, 14, 17)
        radius = 2 if code==17 else int(spatial)
        if same_upper:
            assert spatial and stride in (1, 2)
            pads = (radius-int(stride==2 and h%2==0),radius,radius-int(stride==2 and w%2==0),radius)
        else:
            pads = (radius,)*4
        n = len(layers)
        k = {1:27,2:ci,3:9,4:0,5:0,6:0,7:ci,8:0,9:0,14:ci*9,17:25,18:0,19:0,20:0}[code]
        oh, ow = (1, 1) if code == 6 else ((h+stride-1)//stride, (w+stride-1)//stride)
        if code == 8:
            oh, ow = h*2, w*2
        oc = (co+3)//4*4
        assert h*w*((ci+3)//4*4) <= SLOT and oh*ow*oc <= SLOT
        wp = qp = 0
        if code==18:
            assert len(lut)==256 or (len(lut)==4096 and ci==co==16)
            assert len(params)+len(lut)<=PARAMS
            wp=qp=BASE+len(params)
            params.extend(lut)
        if code==20:
            assert ci==co and h==w==stride==1 and zy==-128
            assert len(lut)==1024 and len(params)+1024<=PARAMS
            wp=qp=BASE+len(params)
            params.extend(lut)
        if k:
            assert weights.shape == (co, k) and quant.shape == (co, 3)
            start,store,end = (BASE,params,BASE+PARAMS) if bank is None else bank
            wp = start+len(store)
            aligned = np.zeros((oc, k), dtype=np.int8)
            aligned[:co] = weights
            store.extend(aligned.reshape(-1, 4, k).transpose(0, 2, 1).tobytes())
            qp = start+len(store)
            table = np.zeros((oc, 3), dtype='<i4')
            table[:co] = quant
            store.extend(table.tobytes())
            assert start+len(store)<=end
        flags = (1 << 24) | (stride << 16) | (int(relu) << 8) | code
        rhs = SLOTS[n % 2] if code in (4, 9) else 0  # second input equals first in these probes
        scales = (1, 0, 1, 0) if code == 4 else (0, 0, 0, 0)
        if code==18 and len(lut)==4096:
            scales=(16,0,0,0)
        lo, hi = (0, 96) if code == 5 else (zy if relu else -128, 127)
        src, dst = (SLOTS[n % 2], SLOTS[1-n % 2]) if addresses is None else addresses
        zm, zr = zy, 0
        if clip is not None:
            lo, hi = clip
        if residual is not None:
            # For PW+ADD the quantizer produces zm first. Only the final ADD uses zy.
            assert code in (2, 4, 19) and not relu
            if code == 2:
                flags |= 1 << 9
            rhs, zm, zr, scales = residual
        assert src != dst and dst != rhs
        commands.extend(struct.pack('<6I6H4B6bH4I', flags, src, rhs, dst,
                                    wp, qp, h, w, ci, co, oh, ow, *pads,
                                    zx, zm, zr, zy, lo, hi, 0, *scales))
        layers.append((output, oh*ow*oc, oh*ow*k*co))
    return emit, commands, params, layers


def quantized_weights(m, g, op, code, co, sx, sy):
    """Pack symmetric INT8 kernels and choose one Q31 coefficient per OC."""
    weight = g.Tensors(op.Inputs(1))
    bias = g.Tensors(op.Inputs(2))
    assert TYPES[weight.Type()] == 'INT8' and TYPES[bias.Type()] == 'INT32'
    assert not np.any(weight.Quantization().ZeroPointAsNumpy())
    a = np.frombuffer(m.Buffers(weight.Buffer()).DataAsNumpy(), dtype=np.int8)
    a = a.reshape(-1, co).T if code in (3,17) else a.reshape(co, -1)
    b = np.frombuffer(m.Buffers(bias.Buffer()).DataAsNumpy(), dtype='<i4')
    scales = weight.Quantization().ScaleAsNumpy().astype(np.float64)*sx
    np.testing.assert_allclose(scales, bias.Quantization().ScaleAsNumpy(), rtol=2e-5)
    multipliers = np.broadcast_to(np.rint(scales/sy*(1 << 31)), (co,))
    # The ABI permits zero. Verify the full accumulator range rounds to zero in that case.
    bound = np.abs(b.astype(np.int64))+np.abs(a.astype(np.int64)).sum(axis=1)*255
    assert np.all(bound < (1 << 31))
    assert np.all((multipliers > 0) | (bound*scales/sy < 0.5))
    assert (multipliers < (1 << 31)).all()
    table = np.stack([b, multipliers, np.full(co, 31)], axis=1)
    return a, table


def softmax_table(op, x, y):
    """Convert the actual TFLite Softmax beta and input scale to the Q20 LUT."""
    cfg = SoftmaxOptions()
    opt = op.BuiltinOptions()
    cfg.Init(opt.Bytes, opt.Pos)
    sx, _ = q(x)
    assert q(y) == (1/256, -128)
    assert 0 < cfg.Beta() and np.isfinite(cfg.Beta())
    return np.rint((1 << 20)*np.exp(-np.arange(256)*sx*cfg.Beta())).astype('<u4').tobytes()


def lower(mode, *, with_softmax=False):
    if mode not in ('offset', 'symmetric', 'native'):
        raise ValueError(mode)
    data = MODEL.read_bytes()
    if not verified(SPEC, data):
        raise ValueError('Requires original vww_96_int8.tflite')
    m, g, nodes = graph(data)
    pos = g.Inputs(0)
    emit, commands, params, layers = sequence()

    for i, (kind, op) in enumerate(nodes):
        assert op.Inputs(0) == pos
        pos = op.Outputs(0)
        x, y = g.Tensors(op.Inputs(0)), g.Tensors(pos)
        (sx, zx), (sy, zy) = q(x), q(y)
        if kind == 'SOFTMAX':
            assert i == len(nodes)-1
            if with_softmax:
                classes = shape(x)[-1]
                emit(20, 1, 1, classes, classes, 1, zx, zy, pos,
                     lut=softmax_table(op, x, y))
            break
        if kind == 'RESHAPE':
            assert q(x) == q(y) and shape(x) == (1, 1, 1, 256) and shape(y) == (1, 256)
            continue
        if kind == 'AVERAGE_POOL_2D':
            assert q(x) == q(y) and shape(x) == (1, 3, 3, 256) and shape(y) == (1, 1, 1, 256)
            emit(6, 3, 3, 256, 256, 1, zx, zy, pos)
            continue
        assert kind in OPTIONS
        info = weighted(m, g, kind, op)
        assert info['rejected_by'] in ('-', 'same_upper') and info['fused'] in ('NONE', 'RELU')
        code = {'CONV3': 1, 'PW': 2, 'DW': 3, 'FC': 7}[info['path']]
        _, h, w, ci = (1, 1, 1, 256) if code == 7 else shape(x)
        co = shape(y)[-1]
        a, table = quantized_weights(m, g, op, code, co, sx, sy)
        down = info['stride'] == '2x2'
        fix = down and mode == 'offset'
        if down:
            assert info['pad_tblr'] == '0x1x0x1' and h % 2 == w % 2 == 0
        emit(code, h, w, ci, co, 2 if down and not fix else 1, zx, zy,
             None if fix else pos, a, table, info['fused'] == 'RELU',
             same_upper=(mode == 'native' and down))
        if fix:
            # Keep (2y+1,2x+1) after the stride-1 convolution, with unit requantization.
            pick = np.zeros((co, 9), dtype=np.int8)
            pick[:, 8] = 1
            emit(3, h, w, co, co, 2, zy, zy, pos, pick, np.tile([0, 1, 0], (co, 1)))
    assert len(commands) == 64*len(layers)
    assert len(layers) == (34 if mode == 'offset' else 29) + int(with_softmax)
    return commands, params, layers, nodes


def run(compare, cases):
    OUT.mkdir(exist_ok=True)
    rows, details = [], []
    if compare:
        ref = Interpreter(model_path=str(MODEL), experimental_preserve_all_tensors=True,
                          experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
        ref.allocate_tensors()
    for mode in ['offset', 'symmetric']:
        cmd, params, layers, nodes = lower(mode)
        for name in cases:
            x = inputs(name)
            rgbx = np.pad(x, ((0, 0), (0, 0), (0, 1))).tobytes()
            path = OUT/f'{mode}_{name}.cmd'
            if not compare:
                path.write_bytes(cmd)
                path.with_suffix('.cmd.params').write_bytes(params)
                path.with_suffix('.cmd.rgbx').write_bytes(rgbx)
                continue
            assert path.read_bytes() == cmd and path.with_suffix('.cmd.params').read_bytes() == params
            assert path.with_suffix('.cmd.rgbx').read_bytes() == rgbx
            ref.set_tensor(ref.get_input_details()[0]['index'], x[None])
            ref.invoke()
            raw = np.fromfile(path.with_suffix('.cmd.tensors'), dtype=np.int8)
            steps, size, cycles, reads, writes = map(int, path.with_suffix('.cmd.stats').read_text().split())
            assert size == raw.size and steps == len(layers)
            cursor, diffs = 0, []
            for pos, length, _ in layers:
                rtl = raw[cursor:cursor+length]
                cursor += length
                if pos is None:
                    continue
                gold = ref.get_tensor(pos).ravel()
                rtl = rtl[:gold.size]
                delta = np.abs(gold.astype(np.int16)-rtl)
                diffs.append(delta)
                node = next(i for i, (_, op) in enumerate(nodes) if op.Outputs(0) == pos)
                details.append(dict(mode=mode, sample=name, node=node, op=nodes[node][0],
                                    elements=delta.size, unequal=int(np.count_nonzero(delta)),
                                    mae=round(float(delta.mean()), 6), max_lsb=int(delta.max())))
            assert cursor == raw.size and len(diffs) == 29 and node == 29 and gold.size == 2
            d = np.concatenate(diffs)
            rows.append(dict(mode=mode, sample=name, commands=steps, parameter_bytes=len(params),
                             mac=sum(a[2] for a in layers), cycles=cycles, read_words=reads,
                             write_words=writes, compared_elements=d.size, unequal=int(np.count_nonzero(d)),
                             mae=round(float(d.mean()), 6), max_lsb=int(d.max()), logits_ref=' '.join(map(str,gold)),
                             logits_rtl=' '.join(map(str,rtl)), top1_equal=int(gold.argmax()==rtl.argmax()),
                             input_sha256=hashlib.sha256(rgbx).hexdigest()))
            print(mode, name, cycles, 'LiteRT', gold, 'RTL', rtl, 'MAE', rows[-1]['mae'])
    if compare:
        save('cnn_vww.csv', rows)
        save('cnn_vww_nodes.csv', details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare', action='store_true')
    run(parser.parse_args().compare, CASES)
