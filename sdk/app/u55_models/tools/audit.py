"""Compare original TFLite weighted-op geometry with TinyNPU v1, inspect Vela output.

This is not an importer. No quantization, tiling or offload is inferred from geometry.
"""
import sys
import csv
from collections import Counter
from math import prod
from pathlib import Path

import numpy as np
from ethosu.vela.tflite.ActivationFunctionType import ActivationFunctionType
from ethosu.vela.tflite.BuiltinOperator import BuiltinOperator
from ethosu.vela.tflite.Conv2DOptions import Conv2DOptions
from ethosu.vela.tflite.DepthwiseConv2DOptions import DepthwiseConv2DOptions
from ethosu.vela.tflite.FullyConnectedOptions import FullyConnectedOptions
from ethosu.vela.tflite.Model import Model
from ethosu.vela.tflite.Padding import Padding
from ethosu.vela.tflite.TensorType import TensorType

# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .fetch import DEST, HERE, MODELS, verified

from .common import REPORTS
REPORTS.mkdir(parents=True, exist_ok=True)
SLOT = 0x140000
PARAMS = 0x390000
CONFIG = 'Ethos_U55_High_End_Embedded'
OPTIONS = {'CONV_2D': Conv2DOptions, 'DEPTHWISE_CONV_2D': DepthwiseConv2DOptions,
           'FULLY_CONNECTED': FullyConnectedOptions}


def names(cls):
    return {v: k for k, v in vars(cls).items() if isinstance(v, int)}


OPS, TYPES, ACTS = map(names, (BuiltinOperator, TensorType, ActivationFunctionType))


def graph(data):
    m = Model.GetRootAs(data, 0)
    if m.SubgraphsLength() != 1:
        raise ValueError('Expected one subgraph per fixture')
    g = m.Subgraphs(0)
    nodes = []
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        code = m.OperatorCodes(op.OpcodeIndex())
        kind = OPS[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        if kind == 'CUSTOM':
            kind = code.CustomCode().decode()
        nodes.append((kind, op))
    return m, g, nodes


def count_string(items):
    return ' '.join(f'{k}={v}' for k, v in sorted(Counter(items).items())) or '-'


def shape(tensor):
    return tuple(map(int, tensor.ShapeAsNumpy()))


def dims(s):
    return 'x'.join(map(str, s))


def pad_pair(n, k, stride, dilation, same):
    total = max(((n-1)//stride)*stride + (k-1)*dilation+1-n, 0) if same else 0
    return total//2, total-total//2


def centered_range(model, w, dw):
    # Check the actual values. A UINT8 zero point alone does not tell us if recentering fits.
    dtype = {'INT8': np.int8, 'UINT8': np.uint8}[TYPES[w.Type()]]
    a = np.frombuffer(model.Buffers(w.Buffer()).DataAsNumpy(), dtype=dtype).reshape(shape(w))
    zp = np.array(w.Quantization().ZeroPointAsNumpy(), dtype=np.int32)
    if zp.size > 1:
        assert w.Quantization().QuantizedDimension() == (a.ndim-1 if dw else 0)
        if not dw:
            zp = zp.reshape((-1,)+(1,)*(a.ndim-1))
    centered = a.astype(np.int32)-zp
    return int(centered.min()), int(centered.max())


def weighted(m, g, kind, op):
    x, w, y = g.Tensors(op.Inputs(0)), g.Tensors(op.Inputs(1)), g.Tensors(op.Outputs(0))
    xs, ws, ys = shape(x), shape(w), shape(y)
    attr = OPTIONS[kind]()
    t = op.BuiltinOptions()
    if t is not None:
        attr.Init(t.Bytes, t.Pos)
    act = ACTS[attr.FusedActivationFunction()] if t is not None else 'NONE'
    reasons = []
    dw, fc = kind == 'DEPTHWISE_CONV_2D', kind == 'FULLY_CONNECTED'
    if fc:
        co, ci = ws
        if xs not in ((1, ci), (1, 1, 1, ci)) or prod(ys) != co:
            reasons.append('fc_shape')
        h = b = oh = ow = kh = kw = sh = sw = dh = dwid = 1
        pad = (0,)*4
        path = 'FC'
    else:
        n, h, b, ci = xs
        ny, oh, ow, co = ys
        _, kh, kw, _ = ws
        if n != 1 or ny != 1:
            reasons.append('batch')
        sh, sw = attr.StrideH(), attr.StrideW()
        dh, dwid = attr.DilationHFactor(), attr.DilationWFactor()
        same = attr.Padding() == Padding.SAME
        pad = pad_pair(h, kh, sh, dh, same)+pad_pair(b, kw, sw, dwid, same)
        if dw:
            path = 'DW'
            if attr.DepthMultiplier() != 1 or ci != co:
                reasons.append('multiplier')
        else:
            if ws[3] != ci:
                reasons.append('groups')
            path = ('PW' if (kh, kw) == (1, 1) else
                    'CONV3' if ci == 3 else 'DENSE3')
        if (kh, kw) != ((1, 1) if path == 'PW' else (3, 3)):
            reasons.append('kernel')
        if dh != 1 or dwid != 1:
            reasons.append('dilation')
        if sh != sw or sh not in ((1,) if path == 'PW' else (1, 2)):
            reasons.append('stride')
        if 'kernel' not in reasons and 'dilation' not in reasons:
            expected = ((0,) if path == 'PW' else (1,))*4
            if pad != expected or (oh, ow) != ((h+sh-1)//sh, (b+sw-1)//sw):
                reasons.append('same_upper' if same else 'valid')
    if max(h, b) > 224:
        reasons.append('hw')
    if max(ci, co) > 1280:
        reasons.append('channels')
    if path == 'DENSE3' and ci > 140:
        reasons.append('dense_ci')
    if (ci % 4 and path != 'CONV3') or (co % 4 and not fc):
        reasons.append('align4')
    in_bytes = h*b*(4 if path == 'CONV3' else ci)
    out_bytes = oh*ow*((co+3)//4*4)
    if max(in_bytes, out_bytes) > SLOT:
        reasons.append('slot')
    wmin, wmax = centered_range(m, w, dw)
    wbytes = prod(ws)
    aligned = (co+3)//4*4
    assert wbytes % co == 0
    packed = (wbytes//co+12)*aligned
    if packed > PARAMS:
        reasons.append('layer_params')
    return dict(path=path, kernel=dims((kh, kw)), stride=dims((sh, sw)), dilation=dims((dh, dwid)),
                pad_tblr=dims(pad), fused=act, input_bytes=in_bytes, output_bytes=out_bytes,
                weight_bytes=wbytes, packed_proxy_bytes=packed, mac=wbytes*oh*ow,
                weight_type=TYPES[w.Type()], centered_min=wmin, centered_max=wmax,
                recenter_fits=int(-128 <= wmin and wmax <= 127),
                rejected_by=' '.join(reasons) or '-', geometry_ok=int(not reasons))


def audit(spec):
    stem = spec['name']
    data = (DEST/(stem+'.tflite')).read_bytes()
    if not verified(spec, data):
        raise ValueError(stem)
    m, g, nodes = graph(data)
    rows = []
    for i, (kind, op) in enumerate(nodes):
        x, y = g.Tensors(op.Inputs(0)), g.Tensors(op.Outputs(0))
        r = dict(model=stem, node=i, op=kind, x=dims(shape(x)), y=dims(shape(y)),
                 dtype_in=TYPES[x.Type()], dtype_out=TYPES[y.Type()])
        if kind in OPTIONS:
            r.update(weighted(m, g, kind, op))
        rows.append(r)
    layers = [r for r in rows if 'mac' in r]
    valid = [r for r in layers if r['geometry_ok']]
    remedy = [r for r in layers if r['rejected_by'] in ('-', 'same_upper')]
    total = sum(r['mac'] for r in layers)
    out = DEST/stem
    _, _, compiled = graph((out/(stem+'_vela.tflite')).read_bytes())
    remaining = Counter(k for k, _ in compiled)
    partitions = remaining.pop('ethos-u', 0)
    with (out/(stem+'_summary_'+CONFIG+'.csv')).open() as f:
        stats = next(csv.DictReader(f))
    assert stats['accelerator_configuration'] == 'Ethos_U55_32' and stats['memory_mode'] == 'Shared_Sram'
    assert partitions > 0 and total > 0
    result = dict(model=stem, input=dims(shape(g.Tensors(g.Inputs(0)))), dtype=rows[0]['dtype_in'],
                  nodes=len(rows), weighted=len(layers), matched=len(valid), mac=total,
                  matched_mac=sum(r['mac'] for r in valid),
                  pct=round(100*sum(r['mac'] for r in valid)/total, 2),
                  plus_same_upper=len(remedy), pct_plus_same_upper=round(100*sum(r['mac'] for r in remedy)/total, 2),
                  recenter_overflow=sum(not r['recenter_fits'] for r in layers),
                  weight_bytes=sum(r['weight_bytes'] for r in layers),
                  packed_proxy_bytes=sum(r['packed_proxy_bytes'] for r in layers),
                  max_io_bytes=max(max(r['input_bytes'], r['output_bytes']) for r in layers),
                  blocks=count_string(reason for r in layers for reason in r['rejected_by'].split() if reason != '-'),
                  others=count_string(k for k, _ in nodes if k not in OPTIONS),
                  vela_segments=partitions, cpu_nodes=sum(remaining.values()), cpu=count_string(remaining),
                  vela_sram_kib=stats['sram_memory_used'], vela_flash_kib=stats['off_chip_flash_memory_used'],
                  source='https://github.com/{repo}/blob/{commit}/{path}'.format(**spec))
    return result, rows


def save(filename, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with (REPORTS/filename).open('w', newline='', encoding='utf-8') as f:
        out = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


if __name__ == '__main__':
    results, details = zip(*(audit(spec) for spec in MODELS))
    save('cnn_u55.csv', results)
    save('cnn_u55_nodes.csv', [node for graph_rows in details for node in graph_rows])
    for r in results:
        print(r['model'], r['matched'], '/', r['weighted'], r['pct'], r['cpu'])
