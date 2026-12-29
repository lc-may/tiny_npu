"""Build and compile a deliberately small set of one-op INT8 CNN graphs.

Vela placement is measured. tiny_probes.py runs the feasible TinyNPU mappings.
"""
import concurrent.futures
from importlib import import_module
import subprocess
import sys
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from ethosu.vela.tflite.BuiltinOptions import BuiltinOptions

from audit import BuiltinOperator, DEST, Padding, TensorType, dims, graph, save
from compile_vela import ARGS

OUT = DEST/'probes'
X = (1, 16, 16, 16)
# Each entry is (dimensions, optional constant data, scale, zero point).
def tensor(shape, data=None, scale=1/16, zp=0):
    return shape, data, scale, zp


def cases():
    rng = np.random.default_rng(55)

    def linear(name, mode, path, kind, x, y, shape, options, **attrs):
        w = rng.integers(-31, 32, shape, dtype=np.int8)
        b = np.zeros(y[-1], dtype='<i4')
        return (name, mode, path, kind, [tensor(x), tensor(shape,w,1/128), tensor(b.shape,b,1/2048)],
                tensor(y), options, attrs)

    for name, mode, path, ci, co, k, step, dw in [
        ('rgb3_s2', 'rewrite', 'CONV3+DW', 3, 8, 3, 2, False),
        ('pw', 'one', 'PW', 16, 32, 1, 1, False),
        ('pw_s2', 'rewrite', 'DW+PW', 16, 32, 1, 2, False),
        ('dw3', 'one', 'DW', 16, 16, 3, 1, True),
        ('dw3_s2', 'rewrite', 'DW+DW', 16, 16, 3, 2, True),
        ('dw5', 'gap', 'DW kernel', 16, 16, 5, 1, True),
        ('dense3_c64', 'one', 'DENSE3', 64, 64, 3, 1, False),
        ('dense3_c256', 'gap', 'DENSE3 Cin', 256, 256, 3, 1, False),
    ]:
        opts = dict(Padding=Padding.SAME, StrideW=step, StrideH=step)
        if dw:
            opts['DepthMultiplier'] = 1
        yield linear(name, mode, path, 'DEPTHWISE_CONV_2D' if dw else 'CONV_2D',
                     (1, 16, 16, ci), (1, 16//step, 16//step, co),
                     (1, k, k, co) if dw else (co, k, k, ci),
                     'DepthwiseConv2DOptions' if dw else 'Conv2DOptions', **opts)
    yield linear('fc', 'one', 'FC', 'FULLY_CONNECTED', (1, 256), (1, 10), (10, 256),
                 'FullyConnectedOptions')
    t = tensor(X)
    yield 'add', 'one', 'ADD', 'ADD', [t, t], t, 'AddOptions', {}
    yield 'mul_channel', 'gap', 'broadcast', 'MUL', [t, tensor((1, 1, 1, 16))], t, 'MulOptions', {}
    yield 'relu6', 'one', 'RELU6', 'RELU6', [t], t, None, {}
    yield 'hard_swish', 'gap', 'activation', 'HARD_SWISH', [t], t, None, {}
    for name, mode, path, k, s, kind in [
        ('gap', 'one', 'GAP', 16, 1, 'AVERAGE_POOL_2D'),
        ('avg2_s2', 'gap', 'local pool', 2, 2, 'AVERAGE_POOL_2D'),
        ('max3_s2', 'gap', 'local pool', 3, 2, 'MAX_POOL_2D'),
    ]:
        size = (16-k)//s+1
        yield name, mode, path, kind, [t], tensor((1, size, size, 16)), 'Pool2DOptions', dict(
            FilterWidth=k, FilterHeight=k, StrideW=s, StrideH=s, Padding=Padding.VALID)
    yield ('concat', 'one', 'CONCAT', 'CONCATENATION', [t, t], tensor((1,16,16,32)),
           'ConcatenationOptions', dict(Axis=3))
    size = tensor((2,), np.array([32, 32], dtype='<i4'), None)
    for name, mode, path, kind, opts in [
        ('nearest2', 'one', 'UP2', 'RESIZE_NEAREST_NEIGHBOR', 'ResizeNearestNeighborOptions'),
        ('bilinear2', 'gap', 'interpolation', 'RESIZE_BILINEAR', 'ResizeBilinearOptions'),
    ]:
        yield name, mode, path, kind, [t, size], tensor((1,32,32,16)), opts, {}
    yield ('softmax', 'gap', 'host', 'SOFTMAX', [tensor((1,10))], tensor((1,10),None,1/256,-128),
           'SoftmaxOptions', dict(Beta=1.0))


def build(case):
    name, _, _, kind, inputs, output, opts, attrs = case
    b = flatbuffers.Builder(1024)
    def make(cls, **kw):
        mod = import_module('ethosu.vela.tflite.'+cls)
        mod.Start(b)
        for key, value in kw.items():
            getattr(mod, 'Add'+key)(b, value)
        return mod.End(b)

    def vector(offsets):
        b.StartVector(4, len(offsets), 4)
        for off in reversed(offsets):
            b.PrependUOffsetTRelative(off)
        return b.EndVector()

    def arr(seq, dtype='<i4'):
        return b.CreateNumpyVector(np.asarray(seq, dtype=dtype))

    tensors, buffers, dynamic = [], [make('Buffer')], []
    for i, (shape, data, scale, zp) in enumerate(inputs+[output]):
        index = 0
        if data is not None:
            index = len(buffers)
            buffers.append(make('Buffer', Data=b.CreateByteVector(data.tobytes())))
        elif i < len(inputs):
            dynamic.append(i)
        dtype = TensorType.INT32 if data is not None and data.itemsize == 4 else TensorType.INT8
        quant = make('QuantizationParameters', Scale=arr([scale], '<f4'), ZeroPoint=arr([zp], '<i8')) if scale else 0
        tensors.append(make('Tensor', Shape=arr(shape), Type=dtype, Buffer=index,
                            Name=b.CreateString('tensor'+str(i)), Quantization=quant))
    code = getattr(BuiltinOperator, kind)
    version = {'CONV_2D':3, 'DEPTHWISE_CONV_2D':3, 'FULLY_CONNECTED':4, 'RESIZE_BILINEAR':2,
               'RESIZE_NEAREST_NEIGHBOR':2, 'HARD_SWISH':1}.get(kind, 2)
    if kind in ('NEG','PRELU','RELU_N1_TO_1','RELU_0_TO_1','GELU'):
        version=1
    opcode = make('OperatorCode', DeprecatedBuiltinCode=min(127,code), BuiltinCode=code, Version=version)
    options = dict(BuiltinOptionsType=getattr(BuiltinOptions,opts), BuiltinOptions=make(opts, **attrs)) if opts else {}
    op = make('Operator', Inputs=arr(range(len(inputs))), Outputs=arr([len(inputs)]), **options)
    sg = make('SubGraph', Tensors=vector(tensors), Inputs=arr(dynamic), Outputs=arr([len(inputs)]),
              Operators=vector([op]), Name=b.CreateString(name))
    model = make('Model', Version=3, OperatorCodes=vector([opcode]), Buffers=vector(buffers), Subgraphs=vector([sg]))
    b.Finish(model, file_identifier=b'TFL3')
    return bytes(b.Output())


def test(case):
    name, mode, path, kind, inputs, output, _, _ = case
    data = build(case)
    f = OUT/(name+'.tflite')
    f.write_bytes(data)
    ref = Interpreter(model_content=data, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    ref.allocate_tensors()
    for v in ref.get_input_details():
        ref.set_tensor(v['index'], np.zeros(v['shape'], dtype=v['dtype']))
    ref.invoke()
    assert tuple(ref.get_output_details()[0]['shape']) == output[0]
    cmd = [str(Path(sys.executable).parent/'vela'), *ARGS, '--output-dir', 'out', f.name]
    with (OUT/(name+'.log')).open('w') as log:
        subprocess.run(cmd, cwd=OUT, stdout=log, stderr=subprocess.STDOUT, check=True)
    _, _, nodes = graph((OUT/'out'/(name+'_vela.tflite')).read_bytes())
    ops = ' '.join(k for k, _ in nodes)
    return dict(probe=name, op=kind, inputs=' '.join(dims(t[0]) for t in inputs), output=dims(output[0]),
                tiny_mapping=mode, tiny_path_or_limit=path, vela_graph=ops)


if __name__ == '__main__':
    (OUT/'out').mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(test, cases()))
    save('cnn_u55_probes.csv', rows)
    for r in rows:
        print(r['probe'], r['vela_graph'])
