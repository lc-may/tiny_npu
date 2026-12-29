"""Pinned MLCommons Tiny KWS, original INT8 weights and exact first-layer im2col.

The model takes 49x10x1 quantized features. Its 10x4, stride-2 first
convolution has no native descriptor, so pack each output window as one
40-channel pixel and execute the original dot product as PW. The pure NPU
path expands the input on the host; --hybrid runs the same IM2COL on Ibex.
Both paths preserve original weights and NPU quantization parameters.
The default inputs are five pinned public MLPerf Tiny MFCC feature binaries.
Synthetic features are available as an explicitly selected stress test.
"""
from pathlib import Path
import sys
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from ethosu.vela.tflite.Pool2DOptions import Pool2DOptions
from ethosu.vela.tflite.SoftmaxOptions import SoftmaxOptions

# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .audit import DEST, MODELS, graph, save, shape, verified, weighted
from .common import packet
from .p1_models import ROOT
from .public_board import reference_binary
from .vww import BASE, SLOTS, q, quantized_weights, sequence


SPEC = next(s for s in MODELS if s['name'] == 'kws_ref_model')
MODEL = DEST / 'kws_ref_model.tflite'
OUT = ROOT / 'u55_kws'
HYBRID_OUT = ROOT / 'u55_kws_hybrid'
A, B = SLOTS
FEATURE_COMMIT = 'cf7c2f2634608a7c0ea7458ab7cb3379f2863424'
FEATURES = (
    ('tst_000000_Stop_7.bin', '78c0d2457fe9d26d3461efa2283b05273b43bd74', 7),
    ('tst_000001_Left_2.bin', '10f2c2a1c327755179a874d2432dfe16b5d863c4', 2),
    ('tst_000002_Right_6.bin', 'bf51d3860ac0f564f2fcd79ea9a5af09411355d2', 6),
    ('tst_000003_Up_8.bin', 'e04575aeed4236be46a479345207c9c897ee5496', 8),
    ('tst_000004_On_5.bin', '17b3e208bf64edbd086de780e0c20d5368ab8c2b', 5),
)


def fetch_blob(path, url, digest, length):
    def valid(data):
        return len(data) == length and hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest() == digest
    if path.is_file():
        data = path.read_bytes()
        if valid(data):
            return data
    with urlopen(url, timeout=20) as response:
        data = response.read(length+1)
    if not valid(data):
        raise ValueError(f'Unexpected public fixture Git blob: {url}')
    path.write_bytes(data)
    return data


def public_features():
    cache = DEST/'kws_features'
    cache.mkdir(exist_ok=True,parents=True)
    labels_url = ('https://raw.githubusercontent.com/mlcommons/tiny/'+SPEC['commit']+
                  '/benchmark/evaluation/datasets/kws01/y_labels.csv')
    raw_labels = fetch_blob(cache/'y_labels.csv',labels_url,'72847743acb412640787e0b8164fd27cf0f50c56',27048)
    labels = {name:(int(classes),int(label)) for name,classes,label in
              (line.split(',') for line in raw_labels.decode().splitlines())}
    def load(item):
        name,digest,label=item
        url=f'https://raw.githubusercontent.com/eembc/energyrunner/{FEATURE_COMMIT}/datasets/kws01/{name}'
        data=fetch_blob(cache/name,url,digest,490)
        assert labels[name]==(12,label)
        meta=dict(source='public_mlperf_tiny_mfcc',label=label,source_file=name,
                  source_commit=FEATURE_COMMIT,source_blob=digest)
        return name.removesuffix('.bin'),np.frombuffer(data,dtype=np.int8).reshape(1,49,10,1),meta
    with ThreadPoolExecutor(5) as pool:
        return list(pool.map(load,FEATURES))


def options(op, option_type):
    cfg = option_type()
    raw = op.BuiltinOptions()
    cfg.Init(raw.Bytes, raw.Pos)
    return cfg


def expand_input(image, zero):
    """SAME_UPPER 10x4, s2: top/bottom=4/5, left/right=1/1."""
    if image.shape != (1, 49, 10, 1) or image.dtype != np.int8:
        raise ValueError('KWS expects one 49x10x1 INT8 feature tensor')
    padded = np.pad(image[0, :, :, 0], ((4, 5), (1, 1)), constant_values=zero)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (10, 4))
    expanded = windows[::2, ::2].reshape(25, 5, 40).copy()
    # Independent coordinate enumeration verifies borders and tap order.
    for oh, ow in np.ndindex((25, 5)):
        expected = np.full((10, 4), zero, dtype=np.int8)
        for ky, kx in np.ndindex((10, 4)):
            iy, ix = 2*oh+ky-4, 2*ow+kx-1
            if 0 <= iy < 49 and 0 <= ix < 10:
                expected[ky, kx] = image[0, iy, ix, 0]
        np.testing.assert_array_equal(expanded[oh, ow], expected.ravel())
    return expanded


def compile_graph():
    data = MODEL.read_bytes()
    if not verified(SPEC, data):
        raise ValueError('Run fetch.py for the pinned MLCommons INT8 model')
    m, g, nodes = graph(data)
    emit, commands, params, layers = sequence()
    schedule = []
    position = g.Inputs(0)
    original_input = g.Tensors(position)
    assert shape(original_input) == (1, 49, 10, 1)
    for i, (kind, op) in enumerate(nodes):
        assert op.Inputs(0) == position
        x = g.Tensors(position)
        position = op.Outputs(0)
        y = g.Tensors(position)
        (sx, zx), (sy, zy) = q(x), q(y)
        _, h, w, ci = shape(x) if len(shape(x)) == 4 else (1, 1, 1, shape(x)[-1])
        co = shape(y)[-1]
        mapping = kind
        if i == 0:
            info = weighted(m, g, kind, op)
            assert (kind, info['kernel'], info['stride'], info['dilation'], info['pad_tblr'],
                    info['fused']) == ('CONV_2D', '10x4', '2x2', '1x1', '4x5x1x1', 'RELU')
            assert shape(y) == (1, 25, 5, 64) and zy == -128
            # The 40 taps are exactly the original OHWI kernel, no artificial weights.
            code = 2
            h, w, ci = 25, 5, 40
            weights, quant = quantized_weights(m, g, op, code, co, sx, sy)
            emit(code, h, w, ci, co, 1, zx, zy, position, weights, quant)
            mapping = 'host_im2col_10x4_s2+PW'
        elif kind in ('CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED'):
            info = weighted(m, g, kind, op)
            code = {'PW': 2, 'DW': 3, 'FC': 7}[info['path']]
            assert info['rejected_by'] == '-' and info['stride'] == '1x1'
            assert info['fused'] in ('NONE', 'RELU')
            # Every RELU in this model has real zero at the signed minimum.
            assert info['fused'] == 'NONE' or zy == -128
            weights, quant = quantized_weights(m, g, op, code, co, sx, sy)
            emit(code, h, w, ci, co, 1, zx, zy, position, weights, quant)
        elif kind == 'AVERAGE_POOL_2D':
            cfg = options(op, Pool2DOptions)
            assert (cfg.FilterHeight(), cfg.FilterWidth()) == (h, w)
            assert shape(y) == (1, 1, 1, ci) and q(x) == q(y)
            assert cfg.FusedActivationFunction() == 0
            code = 6
            mapping = 'GAP'
            emit(code, h, w, ci, co, 1, zx, zy, position)
        elif kind == 'RESHAPE':
            assert shape(x) == (1, 1, 1, 64) and shape(y) == (1, 64) and q(x) == q(y)
            continue  # identical bytes and quantization domain
        elif kind == 'SOFTMAX':
            assert shape(x) == shape(y) == (1, 12) and sy == 1/256 and zy == -128
            table = np.rint((1 << 20)*np.exp(-np.arange(256)*sx*options(op, SoftmaxOptions).Beta())).astype('<u4')
            code = 20
            emit(code, 1, 1, ci, co, 1, zx, zy, position, lut=table.tobytes())
        else:
            raise ValueError(f'Unexpected KWS node {i}: {kind}')
        index = len(layers)-1
        src, dst = struct.unpack_from('<IxxxxI', commands, 64*index+4)
        schedule.append(dict(command=index, node=i, original=kind, mapping=mapping, opcode=code,
                             tensor=position, x=hex(src), y=hex(dst),
                             h=h, w=w, ci=ci, co=co, bytes=layers[-1][1], mac=layers[-1][2]))
    assert position == g.Outputs(0) and len(layers) == 12
    output_address = struct.unpack_from('<I', commands, len(commands)-64+12)[0]
    return data, bytes(commands), bytes(params), layers, output_address, schedule, q(original_input)[1]


def hybrid_graph(commands, zero, address):
    """TNHY-v1 plan: on-device CPU im2col followed by one NPU segment."""
    commands = bytearray(commands)
    # Input is pinned to A. CPU IM2COL writes B, so swap the two ping-pong
    # slots in every NPU descriptor, including the final output address.
    swap = {A:B,B:A}
    count=len(commands)//64
    for i in range(count):
        for offset in (4, 12):
            old=struct.unpack_from('<I',commands,64*i+offset)[0]
            struct.pack_into('<I',commands,64*i+offset,swap[old])
        assert struct.unpack_from('<I',commands,64*i+8)[0] == 0
    cpu_stage=struct.pack('<6I6H4B6bH4I',8,A,0,B,0,0,
                          49,10,1,40,25,5,4,5,1,1,
                          zero,zero,0,zero,-128,127,0,4|(10<<8),2|(2<<8),0,0)
    npu_stage=struct.pack('<3I',0,0,count)+bytes(52)
    desc_offset=64*3
    header=struct.pack('<16I',0x59484e54,1,2,count,desc_offset,
                       desc_offset+len(commands),0,*([0]*9))
    return header+cpu_stage+npu_stage+commands,swap[address]


def features(zero, samples, synthetic):
    shape = (1, 49, 10, 1)
    if samples:
        for path in samples:
            x = np.load(path, allow_pickle=False)
            if x.shape != shape or x.dtype != np.int8:
                raise ValueError(f'{path}: expected signed INT8 {shape}')
            yield path.stem, x, dict(source='external_int8_feature',label=None,
                                    source_file=path.name,source_commit=None,source_blob=None)
        return
    if not synthetic:
        yield from public_features()
        return
    rng = np.random.default_rng(20261229)
    meta=dict(source='synthetic_feature',label=None,source_file=None,source_commit=None,source_blob=None)
    yield 'zero_point', np.full(shape, zero, dtype=np.int8), meta
    yield 'normal_codes', np.clip(np.rint(zero+rng.normal(0, 30, shape)), -128, 127).astype(np.int8), meta
    yield 'uniform_codes', rng.integers(-128, 128, shape, dtype=np.int8), meta


def run(compare, samples, synthetic, hybrid):
    data, cmd, params, layers, address, schedule, zero = compile_graph()
    folder = HYBRID_OUT if hybrid else OUT
    suffix = '.hybrid' if hybrid else '.cmd'
    if hybrid:
        cmd,address=hybrid_graph(cmd,zero,address)
        for row in schedule:
            row['mapping']=row['mapping'].replace('host_im2col_10x4_s2+','')
            row['x'],row['y']=row['y'],row['x']
            row.update(device='npu',stage=1)
        schedule.insert(0,dict(command=-1,node=0,original='CONV_2D',mapping='CPU_IM2COL10x4_s2',
                               opcode=8,tensor=-1,x=hex(A),y=hex(B),h=49,w=10,ci=1,co=40,
                               bytes=5000,mac=0,device='cpu',stage=0))
    folder.mkdir(exist_ok=True, parents=True)
    it = Interpreter(model_content=data, experimental_preserve_all_tensors=True,
                     experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    seen, cases, rows, errors = set(), [], [], []
    empty = folder/'empty.params2'
    empty.write_bytes(b'')
    with tempfile.TemporaryDirectory(prefix='tn-u55-kws-ref-') as temp:
        executable=Path(temp)/'reference_runner'
        reference_binary(executable)
        for name, image, metadata in features(zero, samples, synthetic):
            if name in seen:
                raise ValueError(f'Duplicate KWS sample name {name}')
            seen.add(name)
            expanded = expand_input(image, zero).tobytes()
            image_bytes=expanded
            if hybrid:
                rgbx=np.full((49,10,4),zero,dtype=np.int8)
                rgbx[:,:,0]=image[0,:,:,0]
                image_bytes=rgbx.tobytes()
            vector_files = {suffix: cmd, suffix+'.params': params, suffix+'.rgbx': image_bytes,
                            '.feature': image.tobytes()}
            for extension, contents in vector_files.items():
                file = folder / (name+extension)
                if compare:
                    assert file.read_bytes() == contents
                elif not file.is_file() or file.read_bytes()!=contents:
                    file.write_bytes(contents)
            it.set_tensor(inp['index'], image)
            it.invoke()
            reference = it.get_tensor(out['index']).reshape(-1)
            assert reference.dtype == np.int8 and reference.size == 12
            (folder/(name+'.litert')).write_bytes(reference.tobytes())
            trace_path=folder/(name+'.reference.tensors')
            result=subprocess.run([str(executable),str(folder/(name+suffix)),str(folder/(name+suffix+'.params')),
                                   str(empty),str(folder/(name+suffix+'.rgbx')),str(trace_path)],
                                  check=True,stdout=subprocess.PIPE)
            trace=np.fromfile(trace_path,dtype=np.int8)
            cursor=0
            if hybrid:
                # Independent Python host packing must equal the actual portable CPU stage.
                assert trace[:len(expanded)].tobytes() == expanded
                cursor=len(expanded)
                host_feature=OUT/(name+'.feature')
                host_trace=OUT/(name+'.reference.tensors')
                if host_feature.is_file() and host_trace.is_file() and host_feature.read_bytes()==image.tobytes():
                    assert trace[cursor:].tobytes()==host_trace.read_bytes()
            for index, (tensor, length, _) in enumerate(layers):
                raw = trace[cursor:cursor+length]
                cursor += length
                ref = it.get_tensor(tensor).ravel()
                assert ref.dtype == np.int8 and raw.size == ref.size
                difference = np.abs(raw.astype(np.int16)-ref.astype(np.int16))
                errors.append(dict(sample=name, command=index, tensor=tensor, elements=length,
                                   unequal=int(np.count_nonzero(difference)),
                                   max_lsb=int(difference.max()), mae=float(difference.mean())))
            assert cursor==trace.size and len(raw)==12 and len(result.stdout)==8*1024*1024
            assert result.stdout[address-BASE:address-BASE+12]==raw.tobytes()
            (folder/(name+'.gold')).write_bytes(raw.tobytes())
            count=len(layers)
            row=dict(sample=name, model='kws_ref_model', **metadata, commands=count,
                     checked_bytes=trace.size, original_input_bytes=image.nbytes,
                     uploaded_input_bytes=len(image_bytes), params=len(params),
                     litert_top1=int(reference.argmax()), c_top1=int(raw.argmax()),
                     max_lsb=int(difference.max()), mae=float(difference.mean()))
            if hybrid:
                row.update(stage_count=2,npu_count=count,cpu_count=1)
            if compare:
                assert (folder/(name+suffix+'.tensors')).read_bytes()==trace.tobytes()
                stats=list(map(int,(folder/(name+suffix+'.stats')).read_text().split()))
                if hybrid:
                    stages,npu_count,cpu_count,size,cycles,fetch,execute,reads,writes,hz=stats
                    assert (stages,npu_count,cpu_count,hz)==(2,count,1,54000000)
                    assert cycles==fetch+execute+npu_count and size==trace.size==4*writes+len(expanded)
                else:
                    actual_count,size,cycles,reads,writes=stats
                    assert actual_count==count and size==trace.size==4*writes
                row.update(rtl_top1=int(raw.argmax()),cycles=cycles,reads=reads,writes=writes)
            rows.append(row)
            case=dict(name=name, model='kws_ref_model', sample=name, **metadata,
                      count=count, cmd=packet(folder,name+suffix,0x750000),
                      image=packet(folder,name+suffix+'.rgbx',A-BASE),
                      heads=[dict(address=address,bytes=len(raw),stride=1)],
                      reference_file=name+'.litert', reference_dtype='int8',
                      valid_classes=12, output_offset=0, reference_scale=1/256, reference_zero=-128)
            if hybrid:
                case.update(hybrid=True,stage_count=2,npu_count=count,cpu_count=1)
            cases.append(case)
            print(row, flush=True)
    plan = dict(model='kws_ref_model', input_preprocessing=('on-device CPU IM2COL' if hybrid else 'host im2col')+
                ' 10x4 stride2 with TFLite zero-point padding',
                params=packet(folder,cases[0]['name']+suffix+'.params',0),cases=cases)
    (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    prefix='npu_u55_kws_hybrid' if hybrid else 'npu_u55_kws'
    save(prefix+('_rtl.csv' if compare else '_c.csv'),rows)
    save(prefix+'_tensors.csv',errors)
    save(prefix+'_schedule.csv',schedule)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--hybrid',action='store_true',help='Use device CPU IM2COL, upload original MFCC as NHWC4')
    input_group=parser.add_mutually_exclusive_group()
    input_group.add_argument('--features',type=Path,nargs='+',default=[],help='Optional original 1x49x10x1 int8 .npy inputs')
    input_group.add_argument('--synthetic',action='store_true',help='Synthetic stress inputs in place of pinned public MFCCs')
    args = parser.parse_args()
    run(args.compare,args.features,args.synthetic,args.hybrid)
