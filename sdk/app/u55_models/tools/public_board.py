"""Fresh P2 classification suite for the four pinned, fully lowered TFLite models.

Run --prepare to produce independent integer gold and the SRAM board plan.
Run --rtl to replay all prepared cases with full_pipe RTL and compare to gold.
Without either switch the script runs both stages. Original experiment reports
are untouched. Test inputs are three shared local Penn-Fudan photos, not
task-specific accuracy benchmarks.
"""
import sys
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from urllib.request import urlopen
import zipfile

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .audit import DEST, graph, shape, MODELS as PUBLIC_MODELS, REPORTS
from .common import packet, REPO_ROOT as SOC
from .p1_models import ROOT, SOURCES
from .public_cnn import compile_graph, MODELS_BY_KEY
from .vww import BASE, MODEL as VWW_MODEL, CASES, SLOTS, lower


OUT = ROOT/'u55_public_classifiers'
MODELS = ('vww', 'resnet8', 'mbv2', 'lite0')
SAMPLES = tuple(CASES[:3])
TARGET = 'p2_full_pipe'
PARAM2 = 0x30630000
PHOTO_DIR = DEST.parent/'ped'
PHOTO_URL = 'https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip'
PHOTO_ZIP_SHA256 = '9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2'
PHOTO_RGBX_SHA256 = {
    'FudanPed00001':'c627cc5fe83c8076b8ade7d98cce43225b70fc863697d94f3c6f2073cef9d033',
    'FudanPed00006':'cc85400d9e096c6ed34b05403a1b1cc63a7843b0d929769b9828172e18d16ab8',
    'PennPed00002':'a976a26d47c52a5066eba1dc38f5d48de4ed92e5c0b11e18f5ee92c3f856cf38',
}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')


def lower_model(key):
    extra = bytearray()
    if key == 'vww':
        data = VWW_MODEL.read_bytes()
        cmd, params, layers, _ = lower('native', with_softmax=True)
        output_addr = struct.unpack_from('<I', cmd, len(cmd)-64+12)[0]
    else:
        data, cmd, params, layers, output_addr, _ = compile_graph(
            key, extra=extra, with_softmax=True)
    # Inspect the emitted tail as well as the source graph. The final operation
    # must be the original Softmax, not a postprocessed copy of earlier logits.
    assert struct.unpack_from('<I', cmd, len(cmd)-64)[0] & 255 == 20
    return data, bytes(cmd), bytes(params), bytes(extra), layers, output_addr


def photo_archive():
    """Fetch only the dataset archive pinned by run_ped.sh."""
    PHOTO_DIR.mkdir(exist_ok=True, parents=True)
    path = PHOTO_DIR/'PennFudanPed.zip'
    if not path.is_file():
        with tempfile.TemporaryDirectory(prefix='pennfudan-', dir=PHOTO_DIR) as tmp:
            downloaded = Path(tmp)/path.name
            with urlopen(PHOTO_URL, timeout=60) as response, downloaded.open('wb') as dst:
                shutil.copyfileobj(response, dst)
            with downloaded.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != PHOTO_ZIP_SHA256:
                    raise ValueError('Downloaded PennFudanPed ZIP SHA-256 mismatch')
            downloaded.replace(path)
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != PHOTO_ZIP_SHA256:
            raise ValueError('PennFudanPed ZIP SHA-256 mismatch')
    return path


def regenerate_photo(name):
    """Same non-augmented 224 letterbox and RGBx encoding as train_ped.py."""
    from PIL import Image
    with zipfile.ZipFile(photo_archive()) as archive:
        image = Image.open(io.BytesIO(archive.read(f'PennFudanPed/PNGImages/{name}.png'))).convert('RGB')
    w, h = image.size
    ratio = 224/max(w, h)
    nw, nh = round(w*ratio), round(h*ratio)
    canvas = Image.new('RGB', (224,224), (114,114,114))
    canvas.paste(image.resize((nw,nh), Image.Resampling.BILINEAR),
                 ((224-nw)//2, (224-nh)//2))
    rgbx = np.zeros((224,224,4), dtype=np.int8)
    rgbx[:, :, :3] = np.asarray(canvas, dtype=np.int16)-128
    data = rgbx.tobytes()
    if hashlib.sha256(data).hexdigest() != PHOTO_RGBX_SHA256[name]:
        raise ValueError(f'{name}: regenerated RGBx differs from the pinned photo')
    return data


def photo_bytes(name, verify=False):
    path = PHOTO_DIR/(name+'.rgbx')
    if path.exists():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != PHOTO_RGBX_SHA256[name]:
            raise ValueError(f'{path}: cached RGBx SHA-256 mismatch')
        if verify:
            assert data == regenerate_photo(name), f'{name}: cached and regenerated RGBx differ'
        return data
    data = regenerate_photo(name)
    path.write_bytes(data)
    return data


def image_input(name, h, w):
    source_data = photo_bytes(name)
    rgbx = np.frombuffer(source_data, dtype=np.int8).reshape(224, 224, 4)
    sy = np.minimum(((2*np.arange(h)+1)*224)//(2*h), 223)
    sx = np.minimum(((2*np.arange(w)+1)*224)//(2*w), 223)
    image = rgbx[sy[:, None], sx[None, :], :].copy()
    return image, hashlib.sha256(source_data).hexdigest()


def compare_values(raw, expected, scale):
    delta = np.abs(raw.astype(np.int16)-expected.astype(np.int16))
    return dict(elements=int(delta.size), unequal=int(np.count_nonzero(delta)),
                max_lsb=int(delta.max()), mae_lsb=float(delta.mean()),
                max_abs=float(delta.max())*scale, mae=float(delta.mean())*scale)


def top5(array):
    return set(map(int, np.argsort(-array.astype(np.int16), kind='stable')[:5]))


def reference_binary(path):
    subprocess.run(['cc', '-std=c11', '-O2', '-UNDEBUG', '-iquote',
                    str(SOC/'sdk/include'), str(SOC/'tools/tinynpu/reference_runner.c'),
                    str(SOC/'tools/tinynpu/tn_model.c'),
                    str(SOC/'sdk/bsp/tiny_npu_hybrid.c'), '-lm', '-o', str(path)],
                   check=True)


def model_info(data, layers, out, params, extra):
    _, g, nodes = graph(data)
    iw, ow = g.Tensors(g.Inputs(0)), g.Tensors(g.Outputs(0))
    internal = int(layers[-1][0])
    assert nodes[-1][0] in ('SOFTMAX', 'QUANTIZE')
    if nodes[-1][0] == 'QUANTIZE':
        assert nodes[-2][0] == 'SOFTMAX' and nodes[-1][1].Inputs(0) == internal
        assert nodes[-1][1].Outputs(0) == g.Outputs(0)
    else:
        assert internal == g.Outputs(0)
    qinput, qoutput = iw.Quantization(), ow.Quantization()
    qi, qo = qinput.ZeroPoint(0), qoutput.ZeroPoint(0)
    assert qoutput.Scale(0) == 1/256 and qo in (-128, 0)
    assert g.Tensors(internal).Quantization().ZeroPoint(0) == -128
    assert g.Tensors(internal).Quantization().Scale(0) == 1/256
    return dict(model_sha256=hashlib.sha256(data).hexdigest(), input_shape=shape(iw),
                input_scale=qinput.Scale(0), input_zero=qi,
                output_shape=shape(ow), output_scale=qoutput.Scale(0), output_zero=qo,
                internal_tensor=internal, output_address=out, output_offset=qo+128,
                commands=len(layers), parameter_bytes=len(params), parameter2_bytes=len(extra))


def model_source(key):
    if key == 'lite0':
        repo, commit, filename, digest = SOURCES[key]
        return dict(repo=repo, commit=commit, path=filename, expected_sha256=digest)
    name = 'vww_96_int8' if key == 'vww' else MODELS_BY_KEY[key]
    return next(spec for spec in PUBLIC_MODELS if spec['name'] == name)


def prepare(out, models):
    out.mkdir(parents=True, exist_ok=True)
    rows, details, cases, metadata, failures = [], [], [], {}, {}
    # A failed new run must not leave a previous board plan looking current.
    (out/'plan.json').unlink(missing_ok=True)
    empty = out/'empty.params2'
    empty.write_bytes(b'')
    with tempfile.TemporaryDirectory(prefix='tn-u55-reference-') as tmp:
        exe = Path(tmp)/'reference_runner'
        reference_binary(exe)
        for key in models:
            try:
                data, cmd, params, extra, layers, addr = lower_model(key)
                info = model_info(data, layers, addr, params, extra)
                runtime = Interpreter(model_content=data,
                                      experimental_preserve_all_tensors=True,
                                      experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
                runtime.allocate_tensors()
                in_detail, = runtime.get_input_details()
                out_detail, = runtime.get_output_details()
                tensor_details = {item['index']: item for item in runtime.get_tensor_details()}
                _, h, w, c = info['input_shape']
                assert c == 3
                classes = info['output_shape'][-1]
                info.update(input_dtype=np.dtype(in_detail['dtype']).name,
                            output_dtype=np.dtype(out_detail['dtype']).name,
                            classes=classes, source=model_source(key))
                assert info['output_dtype'] in ('int8', 'uint8')
                assert info['output_offset'] == (128 if info['output_dtype'] == 'uint8' else 0)
                model_cases, model_rows, model_details = [], [], []
                for i, sample in enumerate(SAMPLES):
                    stem = key+'__'+sample
                    image, source_sha = image_input(sample, h, w)
                    payloads = {'.cmd':cmd, '.cmd.params':params, '.cmd.rgbx':image.tobytes()}
                    if extra:
                        payloads['.cmd.params2'] = extra
                    for suffix, payload in payloads.items():
                        (out/(stem+suffix)).write_bytes(payload)
                    trace_path = out/(stem+'.reference.tensors')
                    result = subprocess.run([str(exe), str(out/(stem+'.cmd')),
                                             str(out/(stem+'.cmd.params')),
                                             str(out/(stem+'.cmd.params2') if extra else empty),
                                             str(out/(stem+'.cmd.rgbx')), str(trace_path)],
                                            check=True, stdout=subprocess.PIPE)
                    assert len(result.stdout) == 8 << 20
                    trace = np.fromfile(trace_path, dtype=np.int8)
                    assert trace.size == sum(length for _, length, _ in layers)
                    raw = result.stdout[addr-BASE:addr-BASE+layers[-1][1]]
                    assert raw == trace[-layers[-1][1]:].tobytes()
                    assert all(v == 0x80 for v in raw[classes:])
                    (out/(stem+'.gold')).write_bytes(raw)

                    inp = image[None, :, :, :3].copy()
                    if info['input_dtype'] == 'uint8':
                        inp = (inp.astype(np.int16)+128).astype(np.uint8)
                    else:
                        assert info['input_dtype'] == 'int8'
                    runtime.set_tensor(in_detail['index'], inp)
                    runtime.invoke()
                    expected = runtime.get_tensor(out_detail['index']).ravel()
                    internal = runtime.get_tensor(info['internal_tensor']).ravel()
                    assert expected.size == internal.size == classes and internal.dtype == np.int8
                    # UINT8 output is only a representation change. Confirm
                    # the reference model's external output exactly equals it.
                    np.testing.assert_array_equal(expected.astype(np.int16),
                                                  internal.astype(np.int16)+info['output_offset'])
                    (out/(stem+'.litert.bin')).write_bytes(expected.tobytes())
                    actual = np.frombuffer(raw, np.int8)[:classes].astype(np.int16)+info['output_offset']

                    cursor = 0
                    for j, (tensor_id, length, _) in enumerate(layers):
                        values = trace[cursor:cursor+length]
                        cursor += length
                        if tensor_id is None or tensor_id < 0:
                            continue
                        tensor = runtime.get_tensor(tensor_id).ravel()
                        assert tensor.dtype == np.int8
                        assert 0 <= length-tensor.size <= 3
                        scale, _ = tensor_details[tensor_id]['quantization']
                        assert scale > 0
                        model_details.append(dict(name=stem, model=key, sample=sample,
                                                  command=j, tensor=tensor_id,
                                                  scale=scale,
                                                  **compare_values(values[:tensor.size], tensor, scale)))
                    assert cursor == trace.size
                    report = dict(name=stem, model=key, sample=sample, classes=classes,
                                  output_dtype=info['output_dtype'], output_scale=info['output_scale'],
                                  output_zero=info['output_zero'], commands=len(layers),
                                  params=len(params), params2=len(extra),
                                  ref_top1=int(expected.argmax()), gold_top1=int(actual.argmax()),
                                  top1_equal=int(actual.argmax() == expected.argmax()),
                                  top5_common=len(top5(expected)&top5(actual)),
                                  ref_probability_sum=float((expected.astype(np.int16)-info['output_zero']).sum()/256),
                                  gold_probability_sum=float((actual-info['output_zero']).sum()/256),
                                  source_rgbx_sha256=source_sha,
                                  input_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                                  **compare_values(actual, expected, info['output_scale']))
                    model_rows.append(report)
                    case = dict(name=stem, model=key, sample=sample, count=len(layers),
                                cmd=packet(out, stem+'.cmd', 0x750000),
                                image=packet(out, stem+'.cmd.rgbx', SLOTS[0]-BASE),
                                heads=[dict(address=addr, bytes=len(raw), stride=1)],
                                reference_file=stem+'.litert.bin', reference_dtype=info['output_dtype'],
                                valid_classes=classes, output_offset=info['output_offset'],
                                reference_scale=info['output_scale'], reference_zero=info['output_zero'])
                    # Upload constant banks once per model, before the group's first image.
                    if i == 0:
                        case['params'] = packet(out, stem+'.cmd.params', 0)
                        if extra:
                            case['params2'] = packet(out, stem+'.cmd.params2', PARAM2-BASE)
                    model_cases.append(case)
                    print(stem, 'gold ready', 'max LSB', report['max_lsb'],
                          'top1', report['ref_top1'], report['gold_top1'], flush=True)
                rows.extend(model_rows)
                details.extend(model_details)
                cases.extend(model_cases)
                metadata[key] = info
            except Exception as exc:
                failures[key] = f'{type(exc).__name__}: {exc}'
                print(key, 'FAILED', failures[key], flush=True)
    write_json(out/'metadata.json', dict(target=TARGET, models=metadata, failures=failures,
                                         comparison='LiteRT BUILTIN_REF INT8, dequantized probability error',
                                         sample_scope='Three shared Penn-Fudan photo inputs; smoke test only',
                                         photos=dict(url=PHOTO_URL, zip_sha256=PHOTO_ZIP_SHA256,
                                                     rgbx_sha256=PHOTO_RGBX_SHA256)))
    if cases:
        write_csv(out/'lite_compare.csv', rows)
        write_csv(out/'layer_compare.csv', details)
        write_json(out/'plan.json', dict(target=TARGET, cases=cases))
    print('Prepared', len(cases), 'board cases', flush=True)
    if failures:
        raise RuntimeError(f'Model preparation incomplete: {failures}')


def rtl(out):
    plan = json.loads((out/'plan.json').read_text(encoding='utf-8'))
    cases = plan['cases']
    env = os.environ.copy()
    env.update(TN_STREAM='1', TN_MAC32='1', TN_YOLO='1', TN_FUSE_SILU='1',
               TN_EARLY_WRITE='1', TN_ROUTE_REG='1', TN_POST_OVERLAP='1',
               TN_PACKED='1', TN_DUMP_TENSORS='1', TN_P1='full', TN_P2='full_pipe',
               TN_HYBRID='0')
    for case in cases:
        path = out/case['cmd']['file']
        # An unsuccessful run cannot accidentally validate leftovers.
        for suffix in ('.stats', '.tensors', '.sdram'):
            Path(str(path)+suffix).unlink(missing_ok=True)
    with (out/'rtl.log').open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(['bash', 'dv/run_npu.sh', *[str(out/c['cmd']['file']) for c in cases]],
                                cwd=SOC, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end='', flush=True)
            log.write(line)
        if proc.wait():
            raise RuntimeError('full_pipe RTL replay failed; see rtl.log')
    results = []
    for case in cases:
        name = case['name']
        path = out/case['cmd']['file']
        trace = Path(str(path)+'.tensors').read_bytes()
        assert trace == (out/(name+'.reference.tensors')).read_bytes(), name
        count, size, cycles, reads, writes = map(int, Path(str(path)+'.stats').read_text().split())
        assert count == case['count'] and size == len(trace) == writes*4
        memory = Path(str(path)+'.sdram').read_bytes()
        head, = case['heads']
        offset = head['address']-BASE
        gold = (out/(name+'.gold')).read_bytes()
        assert memory[offset:offset+head['bytes']] == gold
        results.append(dict(name=name, model=case['model'], sample=case['sample'],
                            commands=count, cycles=cycles, ms=cycles/54000, reads=reads,
                            writes=writes, tensor_bytes=size, output_bytes=len(gold),
                            output_crc=packet(out, name+'.gold', 0)['crc'],
                            rtl_matches_integer_reference=True))
    write_csv(out/'rtl_compare.csv', results)
    print('PASS fresh full_pipe RTL', len(results), 'cases', flush=True)


def archive_reports(out):
    """Explicitly save the current complete suite's small reproducibility reports."""
    metadata = json.loads((out/'metadata.json').read_text(encoding='utf-8'))
    if set(metadata['models']) != set(MODELS) or metadata['failures']:
        raise ValueError('Archive requires a complete four-model suite')
    for filename, suffix in (('metadata.json','metadata.json'), ('layer_compare.csv','layer_compare.csv'),
                             ('lite_compare.csv','lite_compare.csv'), ('rtl_compare.csv','rtl_compare.csv'),
                             ('rtl.log','rtl_log.txt')):
        shutil.copyfile(out/filename, REPORTS/('npu_u55_public_classifiers_'+suffix))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--rtl', action='store_true')
    p.add_argument('--verify-photos', action='store_true',
                   help='verify the cached source RGBx against exact reconstruction from ZIP')
    p.add_argument('--archive', action='store_true',
                   help='copy a complete existing suite reports into evaluation/npu/reports')
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    args = p.parse_args()
    if args.verify_photos:
        for sample in SAMPLES:
            photo_bytes(sample, verify=True)
            print('PASS exact source photo', sample, PHOTO_RGBX_SHA256[sample])
    if args.prepare or not (args.rtl or args.verify_photos or args.archive):
        prepare(args.out.resolve(), args.models)
    if args.rtl or not (args.prepare or args.verify_photos or args.archive):
        rtl(args.out.resolve())
    if args.archive:
        archive_reports(args.out.resolve())
