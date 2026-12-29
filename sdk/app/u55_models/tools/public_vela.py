"""Recompile five pinned public TFLite models for Vela's U55-32 reference target."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha1, sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

from ethosu import vela

# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .audit import TYPES, graph, shape
from .compile_vela import ARGS
from .fetch import DEST, MODELS, fetch as fetch_fixture, verified
from .p1_models import ROOT as P1_ROOT, SOURCES, fixture as fetch_p1_fixture

from .common import REPO_ROOT as ROOT
MODELS_TO_TEST = (
    ('vww', 'vww_96_int8'),
    ('resnet8', 'pretrainedResnet_quant'),
    ('kws', 'kws_ref_model'),
    ('mbv2', 'tf2_mobilenet_v2_1.0_224_ptq'),
)
PREFIX = 'npu_u55_public_vela'


def display(path):
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def specimens(allow_fetch=False):
    if allow_fetch:
        DEST.mkdir(parents=True, exist_ok=True)
    for model, stem in MODELS_TO_TEST:
        spec = next(item for item in MODELS if item['name'] == stem)
        path = DEST / (stem + '.tflite')
        if allow_fetch:
            fetch_fixture(spec)
        if not path.is_file() or not verified(spec, path.read_bytes()):
            raise ValueError(f'Missing or changed pinned fixture {path}; rerun with --fetch')
        yield dict(model=model, stem=stem, path=path,
                   source_repo=spec['repo'], source_revision=spec['commit'],
                   source_file=spec['path'], source_hash_type='git_blob_sha1',
                   source_hash=spec['sha'], source_bytes=spec['bytes'],
                   source_url='https://github.com/{repo}/blob/{commit}/{path}'.format(**spec))
    source, commit, name, digest = SOURCES['lite0']
    path = P1_ROOT / 'lite0.tflite'
    if allow_fetch:
        fetch_p1_fixture('lite0')
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Missing or changed pinned fixture {path}; rerun with --fetch')
    yield dict(model='lite0', stem='lite0', path=path,
               source_repo=source, source_revision=commit, source_file=name,
               source_hash_type='sha256', source_hash=digest, source_bytes=None,
               source_url=f'https://huggingface.co/{source}/blob/{commit}/{name}')


def describe(data):
    model, subgraph, operators = graph(data)

    def tensor(index):
        t = subgraph.Tensors(index)
        return dict(name=t.Name().decode(), shape=list(shape(t)), dtype=TYPES[t.Type()])

    return dict(operator_count=len(operators), operators=[kind for kind, _ in operators],
                tflite_subgraphs=model.SubgraphsLength(),
                inputs=[tensor(subgraph.Inputs(i)) for i in range(subgraph.InputsLength())],
                outputs=[tensor(subgraph.Outputs(i)) for i in range(subgraph.OutputsLength())])


def log_summary(log):
    patterns = dict(accelerator=r'Accelerator configuration\s+(\S+)',
                    system=r'System configuration\s+(\S+)',
                    memory_mode=r'Memory mode\s+(\S+)',
                    clock=r'Accelerator clock\s+([^\r\n]+)',
                    sram=r'Total SRAM used\s+([^\r\n]+)',
                    flash=r'Total Off-chip Flash used\s+([^\r\n]+)',
                    vela_internal_cpu_ops=r'CPU operators\s*=\s*(\d+)',
                    vela_internal_npu_ops=r'NPU operators\s*=\s*(\d+)')
    text = log.read_text(encoding='utf8', errors='replace')
    result = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            result[key] = match[1].strip()
    return result


def compile_model(spec, out):
    path = spec['path']
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    actual_hash = (sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
                   if spec['source_hash_type'] == 'git_blob_sha1' else digest)
    if (data[4:8] != b'TFL3' or actual_hash != spec['source_hash'] or
            (spec['source_bytes'] is not None and len(data) != spec['source_bytes'])):
        raise ValueError(f'Invalid or changed pinned TFLite fixture {path}')
    original = describe(data)
    folder = out / spec['model']
    folder.mkdir()
    log = folder / 'vela.log'
    command = [str(Path(sys.executable).with_name('vela')), *ARGS,
               '--output-dir', str(folder), str(path)]
    started = time.monotonic()
    with log.open('w', encoding='utf8') as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Fixture changed during compilation: {path}')
    record = dict(spec, path=display(path), input_bytes=len(data),
                  input_sha256=digest, source_verified=True,
                  original=original, command=shlex.join(command), returncode=result.returncode,
                  seconds=round(time.monotonic()-started, 3), log=display(log))
    if result.returncode:
        record.update(status='FAIL', compiled=None)
        return record
    output = folder / (spec['stem'] + '_vela.tflite')
    compiled_data = output.read_bytes()
    compiled = describe(compiled_data)
    npu = [kind for kind in compiled['operators'] if kind == 'ethos-u']
    cpu = [kind for kind in compiled['operators'] if kind != 'ethos-u']
    metrics = log_summary(log)
    correct_target = (metrics.get('accelerator') == 'Ethos_U55_32' and
                      metrics.get('system') == 'Ethos_U55_High_End_Embedded' and
                      metrics.get('memory_mode') == 'Shared_Sram')
    record.update(status='PASS' if correct_target and npu else 'FAIL',
                  compiled_path=display(output), compiled_bytes=len(compiled_data),
                  compiled_sha256=sha256(compiled_data).hexdigest(), compiled=compiled,
                  npu_subgraphs=len(npu), cpu_ops=len(cpu), cpu_types=dict(sorted(Counter(cpu).items())),
                  vela_report=metrics)
    return record


def summary_rows(results):
    for r in results:
        yield dict(model=r['model'], input_file=r['path'], input_bytes=r['input_bytes'],
                   input_sha256=r['input_sha256'], source_repo=r['source_repo'],
                   source_revision=r['source_revision'], source_file=r['source_file'],
                   source_hash_type=r['source_hash_type'], source_hash=r['source_hash'],
                   source_verified=r['source_verified'], source_url=r['source_url'], status=r['status'],
                   original_ops=r['original']['operator_count'],
                   compiled_ops=(r.get('compiled') or {}).get('operator_count', ''),
                   npu_subgraphs=r.get('npu_subgraphs', ''), cpu_ops=r.get('cpu_ops', ''),
                   cpu_types=' '.join(f'{k}={v}' for k,v in r.get('cpu_types', {}).items()) or '-',
                   compiled_sha256=r.get('compiled_sha256', ''), compiled_bytes=r.get('compiled_bytes', ''),
                   sram=r.get('vela_report', {}).get('sram', ''), flash=r.get('vela_report', {}).get('flash', ''),
                   log=r['log'], compiler=version('ethos-u-vela'), accelerator='ethos-u55-32',
                   seconds=r['seconds'])


def write_summary(out, summary, stem='summary'):
    (out / (stem + '.json')).write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    rows = list(summary_rows(summary['results']))
    with (out / (stem + '.csv')).open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive(summary, path):
    """Keep small human-readable artifacts outside ignored work/ directories."""
    path.mkdir(parents=True, exist_ok=True)
    names = [path / (PREFIX + '_summary.csv'), path / (PREFIX + '_summary.json')]
    names.extend(path / (PREFIX + '_' + result['model'] + '.txt') for result in summary['results'])
    if any(item.exists() for item in names):
        raise FileExistsError('Archive already exists; choose another archive directory')
    archived = dict(summary, results=[])
    for item in summary['results']:
        dest = path / (PREFIX + '_' + item['model'] + '.txt')
        shutil.copyfile(ROOT / item['log'], dest)
        archived['results'].append(dict(item, work_log=item['log'], log=display(dest)))
    write_summary(path, archived, PREFIX + '_summary')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='new compilation output directory')
    parser.add_argument('--fetch', action='store_true', help='fetch only missing or changed fixtures for these five models')
    parser.add_argument('--fetch-only', action='store_true',
                        help='fetch and verify the five pinned model fixtures without running Vela')
    parser.add_argument('--archive-dir', type=Path, help='optional new summary/log archive directory')
    args = parser.parse_args()
    if args.fetch_only:
        if args.out is not None or args.archive_dir is not None:
            parser.error('--fetch-only does not take an output or archive directory')
        for spec in specimens(True):
            print(spec['model'], 'verified', display(spec['path']), flush=True)
        return
    if args.out is None:
        parser.error('--out is required for Vela compilation')
    if version('ethos-u-vela') != '5.3.0':
        raise RuntimeError('Use ethos-u-vela==5.3.0')
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f'Choose a new compilation output directory: {out}')
    fixtures = list(specimens(args.fetch))
    out.mkdir(parents=True, exist_ok=False)
    config = Path(vela.__file__).resolve().parents[1] / 'config_files/Arm/vela.ini'
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda spec: compile_model(spec, out), fixtures))
    summary = dict(vela_version=version('ethos-u-vela'), config_args=ARGS,
                   reference_config_path=str(config), reference_config_sha256=sha256(config.read_bytes()).hexdigest(),
                   scope='Vela compilation and generated FlatBuffer graph inspection; no Ethos-U hardware execution.',
                   results=results)
    write_summary(out, summary)
    if args.archive_dir:
        archive(summary, args.archive_dir.resolve())
    for r in results:
        print(r['model'], r['status'], r['original']['operator_count'],
              r.get('npu_subgraphs', '-'), r.get('cpu_ops', '-'), flush=True)
    if any(r['status'] != 'PASS' for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
