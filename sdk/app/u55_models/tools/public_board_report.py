"""Collect independently verified FPGA results for the public U55 model suites."""
import sys
import argparse
import csv
import hashlib
import json
import re
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from statistics import mean


# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .common import REPORTS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(name, rows, report_dir=REPORTS):
    with (report_dir / f'npu_u55_public_{name}.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(board, report_dir=REPORTS):
    folder = board.parent
    plan = json.loads((folder / 'plan.json').read_text())
    log = (board / 'uart.log').read_text()
    assert 'BOOT=True' in log and 'FreeRTOS V11.3.3 sram+yolo tick PASS' in log
    run = re.search(r'fs_sha256=([0-9a-fA-F]{64}) repeat=(\d+)', log)
    firmware = re.search(r'firmware_sha256=([0-9a-fA-F]{64})', log)
    assert run and firmware
    repeat = int(run[2])
    for entry in (plan, *plan['cases']):
        for key in ('params', 'params2', 'rhs', 'image', 'cmd'):
            packet = entry.get(key)
            if not packet:
                continue
            data = (folder / packet['file']).read_bytes()
            assert len(data) == packet['length'] and zlib.crc32(data) == packet['crc']
            assert ('W {} addr=0x{:08X} bytes={} crc={:08X} PASS'.format(
                packet['file'], 0x30000000 + packet['offset'], len(data), packet['crc'])) in log

    rows, outputs = [], []
    params, params2 = plan.get('params'), plan.get('params2')
    for case in plan['cases']:
        name = case['name']
        classes = case['valid_classes']
        ref_data = (folder / case['reference_file']).read_bytes()
        assert len(ref_data) == classes
        dtype = case['reference_dtype']
        assert dtype in ('int8', 'uint8')
        ref = list(struct.unpack(f'{classes}{"b" if dtype == "int8" else "B"}', ref_data))
        offset = case['output_offset']
        scale = case['reference_scale']
        assert offset == (128 if dtype == 'uint8' else 0)
        gold = (folder / f'{name}.gold').read_bytes()
        assert len(gold) == sum(h['bytes'] for h in case['heads']) and len(gold) >= classes
        if case.get('params'):
            params, params2 = case['params'], case.get('params2')
        parameter_bytes = sum(p['length'] for p in (params, params2) if p)
        is_hybrid = bool(case.get('hybrid'))
        commands = case['npu_count'] if is_hybrid else case['count']
        cpu_stages = case['cpu_count'] if is_hybrid else 0
        stages = case['stage_count'] if is_hybrid else 1
        for trial in range(1, repeat + 1):
            stem = f'{name}-npu' + (f'-r{trial}' if trial > 1 else '')
            raw = (board / f'{stem}.raw').read_bytes()
            stats = json.loads((board / f'{stem}.json').read_text())
            assert raw == gold and f'{stem} matched={len(raw)} bytes PASS' in log
            assert stats['rc'] == 0 and stats['hz'] == 54000000
            assert stats['cycles'] == stats['fetch'] + stats['exec'] + commands
            if is_hybrid:
                assert stats['stages_completed'] == stages and stats['stage_index'] + 1 == stages
                assert stats['npu_commands'] == commands and stats['cpu_stages'] == cpu_stages
                assert stats['npu_status'] == 2
            else:
                assert stats['status'] == 2 and stats['index'] + 1 == commands
            # Check the CRC returned by the board separately for each readback block.
            start = log.index(f'{stem} rc=')
            end = log.index(f'{stem} matched=', start)
            chunks = re.findall(r'head stride=\d+ bytes=(\d+) crc=([0-9A-Fa-f]{8})', log[start:end])
            cursor = 0
            for length, crc in chunks:
                length = int(length)
                assert zlib.crc32(raw[cursor:cursor + length]) == int(crc, 16)
                cursor += length
            assert cursor == len(raw)

            actual = [q + offset for q in struct.unpack(f'{classes}b', raw[:classes])]
            diff = [abs(a - b) for a, b in zip(actual, ref)]
            top = max(range(classes), key=actual.__getitem__)
            ref_top = max(range(classes), key=ref.__getitem__)
            kernel_ticks = stats.get('cpu_kernel_ticks', 0)
            label = case.get('label')
            rows.append(dict(suite=folder.name, model=case['model'], sample=case['sample'],
                             trial=trial, protocol='H' if is_hybrid else 'R',
                             npu_commands=commands, cpu_stages=cpu_stages, stages=stages,
                             parameter_bytes=parameter_bytes, input_bytes=case['image']['length'],
                             classes=classes, checked_bytes=len(raw), crc32=f'{zlib.crc32(raw):08X}',
                             npu_cycles=stats['cycles'], fetch_cycles=stats['fetch'], exec_cycles=stats['exec'],
                             dma_reads=stats['reads'], dma_writes=stats['writes'],
                             cpu_kernel_ticks=kernel_ticks, cpu_ticks=stats['cpu_ticks'],
                             npu_ms=round(stats['cycles'] / 54000, 9),
                             cpu_kernel_ms=round(kernel_ticks / 27000, 9),
                             runtime_ms=round(stats['cpu_ticks'] / 27000, 9),
                             output_dtype=dtype, output_scale=scale, output_zero=case['reference_zero'],
                             unequal=sum(d != 0 for d in diff), max_lsb=max(diff),
                             mae_lsb=round(mean(diff), 9), max_abs=round(max(diff) * scale, 9),
                             mae_abs=round(mean(diff) * scale, 9),
                             top1=top, reference_top1=ref_top, top1_equal=int(top == ref_top),
                             label=label, label_equal=int(top == label) if label is not None else '',
                             fpga_sha256=run[1].lower(), firmware_sha256=firmware[1].lower()))
            if trial == 1:
                outputs.append(dict(suite=folder.name, model=case['model'], sample=case['sample'],
                                    dtype=dtype, classes=classes,
                                    input_kind=case.get('input_kind', case.get('source', 'Penn-Fudan photo')),
                                    label=case.get('label', ''), source_file=case.get('source_file', ''),
                                    raw_sha256=digest(raw), litert_sha256=digest(ref_data),
                                    output_hex=bytes(q & 255 for q in actual).hex(),
                                    litert_hex=ref_data.hex()))
    suite = folder.name.removeprefix('u55_public_').removeprefix('u55_')
    (report_dir / f'npu_u55_public_{suite}_uart.txt').write_text(log, encoding='utf8')
    (report_dir / f'npu_u55_public_{suite}_plan.json').write_text(
        json.dumps(plan, indent=2) + '\n', encoding='utf8')
    return rows, outputs


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['suite'], row['model']].append(row)
    summary = []
    for (suite, model), group in groups.items():
        first = group[0]
        samples = [r for r in group if r['trial'] == 1]
        summary.append(dict(suite=suite, model=model, samples=len(samples), trials=len(group),
                            npu_commands=first['npu_commands'], cpu_stages=first['cpu_stages'],
                            parameter_bytes=first['parameter_bytes'], input_bytes=first['input_bytes'],
                            classes=first['classes'], checked_bytes=sum(r['checked_bytes'] for r in group),
                            mean_npu_cycles=round(mean(r['npu_cycles'] for r in group), 3),
                            mean_npu_ms=round(mean(r['npu_ms'] for r in group), 6),
                            mean_cpu_kernel_ms=round(mean(r['cpu_kernel_ms'] for r in group), 6),
                            mean_runtime_ms=round(mean(r['runtime_ms'] for r in group), 6),
                            max_lsb=max(r['max_lsb'] for r in samples),
                            mae_lsb=round(mean(r['mae_lsb'] for r in samples), 6),
                            max_abs=max(r['max_abs'] for r in samples),
                            top1_matches=sum(r['top1_equal'] for r in samples)))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('board', type=Path, nargs='+', help='board run directory under work/p1')
    parser.add_argument('--out', type=Path, default=REPORTS, help='report output directory')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, outputs = [], []
    for board in args.board:
        trials, vectors = collect(board, args.out)
        rows.extend(trials)
        outputs.extend(vectors)
    save('board', rows, args.out)
    save('outputs', outputs, args.out)
    save('summary', summarize(rows), args.out)
    print(f'PASS {len(rows)} board runs, {sum(r["checked_bytes"] for r in rows)} checked bytes')
