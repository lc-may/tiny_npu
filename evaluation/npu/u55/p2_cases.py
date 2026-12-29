"""P2 DENSE3 acceptance vectors, independent INT32 oracle and board results.

Weights retain the P1 OC4 format. The Python oracle evaluates the full
convolution before applying bias, requantization or an activation clamp.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import zlib

import numpy as np

from audit import REPORTS, save
from p1_cases import descriptor, make_plan, probe
from p1_models import ROOT
from vww import BASE, SLOTS


A, B = SLOTS
DENSE3 = 14
RELU6 = 1 << 8
SUITES = ('p2_dense', 'p2_reuse')
REUSE_MAX_CIN = 452


@dataclass
class DenseCase:
    name: str
    image: np.ndarray                # HWC
    weights: np.ndarray              # O, 3, 3, I
    quant: np.ndarray                # O, (bias, multiplier, shift)
    step: int = 1
    zx: int = 0
    zy: int = 0
    clip: tuple | None = None
    litert: np.ndarray | None = None

    @property
    def pads(self):
        h, w, _ = self.image.shape
        return (1 - int(self.step == 2 and h % 2 == 0), 1,
                1 - int(self.step == 2 and w % 2 == 0), 1)

    def encode(self):
        h, w, ci = self.image.shape
        co = self.weights.shape[0]
        assert ci % 4 == co % 4 == 0
        # Every OC4 contains all 9*Cin K entries in row-major tap order.
        packed = self.weights.reshape(co // 4, 4, -1).transpose(0, 2, 1).tobytes()
        quant = b''.join(struct.pack('<iII', *map(int, row)) for row in self.quant)
        cmd = descriptor(
            DENSE3, h, w, ci, co, step=self.step, pads=self.pads,
            weights=BASE, qparams=BASE + len(packed),
            zeros=(self.zx, self.zy, 0, self.zy),
            flags=RELU6 if self.clip is not None else 0,
            clip=self.clip if self.clip is not None else (-128, 127),
        )
        return cmd, packed + quant, self.image.tobytes()

    def reference(self):
        top, bottom, left, right = self.pads
        h, w, ci = self.image.shape
        co = self.weights.shape[0]
        x = np.pad(self.image.astype(np.int64) - self.zx,
                   ((top, bottom), (left, right), (0, 0)))
        # sliding_window_view returns Hout,Wout,C,Ky,Kx. Flatten the
        # transposed windows with exactly the logical NHWC tap order.
        patches = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(0, 1))
        patches = patches[::self.step, ::self.step].transpose(0, 1, 3, 4, 2)
        oh, ow = patches.shape[:2]
        assert (oh, ow) == ((h - 1) // self.step + 1, (w - 1) // self.step + 1)
        acc = patches.reshape(-1, 9 * ci) @ self.weights.reshape(co, -1).astype(np.int64).T
        acc += self.quant[:, 0]
        assert np.max(np.abs(acc)) < (1 << 31)
        product = acc * self.quant[:, 1]
        unit = np.left_shift(np.ones(co, dtype=np.int64), self.quant[:, 2])
        rounded = np.sign(product) * ((np.abs(product) + unit // 2) // unit)
        y = np.clip(rounded + self.zy, -128, 127)
        if self.clip is not None:
            y = np.clip(y, *self.clip)
        return y.astype(np.int8).reshape(oh, ow, co)

    def traffic(self, reuse):
        """Expected tensor DMA reads for the wide DENSE3 schedule."""
        h, w, ci = self.image.shape
        co = self.weights.shape[0]
        # The small-Cin fast path has a different tile schedule.
        if ci <= 140:
            return None
        oh, ow = (h - 1) // self.step + 1, (w - 1) // self.step + 1
        top, _, left, _ = self.pads
        groups = co // 4
        blocks = oh * ((ow + 3) // 4)
        valid_windows = sum(
            0 <= y * self.step + ky - top < h and
            0 <= x * self.step + kx - left < w
            for y in range(oh) for x in range(ow)
            for ky in range(3) for kx in range(3)
        )
        activation = valid_windows * (ci // 4) * groups
        retained = reuse and ci <= REUSE_MAX_CIN
        weight = 9 * ci * groups * (1 if retained else blocks)
        quant = 12 * groups
        return dict(activation_reads=activation, weight_reads=weight,
                    quant_reads=quant, expected_reads=activation + weight + quant,
                    resident_weight=retained)


def cases():
    # The P1 Vela probe was already verified by Arm Vela for U55-32.
    # Reuse the exact graph, PRNG input and weights for both C64 and C256.
    for ci in (64, 256):
        name = f'dense3_c{ci}'
        case, [x], ref = probe(name)
        w = case[4][1][1]
        q = np.tile([0, 1, 7], (ci, 1))
        yield DenseCase(name, x[0], w, q, litert=ref[0])

    rng = np.random.default_rng(20261228)
    # Cross the old 140-channel limit, then exercise large K and short OC4
    # tails. Stride-2 cases intentionally have different even/odd axes.
    for h, w, ci, co, step, zx, zy in [
        (3, 5, 140, 8, 1, -17, 11),
        (2, 5, 144, 12, 1, 43, -26),
        (7, 10, 512, 8, 2, -97, 21),
        (6, 7, 1024, 12, 2, 112, -9),
        (3, 6, 1280, 8, 1, -128, 17),
        (1, 1, 1280, 4, 1, 127, -11),
        # Identical geometry and three OC4 groups around the resident
        # cache limit, with three horizontal blocks and a one-pixel tail.
        (3, 9, 448, 12, 1, -61, 19),
        (3, 9, 452, 12, 1, -61, 19),
        (3, 9, 456, 12, 1, -61, 19),
    ]:
        x = rng.integers(-128, 128, (h, w, ci), dtype=np.int8)
        weights = rng.integers(-7, 8, (co, 3, 3, ci), dtype=np.int8)
        # Per-OC bias and different fixed-point scales exercise qparam
        # loading across channel groups, including negative signed bias.
        bias = np.arange(co, dtype=np.int64) * 71 - 257
        mul = np.arange(co, dtype=np.int64) % 3 + 1
        shift = np.arange(co, dtype=np.int64) % 2 + ci.bit_length()
        q = np.stack((bias, mul, shift), axis=1)
        yield DenseCase(f'dense_ci{ci}_{h}x{w}_s{step}', x, weights, q, step, zx, zy)

    # Each complete 3x3 center window has very large positive and negative
    # partial sums that cancel. Clipping or quantizing per segment would
    # destroy the center result. Boundary pixels exercise both saturation
    # signs because the nonzero input zero-point is the padding value.
    for ci, clip in [(256, None), (512, (3, 99))]:
        x = np.full((3, 3, ci), 80, dtype=np.int8)
        tap_sign = np.array([1, 1, 1, 1, 0, -1, -1, -1, -1], dtype=np.int8)
        lane_sign = np.array([31, -31, 63, -63], dtype=np.int8)
        weights = np.broadcast_to(
            (lane_sign[:, None] * tap_sign[None, :]).reshape(4, 3, 3, 1),
            (4, 3, 3, ci),
        ).copy()
        q = np.array([[-63, 1, 0], [-2, 1, 0], [1, 1, 0], [61, 1, 0]])
        name = f'dense_cancel_ci{ci}' + ('_relu6' if clip else '')
        case = DenseCase(name, x, weights, q, zx=-17, zy=3, clip=clip)
        expected = np.array([-60, 1, 4, 64], dtype=np.int8)
        if clip:
            expected = np.clip(expected, *clip)
        assert np.array_equal(case.reference()[1, 1], expected)
        yield case


def prepare(compare, suite='p2_dense'):
    folder = ROOT / suite
    folder.mkdir(exist_ok=True, parents=True)
    rows, plan = [], []
    for case in cases():
        cmd, params, image = case.encode()
        expected = case.reference()
        litert_diff = None
        if case.litert is not None:
            litert_diff = np.abs(case.litert.astype(np.int16) - expected)
            assert litert_diff.max() <= 1, (case.name, litert_diff.max())
        if not compare:
            make_plan(folder, case.name, cmd, params, image, B, expected.tobytes())
            continue
        prefix = folder / (case.name + '.cmd')
        for path, data in [(prefix, cmd), (Path(str(prefix) + '.params'), params),
                           (Path(str(prefix) + '.rgbx'), image)]:
            assert path.read_bytes() == data, path
        count, size, cycles, reads, writes = map(int, Path(str(prefix) + '.stats').read_text().split())
        raw = Path(str(prefix) + '.tensors').read_bytes()
        assert count == 1 and size == 4 * writes == len(raw) == expected.size
        actual = np.frombuffer(raw, dtype=np.int8).reshape(expected.shape)
        mismatch = np.argwhere(actual != expected)
        assert not len(mismatch), (case.name, mismatch[:10])
        plan.append(make_plan(folder, case.name, cmd, params, image, B, raw))
        h, w, ci = case.image.shape
        oh, ow, co = expected.shape
        row = dict(
            case=case.name, hin=h, win=w, cin=ci, cout=co, hout=oh, wout=ow,
            stride=case.step, zx=case.zx, zy=case.zy, fused_relu6=bool(case.clip),
            k_total=9 * ci, params_bytes=len(params), commands=count, cycles=cycles,
            reads=reads, writes=writes, elements=actual.size, oracle_unequal=0,
            litert_unequal=int(np.count_nonzero(litert_diff)) if litert_diff is not None else '',
            litert_max_lsb=int(litert_diff.max()) if litert_diff is not None else '',
        )
        traffic = case.traffic(suite == 'p2_reuse')
        if traffic is not None:
            assert reads == traffic['expected_reads'], (case.name, reads, traffic)
            row.update(traffic)
        rows.append(row)
    if compare:
        (folder / 'plan.json').write_text(json.dumps(dict(cases=plan), indent=2) + '\n')
        save(f'npu_{suite}_rtl.csv', rows)
        print('PASS', suite, len(rows), 'DENSE3 cases against full INT32 oracle,',
              sum(r['elements'] for r in rows), 'bytes')


def collect_board(variant, suite='p2_dense'):
    """Check every raw result and DMA counter against the simulation."""
    import csv
    import re

    with (REPORTS / f'npu_{suite}_rtl.csv').open() as stream:
        expected = {r['case']: r for r in csv.DictReader(stream)}
    folder = ROOT / suite
    directory = folder / ('board-' + variant)
    log = (directory / 'uart.log').read_text()
    assert 'FreeRTOS' in log and 'tick PASS' in log
    repeats = int(re.search(r'repeat=(\d+)', log).group(1))
    sha = re.search(r'fs_sha256=([\da-fA-F]{64})', log).group(1).lower()
    rows = []
    for name, ref in expected.items():
        gold = (folder / (name + '.gold')).read_bytes()
        for trial in range(1, repeats + 1):
            stem = name + '-npu' + (f'-r{trial}' if trial > 1 else '')
            raw = (directory / (stem + '.raw')).read_bytes()
            stats = json.loads((directory / (stem + '.json')).read_text(encoding='utf-8-sig'))
            assert raw == gold and len(raw) == int(ref['elements'])
            assert stats['status'] == 2 and stats['index'] == 0 and stats['rc'] == 0
            assert stats['hz'] == 54000000
            assert stats['cycles'] == stats['exec'] + stats['fetch'] + 1
            assert stats['reads'] == int(ref['reads']) and stats['writes'] == int(ref['writes'])
            rows.append(dict(
                variant=variant, sha256=sha, case=name, trial=trial,
                cin=ref['cin'], cout=ref['cout'], k_total=ref['k_total'],
                rtl_cycles=ref['cycles'], board_cycles=stats['cycles'],
                ms=f"{stats['cycles']/54000:.6f}", reads=stats['reads'],
                writes=stats['writes'], checked_bytes=len(raw),
                crc32=f'{zlib.crc32(raw):08X}', max_lsb=0,
            ))
    save(f'npu_{suite}_board.csv', rows)
    print('PASS', len(rows), 'board results,', sum(r['checked_bytes'] for r in rows), 'bytes')


def compare_reuse():
    """Check observed read savings against the tile-by-tile analytic count."""
    import csv

    def read(suite):
        with (REPORTS / f'npu_{suite}_rtl.csv').open() as stream:
            return {row['case']: row for row in csv.DictReader(stream)}

    dense, reuse = read('p2_dense'), read('p2_reuse')
    assert dense.keys() == reuse.keys()
    rows = []
    for case in cases():
        a, b = dense[case.name], reuse[case.name]
        ci = case.image.shape[-1]
        raw = (ROOT / 'p2_dense' / (case.name + '.gold')).read_bytes()
        assert raw == (ROOT / 'p2_reuse' / (case.name + '.gold')).read_bytes()
        assert a['writes'] == b['writes']
        saved = int(a['reads']) - int(b['reads'])
        traffic_a, traffic_b = case.traffic(False), case.traffic(True)
        expected = 0 if ci <= 140 else traffic_a['weight_reads'] - traffic_b['weight_reads']
        assert saved == expected, (case.name, saved, expected)
        rows.append(dict(
            case=case.name, cin=ci, cout=a['cout'],
            resident_weight=140 < ci <= REUSE_MAX_CIN,
            dense_cycles=a['cycles'], reuse_cycles=b['cycles'],
            dense_reads=a['reads'], reuse_reads=b['reads'],
            saved_words=saved, expected_saved_words=expected,
            read_reduction_pct=f"{100 * saved / int(a['reads']):.3f}",
            cycle_speedup=f"{int(a['cycles']) / int(b['cycles']):.6f}",
        ))
    save('npu_p2_reuse_compare.csv', rows)
    print('PASS', len(rows), 'cases; exact predicted read savings')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', choices=SUITES, default='p2_dense')
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--board', metavar='VARIANT')
    parser.add_argument('--compare-reuse', action='store_true')
    args = parser.parse_args()
    if args.compare_reuse:
        compare_reuse()
    elif args.board:
        collect_board(args.board, args.suite)
    else:
        prepare(args.compare, args.suite)
