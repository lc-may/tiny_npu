"""Build v2_native for C, BL4 RTL simulation and TNV2 FPGA execution.

python -B -m dv.npu.v2.native [--upstream work/espdl/upstream]

The device packets use actual compiler descriptors. A second integer or graph
reference validates each complete physical output before the suite is published.
"""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.espdl import (
    compiler,
    native,
    reader,
    samples,
    segments,
    staged,
    weights,
)
from tools.tinynpu.v2.isa import encode

from . import suite
from .staged import models


class Cases(staged.Packets):
    def add(self, label, packet, expected, reads, writes):
        program, image = packet
        self.prefix = suite.checked_name(label)
        raw = self(program, image)
        view = np.frombuffer(raw, dtype=expected.dtype).reshape(expected.shape)
        np.testing.assert_array_equal(view, expected, err_msg=label, strict=True)
        case = self.cases[-1]
        if (case["read_words"], case["write_words"]) != (reads, writes):
            raise ValueError(f"{label} DMA counters disagree with reference ({reads}, {writes})")
        for key in suite.KEYS:
            if key in case:
                suite.check_upload(case[key])
        print(f"PASS {label} {len(program.steps)} launches {len(raw)} output bytes")


def _stream(steps, image, expected, address=abi.B, params=b""):
    cmd = encode(b"".join(s.pack() for s in steps))
    heads = [{"name": "out", "address": address, "bytes": expected.nbytes}]
    p = compiler.Program(cmd, params, heads, steps, image.shape, False)
    return p, image.tobytes()


def moves(cases):
    move = native.move_step
    x = (np.arange(77, dtype="<u4") * 0x1030507 + 0x76543210).reshape(7, 11)
    n = x.size
    for label, step, out in (
        ("copy", move(7, 11, 1, 1), x),
        ("reverse_x", move(7, 11, 21, 1, src_inner=-1, src_offset=10), x[:, ::-1]),
        ("reverse_y", move(7, 11, 1, -21, dst_offset=66), x[::-1]),
        ("transpose", move(7, 11, 1, -69, dst_inner=7), x.T),
        ("broadcast", move(7, 11, 1, 1, src_inner=0), np.repeat(x.ravel()[:7, None], 11, axis=1)),
    ):
        cases.add(label, _stream([step], x, out), out, n, n)

    # Initialize all gaps by command. FPGA, RTL and C have different prior RAM contents.
    padded = np.zeros((7, 22), "<u4")
    padded[:, 1::2] = x
    steps = [move(7, 22, 0, 1, src_inner=0, zero=True), move(7, 11, 1, 2, dst_inner=2, dst_offset=1)]
    cases.add("zero_interleave", _stream(steps, x, padded), padded, n * 3, n * 3)

    # Touch the top bits of both offsets without allocating a padded source image.
    high = abi.SLOT_BYTES // 4 - n
    steps = [move(7, 11, 1, 1, dst_offset=high), move(7, 11, 1, 1, src_offset=high, src=abi.B, dst=abi.C)]
    cases.add("copy_high_offset", _stream(steps, x, x, abi.C), x, n * 2, n * 2)


def _q22(x, bits, target, table):
    # Use exact quotient and remainder, independent of RTL restoring division.
    delta = x.max(axis=1, keepdims=True).astype(np.int64) - x
    terms = np.minimum(table.astype(np.int64), 1 << 22)[delta]
    total = terms.sum(axis=1, keepdims=True)
    q, r = np.divmod(terms << bits, np.maximum(total, 1))
    inc = (2 * r > total) | ((2 * r == total) & ((q % 2 == 1) | (target == "s3")))
    return np.where(total > 0, np.minimum(q + inc, 127), 0).astype(np.int8)


def softmax(cases, rng):
    table = np.rint(np.exp(-np.arange(256, dtype=np.float64) / 8) * native.EXP_SCALE).astype("<u4")
    for target in ("p4", "s3"):
        for bits, cols in ((8, 256), (9, 400), (11, 400)):
            x = rng.integers(-100, 100, (6, cols), dtype=np.int8)
            x[0] = 0
            x[1] = -128
            x[1, 0] = 127
            x[2:4] %= 8
            expected = _q22(x, bits, target, table)
            words = x.size // 4
            packet = native.softmax_program(x, bits, target)
            cases.add(f"{target}_q22_{bits}", packet, expected, 256 + 3 * words, words)
        # 169/512 and 5/512 round exactly halfway at eight fractional bits.
        # Include both quotient parities to distinguish ties-to-even and half-up.
        ties = np.zeros(256, dtype="<u4")
        ties[:3] = [169, 5, 87]
        x = np.array([[1, 1, 1, 0], [2, 2, 0, 0]], np.int8)
        out = _q22(x, 8, target, ties)
        step = native.softmax_step(2, 4, 8, target)
        cases.add(f"{target}_q22_tie", _stream([step], x, out, params=ties.tobytes()), out, 262, 2)


def _dot(x, w, bias, shifts, target, relu):
    # The signed 48-bit sum wraps before shifting, not after saturation.
    z = (x.astype(np.int64) * w).sum(axis=1) + np.asarray(bias, np.int64)
    z = (z + (1 << 47)) % (1 << 48) - (1 << 47)
    divisor = 1 << np.asarray(shifts, np.int64)
    if target == "s3":
        y = (z + divisor // 2) // divisor
    else:
        y = np.sign(z) * ((np.abs(z) + divisor // 2) // divisor)
    return y.clip(0 if relu else -32768, 32767).astype("<i2")


def dots(cases, rng):
    def test(label, x, w, bias, shifts, target="p4", relu=False):
        out = _dot(x, w, bias, shifts, target, relu)
        packet = native.dot_program(x, w, bias, shifts, target, relu=relu)
        cases.add(label, packet, out, x.size, len(x))

    x = np.array([[-32768, 32767], [-3, 3], [-1, -1], [1, 1], [3, -3], [32767, -32768]], "<i2")[:, None, :]
    w = np.ones((1, 2), "<i2")
    for target in ("p4", "s3"):
        test(f"{target}_half", x, w, (0, 0), (1, 1), target)
        test(f"{target}_wrap48", x, w, ((1 << 47) - 1, -(1 << 47)), (47, 47), target)
    test("saturate", x, np.array([[-32768, 32767]], "<i2"), (-40000, 40000), (0, 0))
    test("relu", x, w, (-1, 1), (0, 2), relu=True)
    test(
        "max_k",
        np.full((1, 4095, 2), -32768, "<i2"),
        np.tile(np.array([-32768, 32767], "<i2"), (4095, 1)),
        (1 << 34, -(1 << 35)),
        (28, 30),
    )
    test(
        "max_rows_w8a16",
        rng.integers(-32768, 32768, (224, 3, 2), dtype=np.int16),
        rng.integers(-128, 128, (3, 2), dtype=np.int8),
        (123456, -654321),
        (8, 11),
        "s3",
    )

    # A -> B -> A reorganizes K-major pairs. The following B dot must see the
    # previous launch's writes. Move the result to C in reverse order.
    m, k = 5, 7
    x = rng.integers(-32000, 32000, (k, m, 2), dtype=np.int16)
    w = rng.integers(-32768, 32768, (k, 2), dtype=np.int16)
    bias = (2398391296, -2398391296)
    shifts = (17, 18)
    out = _dot(x.transpose(1, 0, 2), w, bias, shifts, "p4", False)[::-1]
    steps = [
        native.move_step(k, m, 1, 1 - (m - 1) * k, dst_inner=k),
        native.move_step(m, k, 1, 1, src=abi.B, dst=abi.A),
        native.dot_step(m, k, bias, shifts, "p4"),
        native.move_step(1, m, 1, 1, src_inner=-1, src_offset=m - 1, src=abi.B, dst=abi.C),
    ]
    cases.add(
        "move_dot_move", _stream(steps, x, out, abi.C, w.tobytes()), out, 4 * m * k + m, 2 * m * k + 2 * m
    )


def _yolo(cases, g, node, x, y, index, target):
    # Pack three real output pixels: both padded corners and an interior point.
    # For PW cover all 4 channels, for DW and 3x3 use the first output pair.
    w, bias, group = weights.conv(g, node)
    co, kh, kw, _ = w.shape
    _, h, width, c = x.shape
    coords = ((0, 0), (h // 2, width // 2), (h - 1, width - 1))
    px = np.pad(x[0], ((kh // 2, kh // 2), (kw // 2, kw // 2), (0, 0)))
    patches = np.stack([px[i : i + kh, j : j + kw] for i, j in coords])
    shift = g.exponents[node.outputs[0]][0] - g.exponents[node.inputs[0]][0] - g.exponents[node.inputs[1]][0]
    if (co, kh, kw, c, group) != {193: (64, 3, 3, 64, 64), 204: (4, 1, 1, 16, 1), 295: (16, 3, 3, 256, 1)}[
        index
    ]:
        raise ValueError("Unexpected YOLO26 geometry")
    label = {193: "dw3", 204: "pw", 295: "conv3"}[index]
    for first in range(0, co if index == 204 else 2, 2):
        pair = slice(first, first + 2)
        rhs = w[pair].reshape(2, -1).T
        if group > 1:
            lhs = patches[..., pair].reshape(len(coords), -1, 2)
        else:
            lhs = np.repeat(patches.reshape(len(coords), -1, 1), 2, axis=2)
        expected = np.stack([y[0, i, j, pair] for i, j in coords])
        packet = native.dot_program(lhs, rhs, bias[pair], (shift, shift), target)
        cases.add(
            f"{target}_y26_{index}_{label}_k{len(rhs)}_oc{first}", packet, expected, lhs.size, len(coords)
        )


def real(cases, root):
    for _, row in models("y26"):
        if "512" not in row["model"]:
            continue
        path = root / row["path"]
        if sha256(path.read_bytes()).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Wrong ESP-DL revision: {path}")
        target = row["target"]
        g = reader.load(path)
        values = {**g.constants, **samples.example(path, g, root)}
        uses = Counter(k for n in g.nodes for k in n.inputs)
        state = {}
        for i, node in enumerate(g.nodes):
            if i == 112:
                if not native.supports_softmax(g, node, g.nodes[i + 1]):
                    raise ValueError("Cannot match YOLO26 Softmax")
                logits = values[node.inputs[0]][0, 0, :4]
            segments._one(g, node, values, target, state)
            if i == 113:
                out = values[node.outputs[0]][0, 0, :4]
                packet = native.softmax_program(logits, 8, target)
                words = out.size // 4
                cases.add(f"{target}_y26_q22", packet, out, 256 + 3 * words, words)
            if i in (193, 204, 295):
                _yolo(cases, g, node, values[node.inputs[0]], values[node.outputs[0]], i, target)
            if i == 295:
                break
            for k in node.inputs:
                uses[k] -= 1
                if not uses[k]:
                    values.pop(k, None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=suite.ROOT / "work/espdl/upstream")
    args = p.parse_args()
    folder = suite.P1 / "v2_native"
    folder.mkdir(parents=True, exist_ok=True)
    cases = Cases(folder)
    rng = np.random.default_rng(0x5359)
    moves(cases)
    softmax(cases, rng)
    dots(cases, rng)
    real(cases, args.upstream)
    total = sum(
        sum(c[k]["length"] for k in suite.KEYS if k in c) + c["heads"][0]["bytes"] for c in cases.cases
    )
    if total > 512 * 1024:
        raise ValueError(f"Serial payload too large: {total} bytes")
    cases.finish()
    print(f"Prepared v2_native: {len(cases.cases)} cases, {total} bytes upload + readback")


if __name__ == "__main__":
    main()
