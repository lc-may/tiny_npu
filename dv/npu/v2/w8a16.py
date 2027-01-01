"""Generate six INT16 v2 fixtures and check a wider domain with the C model.

    python -B -m dv.npu.v2.w8a16
    python -B -m dv.npu.v2.w8a16 --extended
    bash dv/npu/v2/run.sh v2_opt_w16

Requires the pinned ESP-DL checkout for the original LT-DETRv2 weights.
Extended checks run independently and do not replace a staged suite.
"""

import argparse
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.espdl import load, package, weights
from tools.tinynpu.v2.graph.w8a16 import compile_w8a16
from tools.tinynpu.v2.isa import decode
from dv.npu.v2.suite import LIST, P1, ROOT, bind, check_upload, checked_name, packet

MODEL = Path("models/ltdetrv2/models/p4/ltdetrv2_s_512.espdl")


def packed(x):
    """One NHWC4 word holds two little-endian INT16 values."""
    return np.pad(x, ((0, 0), (0, 0), (0, x.shape[-1] % 2))).astype("<i2").tobytes()


def golden(x, w, bias, shifts, rounding):
    # Exact integer matmul. Products, sums and the scaling by a power of
    # two are exactly representable in binary64 within the accepted bounds.
    accum = x.astype(np.int64) @ w.astype(np.int64).T + bias
    value = accum / np.exp2(np.asarray(shifts, dtype=np.float64))
    if rounding == "even":
        result = np.rint(value)
    elif rounding == "up":
        result = np.floor(value + 0.5)
    elif rounding == "away":
        result = np.sign(value) * np.floor(np.abs(value) + 0.5)
    else:
        raise ValueError(rounding)
    return result.clip(-32768, 32767).astype(np.int16)


def projection(upstream):
    """Retain all 300 rows, the full K=4, and all 384 original output kernels."""
    g = load(upstream / MODEL)
    node = next(n for n in g.nodes if n.name == "val_1938")
    w, b = weights.gemm(g, node)
    if (
        g.shapes[node.inputs[0]] != (300, 4)
        or w.shape != (384, 4)
        or node.attrs.get("quant_type") != "W8A16"
    ):
        raise ValueError("Unexpected LT-DETRv2 val_1938 projection")
    shifts = (
        g.exponents[node.outputs[0]][0]
        - g.exponents[node.inputs[0]][0]
        - np.array(g.exponents[node.inputs[1]])
    )
    rng = np.random.default_rng(17)
    rng.integers(-32768, 32768, (3, 5, 4), dtype=np.int16)  # Skip the extreme fixture.
    x = rng.integers(-32768, 32768, (15, 20, 4), dtype=np.int16)
    x[0, :3] = [[0] * 4, [-32768] * 4, [32767] * 4]
    return x, w, b, shifts


def cases(proj):
    x = np.array(
        [
            -32768,
            -32767,
            -32512,
            -257,
            -256,
            -255,
            -129,
            -128,
            -127,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            127,
            128,
            129,
            255,
            256,
            257,
            32512,
            32766,
            32767,
        ],
        np.int16,
    ).reshape(5, 5, 1)
    yield "w16_edges", x, np.array([[1], [-1], [1], [1]], np.int8), 0, [0, 0, 1, 8], "away"
    w = np.array([[-128, 127, 1, 0], [127, -128, -127, 1], [1, -1, 2, -3]], np.int8)
    x = np.random.default_rng(17).integers(-32768, 32768, (3, 5, 4), dtype=np.int16)
    x[0, :3] = [[-32768, 32767, -32768, 0], [32767, -32768, 32767, -1], [0, 0, 0, 0]]
    yield "w16_extreme", x, w, [32767, -32768, 127], [7, 10, 9], "away"
    x, w, b, s = proj
    yield "w16_lt_1938", x, w[:4], b[:4], s[:4], "away"
    tie = np.array(
        [-32768, -32767, -32765, -257, -255, -253, -5, -3, -1, 1, 3, 5, 253, 255, 257, 32765, 32767, 0],
        np.int16,
    ).reshape(3, 6, 1)
    for rounding in ("even", "up"):
        yield "w16_" + rounding, tie, np.array([[1], [-1], [1], [-1]], np.int8), 0, [1, 1, 3, 3], rounding
    # Outputs 108..111 include four values where half-even differs from half-away.
    a = (x, w[108:112], b[108:112], s[108:112])
    if np.count_nonzero(golden(*a, "even") != golden(*a, "away")) != 4:
        raise ValueError("Unexpected val_1938 half-even sample")
    yield "w16_lt_even", *a, "even"


def check(name, x, w, b, shifts, rounding, program, folder=None):
    stream, params = program
    image = packed(x)
    gold = packed(golden(x, w, b, shifts, rounding))
    count = len(decode(stream)) // abi.DESC.size
    heads = [dict(address=abi.B, bytes=len(gold), stride=0)]
    model = SimpleNamespace(cmd=stream, params=params, params2=b"", heads=heads, steps=range(count))
    _, outputs, result = package._replay(model, image)
    if outputs != [gold]:
        got = np.frombuffer(outputs[0], "<i2")
        want = np.frombuffer(gold, "<i2")
        i = np.flatnonzero(got != want)[0]
        raise ValueError(f"{name} at {i}, C={got[i]}, NumPy={want[i]}")
    case = dict(
        name=name,
        count=count,
        words=len(stream) // 4,
        heads=heads,
        read_words=result.reads,
        write_words=result.writes,
    )
    if folder is not None:
        for key, offset, data, suffix in (
            ("cmd", LIST, stream, ".cmd"),
            ("params", 0, params, ".cmd.params"),
            ("image", abi.A - abi.BASE, image, ".cmd.rgbx"),
        ):
            case[key] = packet(folder, name + suffix, offset, data)
            check_upload(case[key])
        (folder / (name + ".gold")).write_bytes(gold)
    return case


def rejections():
    invalid = [
        ((1, 1, 1), [[128]], 0, 0, "away"),
        ((1, 1, 1), [[1]], 1 << 31, 0, "away"),
        ((1, 1, 1), [[127]], (1 << 31) - 1, 0, "away"),
        ((1, 1, 1), [[-128]], -(1 << 31), 0, "away"),
        ((1, 1, 1), [[1]], 0, -1, "away"),
        ((1, 1, 1), [[1]], 0, 32, "up"),
        ((1, 1, 1), [[1]], 0, 31, "even"),
        ((1, 1, 1), [[1]], 0, 1.5, "even"),
        ((1, 1, 5), [[-128] * 5], 0, 1, "away"),
        ((224, 224, 1), [[1]], 0, 0, "away"),
        ((1, 1, 1), [[1]] * 5, 0, 0, "away"),
        ((1, 1, 1), [[1]], np.uint64(1 << 63), 0, "away"),
        ((1, 1, 1), [[1]], 0, 0, "invalid"),
    ]
    for shape, w, b, s, mode in invalid:
        try:
            compile_w8a16(shape, w, b, s, rounding=mode)
        except ValueError:
            continue
        raise AssertionError((shape, w, b, s, mode))
    print(f"Caught {len(invalid)} invalid inputs")


def extended(proj, mode):
    """Check each original OC, every INT16 scalar code, and random projections."""
    x, w, b, s = proj
    rows = []
    for start in range(0, 384, 32):
        tile = slice(start, start + 32)
        program = compile_w8a16(x.shape, w[tile], b[tile], s[tile], rounding=mode)
        case = check(f"lt_{start}", x, w[tile], b[tile], s[tile], mode, program)
        rows.append(
            dict(
                rounding=mode,
                offset=start,
                channels=32,
                outputs=300 * 32,
                parameter_bytes=len(program.params),
                command_words=case["words"],
                read_words=case["read_words"],
                write_words=case["write_words"],
            )
        )
    w = np.array([[1], [-1], [1], [1]], np.int8)
    s = np.array([0, 0, 1, 8])
    program = compile_w8a16((32, 32, 1), w, 0, s, rounding=mode)
    for i, block in enumerate(np.arange(-32768, 32768, dtype=np.int16).reshape(-1, 32, 32, 1)):
        check(f"scalar_{i}", block, w, 0, s, mode, program)
    rng = np.random.default_rng(17)
    for i in range(64):
        w = rng.integers(-128, 128, (4, 4), dtype=np.int8)
        x = rng.integers(-32768, 32768, (2, 4, 4), dtype=np.int16)
        b = rng.integers(-(2**24), 2**24, 4, dtype=np.int32)
        s = rng.integers(0, 31 if mode == "even" else 32, 4)
        check(f"random_{i}", x, w, b, s, mode, compile_w8a16(x.shape, w, b, s, rounding=mode))
    print(f"PASS C {mode}, 115200 LT-DETRv2 outputs, 65536 signed input codes, 64 random projections")
    return rows


def prepare(folder, proj):
    plan = dict(target=TARGET, abi=ABI_ID, cases=[])
    for name, x, w, b, s, mode in cases(proj):
        program = compile_w8a16(x.shape, w, b, s, rounding=mode)
        item = check(name, x, w, b, s, mode, program, folder)
        bind(folder, plan, item)
        plan["cases"].append(item)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", type=checked_name, default="v2_opt_w16")
    parser.add_argument("--upstream", type=Path, default=ROOT / "work/espdl/upstream")
    parser.add_argument(
        "--extended", action="store_true", help="run extra C checks without writing a suite"
    )
    parser.add_argument("--report", type=Path, help="save per-tile CSV with --extended")
    args = parser.parse_args()
    if args.report and not args.extended:
        parser.error("--report needs --extended")
    rejections()
    proj = projection(args.upstream)
    if args.extended:
        rows = [row for mode in ("away", "even", "up") for row in extended(proj, mode)]
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("w", newline="") as f:
                writer = csv.DictWriter(f, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return
    dst = P1 / args.suite
    if dst.exists() or not dst.name.startswith("v2_"):
        raise ValueError("Use a new v2_* suite directory")
    P1.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=P1) as tmp:
        staged = Path(tmp) / dst.name
        staged.mkdir()
        prepare(staged, proj)
        staged.rename(dst)
    print(f"Prepared 6 C-checked W8A16 cases in {dst}")


if __name__ == "__main__":
    main()
