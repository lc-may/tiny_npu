"""Build v2 spatial reduction vectors with python -B -m dv.npu.v2.reductions."""

import argparse
import json
import random
import tempfile
from pathlib import Path

from tools.tinynpu.v1.abi import A, B, BASE
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.graph.reductions import compile_reduction
from . import pruned, suite


def gold(data, kind, shape, axes, *, zero=0, output_zero=None, multiplier=1, shift=0):
    """Reduce signed input codes directly, with no knowledge of the emitted program."""
    h, w, c = shape
    values = memoryview(data).cast("b")
    rows = [range(h)] if 0 in axes else [[y] for y in range(h)]
    cols = [range(w)] if 1 in axes else [[x] for x in range(w)]
    expected = bytearray()
    for ys in rows:
        for xs in cols:
            for lane in range(c):
                codes = [values[(y * w + x) * c + lane] for y in ys for x in xs]
                if kind == "SUM":
                    v = (sum(codes) - len(codes) * zero) * multiplier
                    integer, fraction = divmod(abs(v), 2**shift)
                    magnitude = integer + int(2 * fraction >= 2**shift)
                    q = (zero if output_zero is None else output_zero) + (-magnitude if v < 0 else magnitude)
                    q = min(127, max(-128, q))
                elif kind == "REDUCE_MIN":
                    q = min(codes)
                elif kind == "REDUCE_MAX":
                    q = max(codes)
                else:
                    raise ValueError(kind)
                expected.append(q & 255)
    return bytes(expected)


def vectors():
    for kind in ("REDUCE_MAX", "REDUCE_MIN"):
        for tag, shape, axes in (
            ("odd_hw", (13, 11, 4), (0, 1)),
            ("mixed_hw", (8, 17, 8), (0, 1)),
            ("height", (11, 5, 8), (0,)),
            ("width", (3, 14, 4), (1,)),
            ("line", (1, 224, 4), (0, 1)),
            ("unit", (1, 1, 4), (0, 1)),
        ):
            yield kind, tag, shape, axes, dict(zero=-41)
    scale = dict(zero=-3, output_zero=11, multiplier=3, shift=5)
    yield "SUM", "dw_hw", (8, 8, 8), (0, 1), scale
    yield "SUM", "dw_height", (7, 9, 4), (0,), {}
    yield "SUM", "dw_width", (3, 6, 8), (1,), scale
    yield "SUM", "packed_hw", (9, 7, 4), (0, 1), scale
    yield "SUM", "packed_height", (13, 3, 4), (0,), scale
    yield "SUM", "packed_width", (5, 11, 8), (1,), scale
    yield "SUM", "ties", (1, 2, 4), (1,), dict(shift=1)


def data_for(kind, tag, shape):
    h, w, c = shape
    rng = random.Random(371 * h + 83 * w + c)
    data = bytearray(rng.randbytes(h * w * c))
    if tag == "ties":
        return bytes([1, 255, 3, 253, 0, 0, 0, 0])
    if kind != "SUM":
        # Force the only global extrema at the very last pixel, and
        # constant endpoint lanes to catch signed negation and padding bugs.
        for i in range(0, len(data), c):
            data[i : i + 4] = bytes((rng.randrange(100), (-rng.randrange(1, 101)) & 255, 128, 127))
        data[-c : -c + 2] = bytes((128, 127))
    return bytes(data)


def check_rejections():
    valid = dict(kind="REDUCE_MAX", shape=(3, 3, 4))
    for invalid in (
        dict(shape=(224, 224, 32)),
        dict(shape=(1, 1, 5)),
        dict(shape=(0, 1, 4)),
        dict(axes=()),
        dict(axes=(0, -3)),
        dict(axes=2),
        dict(y=A),
        dict(zero=128),
        dict(kind="REDUCE_MIN", base=A - 252),
        dict(kind="SUM", shift=32),
        dict(kind="SUM", shape=(17, 19, 16)),
        dict(output_zero=-1),
    ):
        try:
            compile_reduction(**{**valid, **invalid})
        except ValueError:
            continue
        raise ValueError(f"Unexpectedly accepted {invalid}")


def prepare(name):
    if not suite.checked_name(name).startswith("v2_"):
        raise ValueError("Choose a new v2_ suite name")
    dst = suite.P1 / name
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    check_rejections()
    suite.P1.mkdir(parents=True, exist_ok=True)
    plan = dict(target=TARGET, abi=ABI_ID, cases=[])
    with tempfile.TemporaryDirectory() as build, tempfile.TemporaryDirectory(dir=suite.P1) as tmp:
        reference = pruned.build_reference(build)
        root = Path(tmp)
        for kind, tag, shape, axes, options in vectors():
            key = kind.lower() + "_" + tag
            data = data_for(kind, tag, shape)
            expected = gold(data, kind, shape, axes, **options)
            stream, params = compile_reduction(kind, shape, axes, **options)
            trace, result = pruned.replay(reference, stream, params, data)
            if trace[-1] != expected:
                raise ValueError(f"{key}: C model differs from mathematical reference")
            item = dict(
                name=key,
                count=len(trace),
                words=len(stream) // 4,
                cmd=suite.packet(root, key + ".cmd", suite.LIST, stream),
                image=suite.packet(root, key + ".rgbx", A - BASE, data),
                heads=[dict(address=B, bytes=len(expected), stride=0)],
                read_words=result.reads,
                write_words=result.writes,
                reduction=dict(kind=kind, shape=shape, axes=axes, **options),
            )
            if params:
                item["params"] = suite.packet(root, key + ".params", 0, params)
            (root / (key + ".gold")).write_bytes(expected)
            suite.bind(root, plan, item)
            plan["cases"].append(item)
            print(f"C PASS {key} ({len(trace)} launches)")
        (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        root.rename(dst)
    print(f"Ready for BL4 DV and FPGA: {name} ({len(plan['cases'])} cases)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", default="v2_reductions")
    prepare(parser.parse_args().suite)
