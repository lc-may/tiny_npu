"""Build signed SUM / scaled MEAN cases for the TinyNPU v2 GAP divider."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from tools.tinynpu.v1.abi import A, BASE, GAP, align4
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.espdl.compiler import lower
from tools.tinynpu.v2.espdl.reader import Graph, Node
from . import pruned, suite


def model(kind, shape, d):
    out = (1, 1, 1, shape[-1])
    return Graph(
        nodes=[Node(kind, kind, ["x", "axes"], ["y"], {"quant_type": "S8", "keepdims": 1})],
        inputs=["x"],
        outputs=["y"],
        shapes={"x": shape, "axes": (2,), "y": out},
        exponents={"x": (-5,), "y": (d - 5,)},
        dtypes={"x": "int8", "axes": "int64", "y": "int8"},
        constants={"axes": np.array([1, 2], np.int64)},
    )


def vectors():
    # Two signed samples cover every reachable sum, including -256 and +254.
    sums = np.arange(-256, 255, dtype=np.int16)
    data = np.stack([sums // 2, sums - sums // 2]).astype(np.int8).reshape(1, 2, 1, -1)
    yield "sum_sat", "ReduceSum", data, 0, "p4"
    yield "sum_max_shift", "ReduceSum", data, -7, "s3"
    for target in ("p4", "s3"):
        yield "sum_ties_" + target, "ReduceSum", data, 1, target
        yield "mean_ties_" + target, "ReduceMean", data, 0, target
        rng = np.random.default_rng(618)
        for h, w, c, d in ((7, 7, 16, -3), (48, 24, 16, -2), (12, 6, 128, -3)):
            x = rng.integers(-128, 128, size=(1, h, w, c), dtype=np.int8)
            x[..., 0] = -128
            x[..., 1] = 127
            yield f"mean_{h}x{w}_{target}", "ReduceMean", x, d, target


def golden(kind, x, d, target):
    # Work in exact integer units. P4 here means Tiny's ties-away arithmetic.
    total = x.sum(axis=(0, 1, 2), dtype=np.int64) << max(-d, 0)
    count = 1 if kind == "ReduceSum" else x.shape[1] * x.shape[2]
    denominator = count << max(d, 0)
    if target == "s3":
        code = (2 * total + denominator) // (2 * denominator)
    else:
        code = np.sign(total) * ((2 * np.abs(total) + denominator) // (2 * denominator))
    return code.clip(-128, 127).astype(np.int8).tobytes() + bytes(align4(code.size) - code.size)


def prepare(name):
    if not suite.checked_name(name).startswith("v2_"):
        raise ValueError("Expected a new v2_ suite")
    dst = suite.P1 / name
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    suite.P1.mkdir(parents=True, exist_ok=True)
    plan = dict(target=TARGET, abi=ABI_ID, cases=[])
    with tempfile.TemporaryDirectory() as build, tempfile.TemporaryDirectory(dir=suite.P1) as tmp:
        reference = pruned.build_reference(build)
        root = Path(tmp)
        for key, kind, data, d, target in vectors():
            program = lower(model(kind, data.shape, d), target)
            if len(program.steps) != 1 or program.steps[0].op != GAP or program.params or program.params2:
                raise ValueError(f"{key} did not lower to a single parameter-free GAP")
            image = program.image(data)
            expected = golden(kind, data, d, target)
            trace, result = pruned.replay(reference, program.cmd, b"", image)
            if trace != [expected] or result.reads * 4 != len(image) or result.writes * 4 != len(expected):
                raise ValueError(f"{key} result or DMA count differs from the independent reference")
            item = dict(
                name=key,
                count=1,
                words=len(program.cmd) // 4,
                cmd=suite.packet(root, key + ".cmd", suite.LIST, program.cmd),
                image=suite.packet(root, key + ".rgbx", A - BASE, image),
                heads=[dict(address=program.heads[0]["address"], bytes=len(expected), stride=0)],
                read_words=result.reads,
                write_words=result.writes,
            )
            (root / (key + ".gold")).write_bytes(expected)
            suite.bind(root, plan, item)
            plan["cases"].append(item)
        (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        root.rename(dst)
    print(f"Prepared {name} with {len(plan['cases'])} C-checked cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", default="v2_scaled_reductions")
    prepare(parser.parse_args().suite)
