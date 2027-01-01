"""Build stable channel ArgMax checks with python -B -m dv.npu.v2.argmax."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from tools.tinynpu.v1.abi import A, B, BASE, align4
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.graph.argmax import compile_argmax
from . import pruned, suite


def inputs(shape):
    h, w, c = shape
    # A padded lane may exceed every valid code. NumPy sees only logical C.
    data = np.full((h * w, align4(c)), 127, dtype=np.int8)
    x = data[:, :c]
    x[:] = np.random.default_rng(600 + c).integers(-128, 128, size=x.shape, dtype=np.int8)
    x[0] = -128
    x[1] = 127
    x[2] = -128
    x[2, -1] = 127
    x[3] = -128
    x[3, -1] = -127
    x[4] = -1
    x[4, c // 2] = x[4, -1] = 17
    if c > 2:
        x[5] = -128
        x[5, 1] = x[5, -1] = -2
    # If there is enough room, force each possible winning channel.
    if h * w >= c + 6:
        x[6 : 6 + c] = -128
        np.fill_diagonal(x[6 : 6 + c], 127)
    gold = np.zeros((h * w, 4), dtype=np.uint8)
    gold[:, 0] = np.argmax(x, axis=-1)
    return data.tobytes(), gold.tobytes()


def check_rejections():
    for invalid in (
        (1, 1, 0),
        (1, 1, 129),
        (1, 225, 4),
        (0, 1, 4),
        (1, 2, 3, 4),
        (1, None, 4),
        (1, 2, 3.5),
        (33, 32, 128),
    ):
        try:
            compile_argmax(invalid)
        except ValueError:
            continue
        raise ValueError(f"Unexpectedly accepted {invalid}")
    compile_argmax((32, 32, 128))  # 64 KiB exactly at the first MAX


def check_channels(reference):
    """Test every legal index for every channel count without enlarging the board suite."""
    pixels = 0
    for c in range(1, 129):
        shape = (1, c + 6, c)
        data, gold = inputs(shape)
        stream, params = compile_argmax(shape)
        trace, _ = pruned.replay(reference, stream, params, data)
        if trace[-1] != gold or gold[24::4] != bytes(range(c)):
            raise ValueError(f"ArgMax sweep failed at C={c}")
        pixels += c + 6
    print(f"C + NumPy PASS all legal channel counts and winning indices ({pixels} pixels)")


def prepare(name):
    if not suite.checked_name(name).startswith("v2_"):
        raise ValueError("Choose a new v2_ suite name")
    dst = suite.P1 / name
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    check_rejections()
    suite.P1.mkdir(parents=True, exist_ok=True)
    plan = dict(target=TARGET, abi=ABI_ID, cases=[])
    shapes = (
        (1, 5, 1),
        (3, 7, 2),
        (2, 5, 3),
        (4, 7, 4),
        (3, 5, 5),
        (3, 9, 13),
        (5, 9, 31),
        (1, 9, 128),
    )
    with tempfile.TemporaryDirectory() as build, tempfile.TemporaryDirectory(dir=suite.P1) as tmp:
        reference = pruned.build_reference(build)
        check_channels(reference)
        root = Path(tmp)
        for shape in shapes:
            h, w, c = shape
            key = f"argmax_{h}x{w}x{c}"
            stream, params = compile_argmax(shape)
            data, gold = inputs(shape)
            trace, result = pruned.replay(reference, stream, params, data)
            if trace[-1] != gold:
                raise ValueError(f"{key}: C model differs from NumPy ArgMax")
            item = dict(
                name=key,
                count=len(trace),
                words=len(stream) // 4,
                cmd=suite.packet(root, key + ".cmd", suite.LIST, stream),
                params=suite.packet(root, key + ".params", 0, params),
                image=suite.packet(root, key + ".rgbx", A - BASE, data),
                heads=[dict(address=B, bytes=len(gold), stride=0)],
                read_words=result.reads,
                write_words=result.writes,
                argmax=dict(shape=shape, axis=-1, output="OC4 [index, 0, 0, 0]"),
            )
            (root / (key + ".gold")).write_bytes(gold)
            suite.bind(root, plan, item)
            plan["cases"].append(item)
            print(f"C + NumPy PASS {key} ({len(trace)} launches, {len(stream) // 4} words)")
        (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        root.rename(dst)
    print(f"Ready for BL4 DV and FPGA: {name} ({len(plan['cases'])} cases)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", default="v2_argmax")
    prepare(parser.parse_args().suite)
