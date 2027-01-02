"""Check PP-OCRv6 S16 gates and recognize short and long public example lines.

    python -B -m dv.npu.v2.digits
    python -B -m dv.npu.v2.digits --wide

The NPU backend in this test is the v2 C model. No FPGA is required.
"""

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.espdl import (
    Graph,
    Node,
    digits,
    inputs,
    load,
    samples,
    segments,
    wide,
    wide_mac,
)
from tools.tinynpu.v2.espdl.inventory import UPSTREAM


def _check(g, node, inputs):
    calls = 0

    def run(program, image):
        nonlocal calls
        calls += 1
        if len(program.steps) != 1 or program.steps[0].op != abi.PW:
            raise AssertionError("Expected one pointwise descriptor")
        return segments.c_run(program, image)

    for x in inputs:
        actual = digits.execute(g, node, x, "p4", run)
        args = [x, *(g.constants[k] for k in node.inputs[1:])]
        (expected,) = wide.evaluate(g, node, args, "p4", {})
        np.testing.assert_array_equal(actual, expected, strict=True)
    return calls


def _extreme_weights():
    # A full 40-channel block and a one-channel tail. Repeated 0x8000 and
    # 0x7fff reach both limits of the PW digit-pair range. With fewer than
    # eight output channels ESP-DL stores the filter in plain OHWI order.
    k = 41
    codes = np.array([-32768, 32767, -1, 0, 1], dtype=np.int16)
    n = len(codes)
    w = np.repeat(codes, k).reshape(1, 1, k, n)
    node = Node("Conv", "extreme", ["x", "w"], ["y"], {"quant_type": "S16"})
    g = Graph(
        nodes=[node],
        inputs=["x"],
        outputs=["y"],
        shapes={"x": (1, 1, 1, k), "w": w.shape, "y": (1, 1, 1, n)},
        dtypes={name: "int16" for name in ("x", "w", "y")},
        exponents={"x": (-10,), "w": (-11,), "y": (0,)},
        constants={"w": w},
    )
    return _check(g, node, (np.full(g.shapes["x"], code, np.int16) for code in codes))


def _long_line(upstream, g):
    # The public example log contains a generic printed notice at this box.
    # This crop spans all 640 columns after resizing, unlike the short label.
    with Image.open(upstream / "examples/pp_ocr_v6/main/pp_ocr_v6.jpg") as image:
        rgb = np.asarray(image.convert("RGB"))
    (src,) = g.inputs
    x, width = inputs._ocr_line(rgb[1057:1075, 103:373], 48, 640, wide.exponent(g, src), np.int16)
    if width != 640:
        raise AssertionError("Expected a full-width line")
    return {src: x}


def _recognize(g, feed, charset, expected):
    out, schedule = segments.execute(g, feed, "p4", check=True)
    if sum(row["kind"] == "digits" for row in schedule) != 6:
        raise AssertionError("The S16 gate path did not run")
    (dst,) = g.outputs
    logits = out[dst]
    values = {**g.constants, **feed}
    for node in g.nodes:
        args = [values[k] if k else None for k in node.inputs]
        result = wide.evaluate(g, node, args, "p4", {})
        values.update(zip(node.outputs, result, strict=True))
    np.testing.assert_array_equal(logits, values[dst], strict=True)

    # Follow pp_ocr_v6_rec_postprocessor.cpp. Blank 0 resets the repeat
    # suppression. Only the emitted timesteps contribute to the score.
    if logits.shape[-1] != len(charset) or charset[0]:
        raise AssertionError("Unexpected OCR dictionary")
    ids = logits[0].argmax(axis=-1)
    emit = (ids != 0) & (ids != np.r_[0, ids[:-1]])
    text = "".join(charset[i] for i in ids[emit])
    if text != expected:
        raise AssertionError(f"CTC did not produce the expected public line {expected!r}")
    scores = np.ldexp(logits[0, emit].astype(np.float64), wide.exponent(g, dst))
    prob = 1.0 / np.exp(scores - scores.max(axis=-1, keepdims=True)).sum(axis=-1)
    print(f"  {ids.size} CTC steps, {logits.size} equal logits, {text}, mean confidence {prob.mean():.6f}")


def _check_wide(g, node, target, x):
    estimate = wide_mac.estimate(g, node)
    measured = Counter()

    def run(program, image):
        (step,) = program.steps
        if step.op != abi.PW:
            raise AssertionError("Expected a pointwise descriptor")
        result = segments.c_run(program, image)
        measured.update(
            calls=1,
            image=len(image),
            params=len(program.params) + len(program.params2),
            output=len(result),
            macs=len(image) * step.shape[-1],
        )
        return result

    actual = wide_mac.execute(g, node, x, target, run)
    args = [x, *(g.constants[k] for k in node.inputs[1:])]
    (expected,) = wide.evaluate(g, node, args, target, {})
    np.testing.assert_array_equal(actual, expected, strict=True)
    if not measured or any(estimate[k] != v for k, v in measured.items()):
        raise AssertionError(f"PW estimate {estimate} differs from measured {measured}")
    return measured


def test_wide(upstream):
    """Run small real layers and shapes crossing digit, channel and spatial boundaries."""
    total = Counter()
    rng = np.random.default_rng(174)
    for family, target, stem, index in (
        ("pp_ocr_v6", "p4", "pp_ocr_v6_rec_s16", 75),
        ("yolo26", "p4", "yolo26n_512_s8_p4", 303),
        ("yolo26", "s3", "yolo26n_512_s8_s3", 299),
        ("speaker_verification", "p4", "sv_tdnn_tiny_3s", 0),
    ):
        g = load(upstream / f"models/{family}/models/{target}/{stem}.espdl")
        node = g.nodes[index]
        if family == "speaker_verification":
            # Retain all 256 original 5x80 filters, limit the run to four output frames.
            g.shapes[node.inputs[0]] = (1, 8, 80)
            g.shapes[node.outputs[0]] = (1, 4, 256)
        x = rng.integers(-32768, 32768, size=g.shapes[node.inputs[0]], dtype=np.int16)
        total.update(_check_wide(g, node, target, x))
        print(f"  {stem} node {index} {node.op} PASS")

    for m, k, n in ((129, 5, 161), (2, 85, 16), (2, 86, 20), (1, 161, 162)):
        x = rng.integers(-32768, 32768, size=(1, m, k), dtype=np.int16)
        w = rng.integers(-32768, 32768, size=(k, n), dtype=np.int16)
        if k in (85, 86):
            # W=32767 has all digits 1. K=85 spans exactly 255 codes,
            # while K=86 requires a split even with a centering bias.
            w.fill(32767)
            x[0, 0] = -32768
            x[0, 1] = 32767
        attrs = {"quant_type": "S16", "input1_layout": "native_kn"}
        node = Node("MatMul", "boundary", ["x", "w"], ["y"], attrs)
        g = Graph(
            shapes={"x": x.shape, "w": w.shape, "y": (1, m, n)},
            dtypes=dict.fromkeys(("x", "w", "y"), "int16"),
            exponents={"x": (-12,), "w": (-12,), "y": (-2,)},
            constants={"w": w},
        )
        total.update(_check_wide(g, node, "p4", x))
    print(f"PASS 8 wide MAC checks, {total['calls']} PW runs, {total['macs']} physical INT8 MACs")


def test(upstream):
    values = np.arange(-32768, 32768, dtype=np.int32).astype(np.int16)
    planes = digits._digits(values).astype(np.int64)
    if planes.min() != -2 or planes.max() != 1:
        raise AssertionError("Unbounded INT16 decomposition")
    np.testing.assert_array_equal((planes << (2 * np.arange(8))[:, None]).sum(axis=0) + 10922, values)
    calls = _extreme_weights()
    rng = np.random.default_rng(35)
    header = upstream / "models/pp_ocr_v6/pp_ocr_v6_dict.hpp"
    charset = [
        bytes.fromhex(escaped.replace("\\x", "")).decode("utf-8")
        for escaped in re.findall(r'"([^"]*)"', header.read_text(encoding="utf-8"))
    ]
    for suffix in ("", "_w640"):
        path = upstream / f"models/pp_ocr_v6/models/p4/pp_ocr_v6_rec_s16{suffix}.espdl"
        print(path.name)
        g = load(path)
        _recognize(g, samples.example(path, g, upstream), charset, "示例分区B")
        if suffix:
            _recognize(g, _long_line(upstream, g), charset, "快递员可用该安全号码联系收件人")
        gates = [node for node in g.nodes if digits.supports(g, node)]
        if len(gates) != 6:
            raise AssertionError(f"{path.name} gate count {len(gates)}")
        for node in gates:
            shape = g.shapes[node.inputs[0]]
            calls += _check(
                g,
                node,
                (
                    np.full(shape, -32768, np.int16),
                    np.full(shape, 32767, np.int16),
                    np.arange(shape[-1], dtype=np.int16).reshape(shape),
                    rng.integers(-32768, 32768, shape, dtype=np.int16),
                ),
            )
    if calls != 106:
        raise AssertionError(f"Unexpected PW count {calls}")
    print(f"PASS 3 CTC trials, all INT16 codes, 12 original gates and extreme weights, {calls} extra PW runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--wide", action="store_true", help="run small optional S16 MAC checks only")
    args = parser.parse_args()
    if args.wide:
        test_wide(args.upstream)
    else:
        test(args.upstream)
