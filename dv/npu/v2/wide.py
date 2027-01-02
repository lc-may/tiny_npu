"""Check wide integer operations and compare every baseline INT8 node.

OPENBLAS_NUM_THREADS=1 python -B -m dv.npu.v2.wide
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from tools.tinynpu.v2.espdl import Graph, Node, inputs, load, reference, samples, wide
from tools.tinynpu.v2.espdl.inventory import ROOT, UPSTREAM


def _rounding():
    x = np.arange(-32768, 32768, dtype=np.int64)
    for shift, divisor in ((-1, 1), (-5, 3), (2, 1)):
        values = x * 2.0**shift / divisor
        for mode, expected in (
            ("s3", np.floor(values + 0.5)),
            ("p4", np.rint(values)),
            ("tiny", np.sign(values) * np.floor(np.abs(values) + 0.5)),
        ):
            for dtype in (np.int8, np.int16):
                limits = np.iinfo(dtype)
                codes = expected.clip(limits.min, limits.max).astype(dtype)
                actual = wide.requantize(x, shift, dtype, mode, divisor)
                np.testing.assert_array_equal(actual, codes, strict=True)
    for shift, divisor in ((-61, 1), (0, 0), (55, 1)):
        with np.testing.assert_raises(ValueError):
            wide.requantize(x, shift, np.int16, divisor=divisor)


def _lut():
    x = np.arange(-32768, 32768, dtype=np.int32).astype(np.int16)
    for step in (32, 256):
        table = np.arange(65536 // step + 1, dtype=np.int16)
        node = Node("Sqrt", "sqrt", ["x"], ["y"], {"lut": "table", "int16_lut_step": step})
        g = Graph(shapes={"y": x.shape}, dtypes={"y": "int16"}, constants={"table": table})
        pos = np.arange(65536) / step
        for target, expected in (("p4", np.rint(pos)), ("s3", np.floor(pos + 0.5))):
            (actual,) = wide.evaluate(g, node, [x], target, {})
            np.testing.assert_array_equal(actual, expected.astype(np.int16), strict=True)
        node.attrs["int16_lut_step"] = step * 2
        with np.testing.assert_raises(ValueError):
            wide.evaluate(g, node, [x], "p4", {})


def _matmul():
    rng = np.random.default_rng(83)
    x = rng.integers(-32768, 32768, (2, 3, 21), dtype=np.int16)
    rhs = rng.integers(-32768, 32768, (2, 21, 11), dtype=np.int16)
    packed = np.concatenate(
        [rhs[..., :8].reshape(2, -1), rhs[..., 8:].swapaxes(1, 2).reshape(2, -1)], axis=1
    ).reshape(rhs.shape)
    acc = x.astype(np.int64) @ rhs
    if np.abs(acc).max() <= (1 << 31):
        raise AssertionError("Expected wide products")
    for layout, w in (("packed", packed), ("native_kn", rhs)):
        node = Node("MatMul", "s16", ["x", "w"], ["y"], {"input1_layout": layout, "quant_type": "S16"})
        g = Graph(
            shapes={"y": acc.shape},
            dtypes={"y": "int16"},
            exponents={"x": (-10,), "w": (-8,), "y": (0,)},
        )
        (actual,) = wide.evaluate(g, node, [x, w], "p4", {})
        expected = np.sign(acc) * ((np.abs(acc) + (1 << 17)) >> 18)
        np.testing.assert_array_equal(actual, expected.clip(-32768, 32767).astype(np.int16), strict=True)


def _conv():
    # Two tail channels in OHWI order, W8A16 accumulation and unequal shifts.
    x = np.array([[[32767, -32768], [1, -2], [-5, 6]]], np.int16)
    w = np.array([[-1, 2], [3, -4]], np.int8)
    b = np.array([3, -7], np.int64)
    node = Node("Conv", "w8a16", ["x", "w", "b"], ["y"], {"quant_type": "W8A16"})
    g = Graph(
        shapes={"x": x.shape, "y": x.shape},
        dtypes={"x": "int16", "y": "int16"},
        exponents={"x": (-2,), "w": (-1, -2), "b": (-3, -4), "y": (0,)},
        constants={"w": w.reshape(1, 2, 2), "b": b},
    )
    (actual,) = wide.evaluate(g, node, [x, g.constants["w"], b], "p4", {})
    acc = x.astype(np.int64) @ w.T + b
    expected = np.sign(acc) * ((np.abs(acc) + [4, 8]) // [8, 16])
    np.testing.assert_array_equal(actual, expected.astype(np.int16), strict=True)


def _pose_quant():
    # The two ESP-DL COCO pose-v2 exports contain an unused zero scale.
    x = np.array([0, 0.5, 1.5, 2.5, 2048], np.float32) / 2048
    node = Node("QuantizeLinear", "quant", ["x", "s", "z"], ["y"], {})
    g = Graph(shapes={"y": x.shape}, dtypes={"y": "int8"}, exponents={"y": (-11,)})
    args = [x, np.float32(0), np.int8(0)]
    (actual,) = wide.evaluate(g, node, args, "p4", {})
    np.testing.assert_array_equal(actual, [0, 0, 2, 2, 127])
    args[2] = np.int8(1)
    with np.testing.assert_raises(ValueError):
        wide.evaluate(g, node, args, "p4", {})


def _components(mask):
    # Eight-connected foreground, as in pp_ocr_v6_det_postprocessor.cpp.
    remaining = set(map(tuple, np.argwhere(mask)))
    while remaining:
        points = [remaining.pop()]
        for y, x in points:
            for ny in range(y - 1, y + 2):
                for nx in range(x - 1, x + 2):
                    if (ny, nx) in remaining:
                        remaining.remove((ny, nx))
                        points.append((ny, nx))
        yield np.asarray(points)


def _ocr_detector(upstream):
    path = upstream / "models/pp_ocr_v6/models/p4/pp_ocr_v6_det_s8.espdl"
    g = load(path)
    values = {**g.constants, **samples.example(path, g, upstream)}
    for node in g.nodes:
        args = [values[k] if k else None for k in node.inputs]
        out = wide.evaluate(g, node, args, "p4", {})
        values.update(zip(node.outputs, out, strict=True))
    (dst,) = g.outputs
    (exp,) = g.exponents[dst]
    mask = values[dst][0, :, :, 0] > np.rint(0.2 * 2.0**-exp)

    # The example log gives expanded text quadrilaterals in the original
    # 750x1170 image. Check the foreground map before polygon expansion.
    text = (upstream / "examples/pp_ocr_v6/README.md").read_text(encoding="utf-8")
    regions = np.zeros(mask.shape, np.int32)
    boxes = re.findall(r"box=\[([^\]]+)\]", text)
    for i, box in enumerate(boxes, 1):
        corners = np.asarray(re.findall(r"\d+", box), dtype=int).reshape(4, 2)
        grid = np.rint(corners * (736 / 1170)).astype(int)
        x, y = grid.min(axis=0)
        right, bottom = grid.max(axis=0)
        regions[y : bottom + 1, x : right + 1] = i
    matches = []
    for points in _components(mask):
        if len(points) == 1:
            continue
        labels = regions[tuple(points.T)]
        if not np.all(labels == labels[0]):
            raise AssertionError("A PP-OCR component spans multiple example boxes")
        matches.append(labels[0])
    if len(boxes) != 27 or sorted(matches) != list(range(1, 28)) or np.any(mask & (regions == 0)):
        raise AssertionError("PP-OCR foreground disagrees with the published example regions")
    print(f"PASS PP-OCR detector, {mask.sum()} foreground pixels, {len(matches)} matched regions")


def test(upstream):
    _rounding()
    _lut()
    _matmul()
    _conv()
    _pose_quant()
    _ocr_detector(upstream)
    with (ROOT / "evaluation/npu/v2/reports/v2_opt_results.csv").open(encoding="utf-8") as f:
        baseline = [r for r in csv.DictReader(f) if r["status"] == "PASS"]
    if len(baseline) != 33:
        raise AssertionError("Expected 33 original pure v2 graphs")
    count = 0
    for row in baseline:
        path = upstream / row["path"]
        target = row["target"]
        g = load(path)
        data, _ = inputs.example(path, g, upstream)
        feed = {g.inputs[0]: data}
        if row["family"] in ("coco_detect", "pp_ocr_v6"):
            np.testing.assert_array_equal(samples.example(path, g, upstream)[g.inputs[0]], data, strict=True)
        expected = reference.run(g, feed, "tiny_" + target)
        for node in g.nodes:
            args = [expected[k] if k else None for k in node.inputs]
            out = wide.evaluate(g, node, args, target, {})
            for k, value in zip(node.outputs, out, strict=True):
                np.testing.assert_array_equal(value, expected[k], strict=True, err_msg=f"{path.name}: {k}")
            count += 1
    print(f"PASS INT16 rounding, LUT, MatMul, W8A16, pose quantization, 33 INT8 graphs and {count} nodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    test(parser.parse_args().upstream)
