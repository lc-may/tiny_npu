"""Exercise LT-DETRv2 kernels and both original ESP-DL bus.jpg graphs.

OPENBLAS_NUM_THREADS=1 python -B -m dv.npu.v2.ltdetr [--policy compute]
"""

import argparse
from pathlib import Path

import numpy as np

from tools.tinynpu.v2.espdl import Graph, Node, load, ltdetr, segments
from tools.tinynpu.v2.espdl.inventory import UPSTREAM


def _selection():
    values = np.array([[-32768, 7, 1, 7]], np.int16)
    count = np.array([3], np.int64)
    g = Graph(
        shapes={"x": values.shape, "k": count.shape, "y": (1, 3), "ix": (1, 3)},
        dtypes={"x": "int16", "k": "int64", "y": "int16", "ix": "int64"},
        exponents={"x": (-4,), "y": (-4,)},
    )
    attrs = {"axis": -1, "largest": 1, "sorted": 1, "quant_type": "S16"}
    node = Node("TopK", "rank", ["x", "k"], ["y", "ix"], attrs)
    y, ix = ltdetr.evaluate(g, node, [values, count], "p4", {})
    np.testing.assert_array_equal(ix, [[1, 3, 2]])
    np.testing.assert_array_equal(y, [[7, 7, 1]])

    logits = np.array([[[1, 3], [2, 1], [0, 7]], [[4, 1], [8, 0], [2, 1]]], np.int8)
    memory = np.arange(6).reshape(2, 3, 1)
    anchors = np.arange(12).reshape(1, 3, 4)
    selected, scores, boxes = ltdetr._select(logits, memory, anchors, 2)
    np.testing.assert_array_equal(selected[..., 0], [[2, 0], [4, 3]])
    np.testing.assert_array_equal(scores.max(-1), [[7, 3], [8, 4]])
    np.testing.assert_array_equal(boxes[..., 0], [[8, 0], [4, 0]])


def _attention():
    # The last key lies beyond the 128-query boundary and contributes
    # to every output. Normalizing keys separately would lose this term.
    q = np.zeros((1, 2, 129, 4), np.float32)
    v = np.zeros_like(q)
    v[..., -1, :] = 129
    np.testing.assert_allclose(ltdetr._attention(q, q, v), 1, atol=1e-6)
    # A two-key case distinguishes explicit scale from 1/sqrt(d).
    q = np.ones((1, 1, 2, 4), np.float32)
    k = np.zeros_like(q)
    k[..., 1, 0] = 1
    v = np.zeros_like(q)
    v[..., 1, :] = 1
    for scale, expected in [(None, 0.5), (2.0, 2.0)]:
        np.testing.assert_allclose(ltdetr._attention(q, k, v, scale), 1 / (1 + np.exp(-expected)), atol=1e-6)
    cache = np.zeros((1, 1, 2), np.float32)
    x = np.array([[[[1, 2, 3, 4]]]], np.float32)
    np.testing.assert_array_equal(ltdetr._rotary(x, cache, cache + 1), [[[[-3, -4, 1, 2]]]])


def _decode():
    values = np.array([-1, 0, 1, 2, 3, 4, 5], np.int16)
    g = Graph(
        shapes={"x": values.shape, "y": values.shape},
        dtypes={"x": "int16", "y": "int16"},
        exponents={"x": (-2,), "y": (-10,)},
    )
    node = Node("InverseSigmoid", "inv", ["x"], ["y"], {"quant_type": "S16", "eps": 0.25})
    (y,) = ltdetr.evaluate(g, node, [values], "p4", {})
    np.testing.assert_array_equal(y, np.rint(np.log([0.25, 0.25, 1 / 3, 1, 3, 4, 4]) * 1024))
    box = np.array([0.5, 0.5, 0.25, 0.5], np.float32)
    scale = np.array([-4], np.float32)
    np.testing.assert_array_equal(ltdetr._dfine(box, box * 0, scale), box)
    np.testing.assert_array_equal(
        ltdetr._dfine(box, np.array([1, 0, 0, 1]), scale), [0.46875, 0.5625, 0.3125, 0.625]
    )

    # A 2x2 level and a 1x1 level. Check a center sample, a corner with
    # three invalid taps, and an entirely out-of-bounds coordinate.
    value = np.array([4, 8, 12, 16, 20], np.float32).reshape(1, 5, 1, 1)
    loc = np.array([[[0.5, 0.5], [0.5, 0.5]], [[0, 0], [0.5, 0.5]], [[-3, -3], [0.5, 0.5]]], np.float32)
    loc = loc.reshape(1, 3, 1, 2, 2)
    weights = np.full(loc.shape[:-1], 0.5, np.float32)
    y = ltdetr._msda(value, loc, weights, [2, 2, 1, 1], [1, 1])
    np.testing.assert_allclose(y.ravel(), [15, 10.5, 10])

    gates = np.zeros((1, 4), np.float32)
    a = np.array([[0, 2]], np.float32)
    y = ltdetr._gated(gates, a, a * 0, np.array([2, 3]), np.array([4, 5]), 0.75, 2**-11)
    np.testing.assert_allclose(y, [[3, 6.5]])


# ESP-DL examples/ltdetrv2/README.md at 11edaa0, 640-pixel export.
_BOXES = np.array(
    [
        [80, 134, 558, 430],
        [108, 234, 225, 536],
        [476, 234, 560, 520],
        [212, 239, 285, 510],
        [80, 328, 125, 519],
    ]
)
_SCORES = np.array([0.945071, 0.941088, 0.935494, 0.934335, 0.854460])


def _example(upstream, side, policy):
    path = upstream / f"models/ltdetrv2/models/p4/ltdetrv2_s_{side}.espdl"
    g = load(path)
    if not ltdetr.OPS <= {n.op for n in g.nodes}:
        raise AssertionError(f"Missing operators in {path}")
    outputs, schedule = segments.execute(g, ltdetr.example(g, upstream), "p4", policy=policy, check=True)

    def decoded(key):
        codes = outputs[key]
        if codes.dtype != np.int16 or codes.shape != g.shapes[key]:
            raise AssertionError(f"Invalid {key}")
        return codes[0].astype(np.float32) * (2.0 ** g.exponents[key][0])

    probs = 1 / (1 + np.exp(-decoded("logits")))
    indices = np.argsort(-probs.ravel(), kind="stable")[:5]
    rows, classes = np.unravel_index(indices, probs.shape)
    coords = decoded("boxes")[rows]
    center, half = coords[:, :2], coords[:, 2:] * 0.5
    boxes = np.column_stack((center - half, center + half)) * 640
    scores = probs[rows, classes]

    # Compare by object, independent of score ordering. A unique match to
    # every public box is required. ESP only publishes scores at 640.
    def area(lo, hi):
        return np.maximum(hi - lo, 0).prod(axis=-1)

    a, b = np.split(boxes[:, None, :], 2, axis=-1)
    c, d = np.split(_BOXES[None, :, :], 2, axis=-1)
    shared = area(np.maximum(a, c), np.minimum(b, d))
    iou = shared / (area(a, b) + area(c, d) - shared)
    match = iou.argmax(axis=0)
    if len(set(match)) != 5:
        raise AssertionError("Duplicate matches for the bus image")
    np.testing.assert_array_equal(classes[match], [5, 0, 0, 0, 0])
    best = iou.max(axis=0)
    if best.min() < (0.90 if side == 640 else 0.70):
        raise AssertionError(f"Unexpected boxes for {side}: {boxes}")
    if side == 640:
        np.testing.assert_allclose(scores[match], _SCORES, atol=0.06, rtol=0)
        if np.count_nonzero(probs >= 0.4) != 5:
            raise AssertionError("Expected five detections at confidence 0.4")
    offloaded = sum(r["kind"] != "host" for r in schedule)
    print(f"PASS {side} {policy}, {offloaded}/{len(schedule)} NPU nodes, 5 matches")
    for i, j in enumerate(match):
        print(f"  cls {classes[j]} score {scores[j]:.6f} box {boxes[j].round(1)} IoU {best[i]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--policy", choices=["uart", "compute"], default="uart")
    parser.add_argument("--unit-only", action="store_true")
    args = parser.parse_args()
    _attention()
    _selection()
    _decode()
    print("PASS all eight LT-DETRv2 operators")
    if not args.unit_only:
        for side in (512, 640):
            _example(args.upstream, side, args.policy)
