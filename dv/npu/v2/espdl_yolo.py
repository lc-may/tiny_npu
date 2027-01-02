"""Check ESP-DL YOLO11/26 boxes, keypoints and masks on bus.jpg.

    OPENBLAS_NUM_THREADS=1 python -B -m dv.npu.v2.espdl_yolo

The default runs NumPy. Pass --check-c to run compute regions on the v2 C
model with NumPy verification. The host decodes output heads using the
pinned ESP-DL example thresholds and coordinate conventions.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.tinynpu.v2.espdl import load, samples, segments, wide
from tools.tinynpu.v2.espdl.inventory import UPSTREAM


def _iou(a, b):
    def area(box):
        return (box[2] - box[0] + 1) * (box[3] - box[1] + 1)

    span = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]) + 1
    inter = np.maximum(span, 0).prod()
    return float(inter / (area(a) + area(b) - inter))


def _mask(proto, coeff, box, scale, border, size):
    # Match dl_seg_yolo11_postprocessor.cpp. Reproject the clipped box
    # into prototype space and sample its binary crop with floor indices.
    model = (np.asarray(box) * scale + border).astype(int)
    span = np.tile(proto.shape[1::-1], 2)
    x1, y1, x2, y2 = (model * span // size).clip(0, span - 1)
    if x1 >= x2 or y1 >= y2:
        return 0
    mask = (proto[y1:y2, x1:x2] @ coeff) > 0
    h, w = box[3] - box[1], box[2] - box[0]
    ys = np.arange(h) * mask.shape[0] // h
    xs = np.arange(w) * mask.shape[1] // w
    return int(mask[ys[:, None], xs].sum())


def decode(g, values, target):
    # The three official bus JPEGs all have 405x540 source pixels.
    size = g.shapes[g.inputs[0]][1]
    scale = size / 540
    border = np.array([size // 8, 0] * 2)
    limits = [404, 539] * 2
    direct = "one2one_p3_cls" in values
    heads = {k: v[0].astype(np.float32) * 2.0 ** g.exponents[k][0] for k, v in values.items()}
    candidates = []
    for i, stride in enumerate((8, 16, 32)):
        score_name = f"one2one_p{i + 3}_cls" if direct else f"score{i}"
        scores = heads[score_name]
        boxes = heads[f"one2one_p{i + 3}_box" if direct else f"box{i}"]
        # 0.25 score cutoff. YOLO11 rounds the raw threshold to a code
        # before comparing. YOLO26 uses floor and one class per location.
        cutoff = -np.log(3.0) / 2.0 ** g.exponents[score_name][0]
        threshold = np.floor(cutoff + 0.5) if target == "s3" else np.rint(cutoff)
        if direct:
            threshold = np.floor(cutoff)
        for y, x, c in np.argwhere(values[score_name][0] > threshold):
            if direct and c != np.argmax(scores[y, x]):
                continue
            distance = boxes[y, x]
            if not direct:
                logits = distance.reshape(4, 16)
                weights = np.exp(logits - logits.max(axis=1, keepdims=True))
                distance = (weights @ np.arange(16, dtype=np.float32)) / weights.sum(axis=1)
            center = np.array([x, y] * 2) + 0.5
            model = (center + distance * [-1, -1, 1, 1]) * stride
            if direct:
                model = model.astype(int)
            box = ((model - border) / scale).astype(int)
            score = float(1 / (1 + np.exp(-scores[y, x, c])))
            candidates.append((score, int(c), box, model, i, y, x))
    detections = []
    kept = []
    for score, c, raw, model, i, y, x in sorted(candidates, key=lambda row: -row[0]):
        if not direct and any(_iou(raw, box) > 0.7 for box in kept):
            continue
        kept.append(raw)
        box = raw.clip(0, limits)
        det = {"category": c, "score": round(score, 6), "box": box.tolist()}
        if direct:
            det["model_box"] = model.tolist()
        if "kpt0" in heads:
            kpt = heads[f"kpt{i}"][y, x].reshape(17, 3)
            xy = ((kpt[:, :2] * 2 + [x, y]) * (8 << i) - border[:2]) / scale
            xy[kpt[:, 2] < 0.5] = 0
            det["keypoints"] = xy.astype(int).clip(0, limits[:2]).tolist()
        if "p" in heads:
            det["mask_pixels"] = _mask(heads["p"], heads[f"mc{i}"][y, x], box, scale, border, size)
        detections.append(det)
        if len(detections) == (32 if direct else 10):
            break
    return detections


def check(family, detections):
    # Smoke test against the three main people and bus in the official
    # examples/yolo11_detect README. The fourth, occluded person is optional.
    refs = [(0, [25, 200, 119, 451]), (0, [110, 202, 173, 430]), (0, [334, 198, 404, 439])]
    if family != "coco_pose":
        refs.append((5, [2, 115, 399, 366]))
    matched = []
    for category, box in refs:
        candidates = [d for d in detections if d["category"] == category and d["score"] >= 0.5]
        best = max(candidates, key=lambda d: _iou(box, d["box"]), default=None)
        if best is None or _iou(box, best["box"]) < 0.75:
            raise AssertionError(f"Missing example object {category} at {box}")
        matched.append(best)
    if family == "coco_pose":
        for det, nose in zip(matched[:2], ([67, 222], [145, 222]), strict=True):
            xy = np.asarray(det["keypoints"])
            if np.linalg.norm(xy[0] - nose) > 15 or np.count_nonzero(xy.any(axis=1)) < 12:
                raise AssertionError(f"Unexpected pose on bus.jpg: {det}")
    if family == "coco_seg":
        # Example foreground counts for people left to right and the bus.
        # This is an area regression, not a pixel-IoU measurement.
        counts = [11771, 8545, 4578, 67546]
        np.testing.assert_allclose([d["mask_pixels"] for d in matched], counts, rtol=0.15)


def _reference(g, feed, target):
    values = {**g.constants, **feed}
    for node in g.nodes:
        args = [values[k] if k else None for k in node.inputs]
        out = wide.evaluate(g, node, args, target, {})
        values.update(zip(node.outputs, out, strict=True))
    return {k: values[k] for k in g.outputs}


def test(upstream, output, check_c=False):
    results = {}
    for family in ("coco_detect", "coco_pose", "coco_seg", "yolo26"):
        for path in sorted((upstream / "models" / family / "models").glob("*/*.espdl")):
            g = load(path)
            if g.shapes[g.inputs[0]][1] not in (512, 640):
                continue
            target = path.parent.name
            feed = samples.example(path, g, upstream)
            if check_c:
                values, _ = segments.execute(g, feed, target, check=True)
            else:
                values = _reference(g, feed, target)
            boxes = decode(g, values, target)
            name = f"{target}_{path.stem}"
            check(family, boxes)
            print(name, [(v["category"], v["score"], v["box"]) for v in boxes], flush=True)
            results[name] = boxes
    if len(results) != 12:
        raise AssertionError("Expected all twelve YOLO11/26 models")
    if output:
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("PASS 12 models, boxes for 36 people and 8 buses, 4 pose and 2 instance mask checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-c", action="store_true")
    args = parser.parse_args()
    test(args.upstream, args.output, args.check_c)
