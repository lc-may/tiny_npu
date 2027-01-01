"""Compare native P4/S3 NumPy graph outputs with TinyNPU C or board outputs.

One upstream example per package. This measures agreement on those inputs
without ESP hardware, dataset labels or post-NMS detection matching.
"""

import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re

import numpy as np

from tools.tinynpu.v2.codegen import inspect_package
from tools.tinynpu.v2.espdl import load, reference
from tools.tinynpu.v2.espdl.inputs import example
from tools.tinynpu.v2.espdl.package import unpack_outputs
from . import compare
from .public import COMMIT, ROOT, require

REPORTS = ROOT / "evaluation/npu/v2/reports"
FIELDS = (
    "package task target elements different max_abs mae "
    "esp_top1 tiny_top1 esp_top5 tiny_top5 top5_common cosine "
    "esp_text tiny_text ctc_equal_steps ctc_steps "
    "esp_peak tiny_peak esp_score tiny_score box_iou matching_heads score_heads peaks "
    "source_sha256 input_sha256 gold_sha256"
).split()


def _softmax(values):
    weights = np.exp(values - values.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def _classification(upstream, family, a, b):
    stem = "imagenet" if family == "imagenet_cls" else "hand_gesture"
    header = upstream / "esp-dl/vision/classification" / f"{stem}_category_name.hpp"
    labels = re.findall(r'"([^"]*)"', header.read_text(encoding="utf-8"))
    require(len(labels) == a.size == b.size, f"Invalid label count in {header}")

    def rank(values):
        # Sort wider signed codes so negating -128 is well defined.
        order = np.argsort(-values.ravel().astype(np.int16), kind="stable")[:5]
        return [f"{i} {labels[i]}" for i in order]

    esp, tiny = rank(a), rank(b)
    return dict(
        task=stem,
        esp_top1=esp[0],
        tiny_top1=tiny[0],
        esp_top5="|".join(esp),
        tiny_top5="|".join(tiny),
        top5_common=len(set(esp) & set(tiny)),
    )


def _features(a, b):
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    require(denominator > 0, "Zero feature vector")
    return dict(task="embedding", cosine=round(float(np.dot(x, y) / denominator), 8))


def _ocr(upstream, a, b, metadata):
    # This one public crop contains a demonstration label. Do not export
    # decoded strings from unreviewed portions of the shipping-label image.
    require(metadata["crop_xyxy"] == [456, 418, 600, 456], "Expected the reviewed single-line OCR crop")
    header = upstream / "models/pp_ocr_v6/pp_ocr_v6_dict.hpp"
    charset = [
        bytes.fromhex(escaped.replace("\\x", "")).decode("utf-8")
        for escaped in re.findall(r'"([^"]*)"', header.read_text(encoding="utf-8"))
    ]
    require(len(charset) == a.shape[-1] and charset[0] == "", "OCR class table mismatch")
    x, y = a[0].argmax(axis=-1), b[0].argmax(axis=-1)

    def decode(ids):
        emit = (ids != 0) & (ids != np.r_[0, ids[:-1]])
        return "".join(charset[i] for i in ids[emit])

    return dict(
        task="ctc",
        esp_text=decode(x),
        tiny_text=decode(y),
        ctc_equal_steps=int(np.count_nonzero(x == y)),
        ctc_steps=len(x),
    )


def _iou(a, b):
    """Continuous xyxy boxes in network input coordinates, before NMS."""

    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    common = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = area(a) + area(b) - common
    return round(common / union, 6) if union else None


def _peak(g, values, key, kind):
    """Decode the first highest-scoring cell in a stage using its ESP-DL box convention."""

    def scaled(name):
        (exp,) = g.exponents[name]
        return values[name][0].astype(np.float64) * (2.0**exp)

    score = scaled(key)
    y, x, ch = map(int, np.unravel_index(score.argmax(), score.shape))
    peak = float(score[y, x, ch])
    level = key.removeprefix("score")
    stride = 8 << int(level or 0)
    raw = scaled(("bbox" if kind == "pico" else "box") + level)[y, x]
    # The MSR output channels select anchors. MNP has two class logits.
    if kind == "mnp":
        probability = float(_softmax(score[y, x])[ch])
        box = 48 * (raw + [0, 0, 1, 1])
    elif kind == "msr":
        probability = 1 / (1 + math.exp(-peak))
        side = (16, 32, 64, 128)[2 * int(level) + ch]
        center = np.array([x, y, x, y]) * stride + 9
        box = center + side * (raw.reshape(2, 4)[ch] + [-0.5, -0.5, 0.5, 0.5])
    else:
        if kind == "pico":
            probability = math.sqrt(max(0, peak))
            distances = _softmax(raw.reshape(4, 8)) @ np.arange(8)
        else:
            probability = 1 / (1 + math.exp(-peak))
            if kind == "yolo11":
                # dl_detect_yolo11_postprocessor.cpp uses 16 DFL bins per side.
                # Keep the continuous input-pixel convention used by the other peak reports.
                require(raw.size == 64 and score.shape[-1] == 80, "Expected COCO YOLO11 heads")
                distances = _softmax(raw.reshape(4, 16)) @ np.arange(16)
            else:
                distances = raw
        center = np.array([x, y, x, y]) + 0.5
        box = stride * (center + distances * [-1, -1, 1, 1])
    _, height, width, _ = g.shapes[g.inputs[0]]
    box = np.clip(box, 0, [width, height, width, height])
    return dict(
        cell=[y, x, ch],
        ties=int(np.count_nonzero(score == peak)),
        code=int(values[key][0, y, x, ch]),
        score=probability,
        box=box.round(6).tolist(),
    )


def _detection(g, esp, tiny, model):
    kind = next((k for k in ("msr", "mnp") if f"_{k}_" in model), None)
    if model == "coco_detect_yolo11n_320_s8_v1":
        kind = "yolo11"
        expected = {prefix + str(i) for i in range(3) for prefix in ("score", "box")}
        require(set(g.outputs) == expected, "Expected 3 score and 3 DFL heads")
    kind = kind or ("pico" if model.startswith("pedestrian_") else "espdet")
    names = sorted(k for k in g.outputs if k.startswith("score"))
    require(names, f"{model} has no score heads")
    a = {name: _peak(g, esp, name, kind) for name in names}
    b = {name: _peak(g, tiny, name, kind) for name in names}
    ka = max(names, key=lambda k: a[k]["score"])
    kb = max(names, key=lambda k: b[k]["score"])

    def location(key, value):
        return key + "/" + "/".join(map(str, value["cell"]))

    details = {}
    for name in names:
        left, right = a[name], b[name]
        left["score"] = round(left["score"], 8)
        right["score"] = round(right["score"], 8)
        details[name] = dict(esp=left, tiny=right, iou=_iou(left["box"], right["box"]))
    return dict(
        task=kind,
        esp_peak=location(ka, a[ka]),
        tiny_peak=location(kb, b[kb]),
        esp_score=a[ka]["score"],
        tiny_score=b[kb]["score"],
        box_iou=_iou(a[ka]["box"], b[kb]["box"]),
        matching_heads=sum(a[k]["cell"] == b[k]["cell"] for k in names),
        score_heads=len(names),
        peaks=json.dumps(details, separators=(",", ":"), allow_nan=False),
    )


def _sample(folder, upstream, row, capture=None):
    graph_path = upstream / row["path"]
    m = inspect_package(folder)
    details = m["espdl"]
    require(
        row["revision"] == COMMIT
        and sha256(graph_path.read_bytes()).hexdigest() == row["sha256"] == details["source_sha256"]
        and row["target"] == details["target"]
        and graph_path.name == details["source"],
        f"{folder.name}: source model mismatch",
    )
    g = load(graph_path)
    feed, meta = example(graph_path, g, upstream)
    require(
        meta["sha256"] == details["metadata"]["sha256"] and meta["input_sha256"] == details["input_sha256"],
        f"{folder.name}: input differs from the upstream example",
    )
    # Regenerate physical bytes independently from the upstream sample.
    if m["input"]["folded"]:
        physical = np.concatenate([feed[:, j::2, i::2] for j in range(2) for i in range(2)], axis=-1)
    else:
        physical = np.pad(feed, ((0, 0), (0, 0), (0, 0), (0, -feed.shape[-1] % 4)))
    require(physical.tobytes() == (folder / "sample_0.cmd.rgbx").read_bytes(), f"{folder.name}: packed image")
    golden = (folder / "sample_0.gold").read_bytes()
    raw = capture.read_bytes() if capture else golden
    require(raw == golden, f"{folder.name}: board readback differs from C")
    tiny = unpack_outputs(m, raw)
    values = reference.run(g, {g.inputs[0]: feed}, row["target"])
    esp = {name: values[name] for name in g.outputs}
    require(esp.keys() == tiny.keys() == details["outputs"].keys(), f"{folder.name}: output names")
    errors = []
    for name in g.outputs:
        a, b = esp[name], tiny[name]
        summary = details["outputs"][name]
        require(
            a.shape == b.shape
            and sha256(a.tobytes()).hexdigest() == summary["esp_sha256"]
            and sha256(b.tobytes()).hexdigest() == summary["tiny_sha256"],
            f"{folder.name}: changed output {name}",
        )
        errors.append(np.abs(a.astype(np.int16) - b).ravel())
    diff = np.concatenate(errors)
    family = row["family"]
    if len(g.outputs) > 1:
        semantic = _detection(g, esp, tiny, row["model"])
    else:
        (name,) = g.outputs
        a, b = esp[name], tiny[name]
        if family in ("imagenet_cls", "hand_gesture_recognition"):
            semantic = _classification(upstream, family, a, b)
        elif family in ("human_face_recognition", "person_reid"):
            semantic = _features(a, b)
        elif family == "pp_ocr_v6":
            semantic = _ocr(upstream, a, b, meta)
        else:
            raise ValueError(f"No semantic comparison for {folder.name}")
    return dict(
        package=folder.name,
        target=row["target"],
        elements=diff.size,
        different=int(np.count_nonzero(diff)),
        max_abs=int(diff.max()),
        mae=round(float(diff.mean()), 9),
        source_sha256=row["sha256"],
        input_sha256=details["input_sha256"],
        gold_sha256=sha256(raw).hexdigest(),
        **semantic,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, help="override model directories with one package root")
    parser.add_argument("--upstream", type=Path, default=ROOT / "work/espdl/upstream")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--p2", action="store_true", help="use all 33 P2 packages and v2_opt_semantics.csv")
    parser.add_argument(
        "--archived",
        action="store_true",
        help="check sample outputs against the recorded DV revision, without writing",
    )
    board = parser.add_mutually_exclusive_group()
    board.add_argument("--board-tag", help="decode the audited board readbacks for this run tag")
    board.add_argument("--board", action="store_true", help="match each group to its own archived UART log")
    parser.add_argument("--check", action="store_true", help="verify an existing CSV without writing")
    args = parser.parse_args()
    if args.archived:
        args.check = True
        args.board = True
        print("Checking recorded board readbacks. Current RTL and C sources are not revalidated.")
        compare.results(complete=True, p2=args.p2, archived=True)
    args.output = args.output or compare.report("semantics", args.p2)
    if args.p2 and args.output.resolve() == compare.report("semantics", False).resolve():
        parser.error("P2 cannot overwrite the original semantics report")
    with (REPORTS / "espdl_inventory.csv").open(encoding="utf-8", newline="") as file:
        inventory = {row["target"] + "_" + row["model"]: row for row in csv.DictReader(file)}
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    if args.packages and not args.p2:
        folders = sorted(p.parent for p in args.packages.glob("*/manifest.json"))
    else:
        folders = compare.folders(args.p2, args.packages)
    require(folders, f"No packages in {args.packages}")
    captures = {}
    if args.board_tag or args.board:
        from dv.npu.v2 import suite

        with compare.report("results", args.p2).open(encoding="utf-8", newline="") as file:
            results = [r for r in csv.DictReader(file) if r["status"] == "PASS"]
        require({r["name"] for r in results} == {f.name for f in folders}, "incomplete board run")
        dirs = {}
        for group in sorted({r["suite"] for r in results}):
            if args.board_tag:
                tag = suite.checked_name(args.board_tag)
                dirs[group] = suite.P1 / suite.checked_name(group) / ("board-npu_v2-" + tag)
            else:
                dirs[group] = compare.capture_folder(group)
                tag = dirs[group].name.removeprefix("board-npu_v2-")
            if args.archived:
                require(dirs[group] == compare.capture_folder(group), group + " archived capture mismatch")
            else:
                suite.audit(suite.checked_name(group), tag=tag, verify_only=True)
        for item in results:
            name = suite.checked_name(item["name"])
            p = dirs[item["suite"]] / (name + "-npu.raw")
            require(sha256(p.read_bytes()).hexdigest() == item["gold_sha256"], name + " board digest")
            captures[name] = p
    for folder in folders:
        row = _sample(folder, args.upstream, inventory[folder.name], captures.get(folder.name))
        writer.writerow(row)
        print(f"{folder.name} {row['task']} {row['different']}/{row['elements']}", flush=True)
    result = stream.getvalue()
    if args.check:
        require(args.output.read_text(encoding="utf-8") == result, f"Stale report {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8", newline="")
    print(f"Verified {len(folders)} {'board' if captures else 'host'} samples")


if __name__ == "__main__":
    main()
