"""Stage the trained MobileNetV2-0.35 + YOLOv5-style PennFudan detector.

Run python -B -m dv.npu.v2.yolo [v2_yolo] after evaluation/npu/yolo/run_ped.sh.
Use --all --check-c to verify all 34 held-out images against the v2 C model
without a board. A C compiler and the TinyNPU Python environment are required.
The original 128-op scalar program supplies all three raw heads.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

from dv.npu.v2.suite import LIST, P1, ROOT, bind, checked_name, contents, packet
from evaluation.npu.yolo.decode import iou, nms, proposals
from tools.tinynpu.v1.abi import A, BASE, DESC, SDRAM_SIZE
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.isa import decode, encode

YOLO = ROOT / "evaluation/npu/yolo"
MODEL = YOLO / "ped035"
INPUTS = ROOT / "work/ped"
PHOTOS = ("FudanPed00001", "FudanPed00006", "PennPed00002")


def inputs(samples, all_images):
    if not all_images:
        for key in PHOTOS:
            yield key, contents(INPUTS, samples[key]["image"])
        return

    import numpy as np
    from PIL import Image

    # Reapply train_ped.letterbox using the recorded validation geometry.
    # Only the three board photos are normally retained as RGBx files.
    with ZipFile(INPUTS / "PennFudanPed.zip") as archive:
        names = sorted(k for k in archive.namelist() if k.endswith(".png") and "/PNGImages/" in k)
        held_out = [checked_name(Path(k).stem) for k in names[::5]]
        if len(names) != 170 or held_out != list(samples):
            raise ValueError("Expected the original PennFudan validation split")
        for key in held_out:
            nw, nh, dx, dy = samples[key]["resize"]
            image = Image.open(io.BytesIO(archive.read(f"PennFudanPed/PNGImages/{key}.png"))).convert("RGB")
            canvas = Image.new("RGB", (224, 224), (114, 114, 114))
            canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (dx, dy))
            rgbx = np.zeros((224, 224, 4), dtype=np.uint8)
            rgbx[:, :, :3] = np.asarray(canvas) ^ 128  # signed RGB minus 128, X remains zero
            data = rgbx.tobytes()
            if key in PHOTOS and data != contents(INPUTS, samples[key]["image"]):
                raise ValueError(f"{key} preprocessing differs from board input")
            yield key, data


def scalar_heads(heads, images):
    """Use the independent, pre-fusion scalar implementation for the gold files."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "ped_ref"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-Wall",
                "-Werror",
                "-iquote",
                ROOT / "sdk/include",
                YOLO / "ped_ref.c",
                "-o",
                exe,
                "-lm",
            ],
            check=True,
        )
        spans = [str(h[k]) for h in heads for k in ("address", "bytes")]
        raw = subprocess.check_output([exe, MODEL / "ped.cmd", MODEL / "ped.cmd.params", *spans, *images])
    size = sum(h["bytes"] for h in heads)
    if len(raw) != size * len(images):
        raise ValueError("Unexpected scalar head length")
    return [raw[i : i + size] for i in range(0, len(raw), size)]


def detect(raw, heads):
    candidates = []
    for h in heads:
        candidates.extend(proposals(5, 1, h, raw[: h["bytes"]], 0.35))
        raw = raw[h["bytes"] :]
    return nms(candidates, 0.45, 100)


def check_detections(sample, boxes):
    expected = sample["detections"]
    if len(boxes) != len(expected):
        raise ValueError(f"{sample['name']} detection count differs from validation")
    available = dict(enumerate(sample["truth"]))
    for box, ref in zip(boxes, expected):
        actual = [box["score"], *box["xyxy"]]
        target = [ref["score"], *ref["xyxy"]]
        if (
            box["cls"] != ref["cls"]
            or box["stride"] != ref["stride"]
            or not all(math.isclose(a, b, abs_tol=1e-10) for a, b in zip(actual, target))
        ):
            raise ValueError(f"{sample['name']} detections differ from validation")
        score, idx = max(((iou(box["xyxy"], gt), i) for i, gt in available.items()), default=(0, -1))
        if score >= 0.5:
            del available[idx]
    matched = len(sample["truth"]) - len(available)
    if matched != sample["tp"]:
        raise ValueError(f"{sample['name']} IoU matches differ from validation")
    return matched


def verify_c(dst, plan):
    """Use the same C build and ABI bindings as the stream regression."""
    import ctypes as ct

    from tools.tinynpu.v2.isa.selftest import Model, Result, StreamTest

    ram = ct.create_string_buffer(SDRAM_SIZE)
    model = Model(ct.addressof(ram), SDRAM_SIZE)
    total = 0
    StreamTest.setUpClass()
    try:
        for case in plan["cases"]:
            ct.memset(ram, 0xA5, SDRAM_SIZE)
            for part in (plan["params"], case["image"], case["cmd"]):
                start = part["offset"]
                ram[start : start + part["length"]] = contents(dst, part)
            result = Result()
            rc = StreamTest.lib.tn2_model_run(
                ct.byref(model), BASE + LIST, case["words"], ct.byref(result), None, None
            )
            if (rc, result.status, result.index) != (0, 2, case["count"] - 1):
                raise ValueError(f"{case['name']} C model error {rc} at launch {result.index}")
            raw = b"".join(ram[h["address"] - BASE : h["address"] - BASE + h["bytes"]] for h in case["heads"])
            if raw != (dst / (case["name"] + ".gold")).read_bytes():
                raise ValueError(f"{case['name']} v2 C model and scalar detection heads differ")
            total += len(raw)
    finally:
        StreamTest.doClassCleanups()
    print(f"PASS v2 C model vs scalar reference: {len(plan['cases'])} images, {total} head bytes")


def prepare(dst, all_images=False, check_c=False):
    from tools.tinynpu.v1.optimizations.tensor_views import optimize_commands

    meta = json.loads((MODEL / "ped.json").read_text())
    heads = [dict(h, bytes=h["h"] ** 2 * h["channels"]) for h in meta["heads"]]
    if [(h["stride"], h["bytes"]) for h in heads] != [(8, 15680), (16, 3920), (32, 980)]:
        raise ValueError("Expected the three 224x224 ped035 detection heads")
    base = (MODEL / "ped.cmd").read_bytes()
    weights = (MODEL / "ped.cmd.params").read_bytes()
    graph, params = optimize_commands(base, weights, [h["address"] for h in heads])
    stream = encode(graph)
    if (
        len(base) != 128 * DESC.size
        or params != weights
        or len(graph) != 95 * DESC.size
        or decode(stream) != graph
    ):
        raise ValueError("Unexpected ped035 graph, weights or v2 stream")

    validation = json.loads((INPUTS / "validation.json").read_text())
    samples = {c["name"]: c for c in validation["cases"]}
    commands = packet(dst, "ped035.cmd", LIST, stream)
    plan = dict(target=TARGET, abi=ABI_ID, params=packet(dst, "ped035.params", 0, params), cases=[])
    images = []
    for key, data in inputs(samples, all_images):
        if len(data) != 224 * 224 * 4:
            raise ValueError(f"Invalid RGBx input {key}")
        image = packet(dst, key + ".rgbx", A - BASE, data)
        images.append(dst / image["file"])
        plan["cases"].append(
            dict(
                name="ped035__" + key,
                count=len(graph) // DESC.size,
                words=len(stream) // 4,
                heads=heads,
                image=image,
                cmd=commands,
            )
        )

    tp = predictions = targets = 0
    for image, case, raw in zip(images, plan["cases"], scalar_heads(heads, images)):
        key = image.stem
        boxes = detect(raw, heads)
        tp += check_detections(samples[key], boxes)
        predictions += len(boxes)
        targets += len(samples[key]["truth"])
        (dst / (case["name"] + ".gold")).write_bytes(raw)
        bind(dst, plan, case)
        print(
            f"{key}: {case['count']} launches, {case['words']} words, {len(raw)} head bytes, {len(boxes)} detections"
        )
    print(f"Scalar reference: {len(images)} images, {tp} TP, {predictions} predictions, {targets} targets")
    if check_c:
        verify_c(dst, plan)
    (dst / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


def score_board(suite, tag, all_images):
    """Decode each actual three-head board capture against the held-out boxes."""
    folder = P1 / suite
    board = folder / ("board-npu_v2-" + tag)
    reports = ROOT / "evaluation/npu/v2/reports"
    with (reports / (suite + ".csv")).open(newline="") as f:
        runs = list(csv.DictReader(f))
    cases = {c["name"]: c for c in json.loads((folder / "plan.json").read_text())["cases"]}
    validation = json.loads((INPUTS / "validation.json").read_text())
    truth = {c["name"]: c for c in validation["cases"]}
    selection = list(truth) if all_images else list(PHOTOS)
    if (
        len(selection) != (34 if all_images else 3)
        or ["ped035__" + k for k in selection] != list(cases)
        or {r["case"] for r in runs} != cases.keys()
    ):
        raise ValueError("Unexpected validation split or missing cases")
    rows = []
    for run in runs:
        name = run["case"]
        sample = truth[name.removeprefix("ped035__")]
        suffix = "" if run["trial"] == "1" else "-r" + run["trial"]
        raw = (board / (name + "-npu" + suffix + ".raw")).read_bytes()
        if (
            run["result"] != "PASS"
            or run["status"] != "2"
            or len(raw) != 20580
            or hashlib.sha256(raw).hexdigest() != run["board_sha256"]
        ):
            raise ValueError(f"{name}: unverified board output")
        boxes = detect(raw, cases[name]["heads"])
        matches = check_detections(sample, boxes)
        rows.append(
            dict(
                case=name,
                trial=run["trial"],
                board_cycles=run["board_cycles"],
                predictions=len(boxes),
                targets=len(sample["truth"]),
                tp=matches,
                board_sha256=run["board_sha256"],
            )
        )
    with (reports / (suite + "_detections.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tp, pred, targets = (sum(r[key] for r in rows) for key in ("tp", "predictions", "targets"))
    print(
        f"FPGA {len(rows)} runs, {tp} TP, {pred} predictions, {targets} targets, "
        f"precision {tp / pred:.2%}, recall {tp / targets:.2%}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", type=checked_name)
    parser.add_argument("--all", action="store_true", help="use all 34 validation images (requires Pillow)")
    parser.add_argument("--check-c", action="store_true", help="compare all raw heads with the v2 C model")
    parser.add_argument("--audit-tag", type=checked_name, help="score outputs of an audited FPGA run")
    args = parser.parse_args()
    dst = P1 / (args.suite or ("v2_yolo_all" if args.all else "v2_yolo"))
    if args.audit_tag:
        if args.check_c:
            parser.error("--check-c applies to staging only")
        score_board(dst.name, args.audit_tag, args.all)
        return
    if dst.exists() or not dst.name.startswith("v2_"):
        raise ValueError("Use a new v2_* suite directory")
    P1.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=P1) as tmp:
        staged = Path(tmp) / dst.name
        staged.mkdir()
        prepare(staged, args.all, args.check_c)
        staged.rename(dst)


if __name__ == "__main__":
    main()
