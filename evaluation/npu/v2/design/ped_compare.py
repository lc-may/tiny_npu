"""Run the ped035 TFLite reference on the same images and estimate U55 cycles.

Requires the SDK's U55 Python dependencies plus an audited v2_yolo_all suite.
The compiled Arm model is examined for CPU fallback, never treated as a PMU run.
"""

import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from ai_edge_litert.interpreter import Interpreter, OpResolverType
import numpy as np

from dv.npu.v2.before_after import REPORTS, collect, read
from dv.npu.v2.layers import load_profiles
from dv.npu.v2.suite import P1, bind, contents
from dv.npu.v2.yolo import INPUTS, MODEL, check_detections, detect, iou
from evaluation.npu.u55.compare_u55_32 import SYSTEMS, estimate, original_macs, reference_config
from tools.tinynpu.v1.abi import DESC
from tools.tinynpu.v2.isa import decode
from .ped_tflite import build


def write(name, rows):
    with (REPORTS / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def matches(boxes, truth):
    # Match detections in score order using the same IoU rule as the board audit.
    remaining = dict(enumerate(truth))
    for box in boxes:
        score, idx = max(((iou(box["xyxy"], gt), i) for i, gt in remaining.items()), default=(0, -1))
        if score >= 0.5:
            del remaining[idx]
    return len(truth) - len(remaining)


def evaluate(data):
    folder = P1 / "v2_yolo_all"
    plan = json.loads((folder / "plan.json").read_text())
    if contents(folder, plan["params"]) != (MODEL / "ped.cmd.params").read_bytes():
        raise ValueError("FPGA model differs from the exported parameters")
    cases = plan["cases"]
    truth = json.loads((INPUTS / "validation.json").read_text())["cases"]
    runs = read(REPORTS / "v2_yolo_all.csv")
    if len(cases) != 34 or len({c["name"] for c in cases}) != len(cases):
        raise ValueError("Expected the full validation set")
    net = Interpreter(model_content=data, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    net.allocate_tensors()
    (x,) = net.get_input_details()
    outputs = sorted(net.get_output_details(), key=lambda t: -int(t["shape"][1]))
    if (tuple(x["shape"]), x["dtype"], x["quantization"]) != ((1, 224, 224, 3), np.int8, (1 / 128, 0)):
        raise ValueError("Unexpected TFLite input")
    for out, size in zip(outputs, (28, 14, 7), strict=True):
        expected = ((1, size, size, 20), np.int8, (1 / 16, 0))
        if (tuple(out["shape"]), out["dtype"], out["quantization"]) != expected:
            raise ValueError("Unexpected TFLite detection head")
    for case, sample, run in zip(cases, truth, runs, strict=True):
        name = case["name"]
        raw = (folder / (name + ".gold")).read_bytes()
        if not (
            name == run["case"] == "ped035__" + sample["name"]
            and run["result"] == "PASS"
            and run["status"] == "2"
            and bind(folder, plan, case)[1] == run["input_sha256"]
            and len(raw) == 20580
            and sha256(raw).hexdigest() == run["board_sha256"]
        ):
            raise ValueError(f"{name}: incomplete or stale board evidence")
        rgbx = np.frombuffer(contents(folder, case["image"]), np.int8).reshape(1, 224, 224, 4)
        net.set_tensor(x["index"], np.ascontiguousarray(rgbx[..., :3]))
        net.invoke()
        tflite = b"".join(net.get_tensor(out["index"]).tobytes() for out in outputs)
        boxes = detect(tflite, case["heads"])
        board = detect(raw, case["heads"])
        # The detector decodes 3 x 6 logits. The other two computed lanes are unused.
        delta = np.abs(np.frombuffer(raw, np.int8).astype(np.int16) - np.frombuffer(tflite, np.int8))
        delta = delta.reshape(-1, 20)
        delta = delta[:, :18]
        yield dict(
            case=name,
            board_cycles=int(run["board_cycles"]),
            targets=len(sample["truth"]),
            board_predictions=len(board),
            board_tp=check_detections(sample, board),
            litert_predictions=len(boxes),
            litert_tp=matches(boxes, sample["truth"]),
            elements=delta.size,
            unequal=int(np.count_nonzero(delta)),
            abs_sum=int(delta.sum()),
            max_abs=int(delta.max()),
            board_sha256=run["board_sha256"],
            litert_sha256=sha256(tflite).hexdigest(),
        )


def align_deep(per_layer, total):
    """Group the reordered neck as one region, keep the stem and each head distinct."""
    runs = collect(REPORTS / "v2_yolo_all.csv", False, model_repeats=1)
    profiles = load_profiles("v2_yolo_all", runs)
    stream = decode((P1 / "v2_yolo_all/ped035.cmd").read_bytes())
    original = list(DESC.iter_unpack((MODEL / "ped.cmd").read_bytes()))
    actual = list(DESC.iter_unpack(stream))
    if (
        len(actual) != 95
        or original[:51] != actual[:51]
        or any(v[4] != w[4] for v, w in zip(original[-3:], actual[-3:]))
        or any(r[0]["descriptor_sha256"] != sha256(stream).hexdigest() for r in runs.values())
    ):
        raise ValueError("Unexpected detector boundaries")
    nodes = json.loads((MODEL / "ped.json").read_text())["nodes"]
    names = [n["name"] for n in nodes[:51]] + ["neck", "head8", "head16", "head32"]
    groups = [[i] for i in range(51)] + [list(range(51, 92)), [92], [93], [94]]
    estimates = {name: 0 for name in names}
    for r in per_layer:
        key = r["Name"].removesuffix(".conv")
        if not key.startswith(("mb.", "head")):
            key = "neck"
        estimates[key] += int(r["Op Cycles"])
    if min(estimates.values()) <= 0 or sum(estimates.values()) != total:
        raise ValueError("Incomplete Vela layer attribution")
    rows = []
    for name, ids in zip(names, groups, strict=True):
        dv = fmean(sum(profile[i][0] for i in ids) for profile in profiles.values())
        rows.append(
            dict(
                group=name,
                first=ids[0],
                last=ids[-1],
                samples=len(profiles),
                dv_cycles=round(dv, 4),
                deep=estimates[name],
                dv_minus_deep=round(dv - estimates[name], 4),
            )
        )
    return rows


def main():
    config = reference_config()
    data = build()
    macs = original_macs(data)
    if macs != json.loads((MODEL / "ped.json").read_text())["mac"]:
        raise ValueError(f"Unexpected compute workload of {macs} MACs")
    samples = list(evaluate(data))
    totals = {
        k: sum(s[k] for s in samples)
        for k in (
            "targets",
            "board_predictions",
            "board_tp",
            "litert_predictions",
            "litert_tp",
            "elements",
            "unequal",
            "abs_sum",
        )
    }
    print(totals, "max_abs", max(s["max_abs"] for s in samples))
    cycles = [s["board_cycles"] for s in samples]
    rows = []
    for system in SYSTEMS:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ped035.tflite"
            path.write_bytes(data)
            stats, digest = estimate(path, system, config, Path(tmp))
            if system == SYSTEMS[0]:
                groups = align_deep(read(next(Path(tmp).glob("*_per-layer.csv"))), int(stats["cycles_total"]))
        total = int(stats["cycles_total"])
        print(system, total, "FPGA / estimate", fmean(cycles) / total)
        rows.append(
            dict(
                model="ped035",
                macs=macs,
                images=len(cycles),
                board_mean=round(fmean(cycles), 4),
                board_max=max(cycles),
                vela_version=version("ethos-u-vela"),
                system=system,
                accelerator=stats["accelerator_configuration"],
                memory=stats["memory_mode"],
                vela_cycles=total,
                board_ratio=round(fmean(cycles) / total, 6),
                cpu_ops=0,
                npu_subgraphs=1,
                vela_sram_kib=stats["sram_memory_used"],
                vela_nn_macs=stats["nn_macs"],
                litert=version("ai-edge-litert"),
                params_sha256=sha256((MODEL / "ped.cmd.params").read_bytes()).hexdigest(),
                tflite_sha256=sha256(data).hexdigest(),
                compiled_sha256=digest,
            )
        )
    write("v2_yolo_all_litert.csv", samples)
    write("v2_yolo_all_layers.csv", groups)
    write("v2_yolo_all_vela.csv", rows)


if __name__ == "__main__":
    main()
