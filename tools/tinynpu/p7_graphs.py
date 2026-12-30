"""Rebuild the 34 ONNX composition probes and compare P6 and P7 PTQ packages.

Run from the repository root with the ONNX Python:
    python -B -m tools.tinynpu.p7_graphs --out work/p7/ptq
Both samples are used for calibration and replay. The FP32 metrics measure
consistency on these two samples only.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .pipeline import P6_TARGET, P7_TARGET, build_reference, compile_model


CASES = (
    "pw", "pw_relu6", "pw_hs", "pw_logistic_mul", "dw_pw", "dw_relu6_pw_relu6",
    "dw_dw_concat", "pw_slide_dw", "pw16_Add_relu6", "dense_Add_relu6", "dense_relu6_Add",
    "dense7_Add_relu6", "dense7_relu6_Add", "dw7_Add_relu6", "dw7_relu6_Add",
    "dense7_tap_Add_relu6", "dense7_Add_silu", "dense7_Add_hs", "dense7_Add_relu6_silu",
    "dw_Mul_relu6", "dw_pw_branch_add", "dw_dw_concat_split_pw_add", "dw_dw_concat_pw",
    "pw_split_dw_concat", "pool_relu6", "avgpool_relu6", "gate_channel_Mul",
    "gate_channel_Add", "gate_row_Mul", "gate_row_Add", "gate_spatial_Mul",
    "same_Sub", "same_Min", "same_Max",
)
X = (1, 16, 16, 16)
E = (1, 32, 16, 16)


def filters():
    """Recover the exact pw and dw3 filters in evaluation/npu/u55/probes.py."""
    rng = np.random.default_rng(55)
    dimensions = ((8, 3, 3, 3), (32, 1, 1, 16), (32, 1, 1, 16), (1, 3, 3, 16))
    _, pw, _, dw = [rng.integers(-31, 32, shape, dtype=np.int8) for shape in dimensions]
    return {"pw": pw.transpose(0, 3, 1, 2), "dw": dw.transpose(3, 0, 1, 2)}


def fixture(name, path):
    """Emit one static graph in FP32 NCHW, with a single activation input."""
    nodes, constants, outputs = [], [], []
    weights = filters()

    def tensor(label, dims):
        return helper.make_tensor_value_info(label, TensorProto.FLOAT, dims)

    def param(value):
        key = f"w{len(constants)}"
        constants.append(numpy_helper.from_array(np.asarray(value), key))
        return key

    def op(kind, *inputs, **attrs):
        out = f"a{len(nodes)}"
        nodes.append(helper.make_node(kind, inputs, [out], **attrs))
        return out

    def conv(x, kind, negate=False):
        dw = kind.startswith("dw")
        k = {"pw": 1, "pw16": 1, "dw": 3, "dense": 3, "dw7": 7, "dense7": 7}[kind]
        if kind in weights:
            w = weights[kind]
        else:
            size = (16, 1 if dw else 16, k, k)
            w = np.random.default_rng(321).integers(-24, 25, size, dtype=np.int8)
        w = param(w.astype(np.float32) * (-1 if negate else 1) / 128)
        return op("Conv", x, w, group=16 if dw else 1, pads=[k//2]*4)

    def split(x):
        nodes.append(helper.make_node("Split", [x], ["s0", "s1"], axis=1))
        return "s0", "s1"

    def clip(x):
        return op("Clip", x, param(np.float32(0)), param(np.float32(6)))

    shape = X
    if name.startswith("dw_dw_concat"):
        a, b = conv("x", "dw"), conv("x", "dw", True)
        y = op("Concat", a, b, axis=1)
        if name.endswith("_split_pw_add"):
            a, b = split(y)
            y = op("Add", conv(a, "pw16"), conv(b, "pw16", True))
        elif name.endswith("_pw"):
            w = np.random.default_rng(44).normal(0, .1, (16, 32, 1, 1)).astype(np.float32)
            y = op("Conv", y, param(w))
        else:
            shape = E
    elif name == "pw_split_dw_concat":
        a, b = split(conv("x", "pw"))
        y = op("Concat", conv(a, "dw"), conv(b, "dw", True), axis=1)
        shape = E
    elif name == "dw_pw_branch_add":
        y = op("Add", conv("x", "dw"), conv("x", "pw16"))
    elif name in ("pool_relu6", "avgpool_relu6"):
        pool = "MaxPool" if name == "pool_relu6" else "AveragePool"
        y = clip(op(pool, "x", kernel_shape=[2, 2], strides=[2, 2]))
        shape = (1, 16, 8, 8)
    elif name.startswith("gate_"):
        _, branch, binary = name.split("_")
        if branch == "channel":
            a = op("GlobalAveragePool", "x")
        elif branch == "row":
            a = "x"
            for _ in range(5):
                a = op("AveragePool", a, kernel_shape=[1, 4])
        else:
            a = op("Conv", "x", param(np.full((1, 16, 1, 1), 1/16, np.float32)))
        y = op(binary, "x", op("Sigmoid", a))
    elif name.startswith("same_"):
        y = op(name.split("_")[1], "x", conv("x", "dw"))
    else:
        y = "x"
        for token in name.replace("logistic_mul", "silu").split("_"):
            if token == "relu6":
                y = clip(y)
            elif token == "tap":
                outputs.append(tensor(y, shape))
            elif token == "slide":
                y = op("Slice", y, param([4]), param([20]), param([1]))
                shape = X
            elif token == "silu":
                y = op("Mul", y, op("Sigmoid", y))
            elif token == "hs":
                y = op("HardSwish", y)
            elif token in ("Add", "Mul"):
                y = op(token, y, "x")
            else:
                y = conv(y, token)
                if token == "pw":
                    shape = E
    outputs.append(tensor(y, shape))
    graph = helper.make_graph(nodes, name, [tensor("x", X)], outputs, constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)


def replay(folder, runner, manifest):
    """Cross-check packaged heads, layer traces and per-inference DMA totals."""
    assert manifest["parameter2_bytes"] == 0 and len(manifest["samples"]) == 2
    assert json.loads((folder / "plan.json").read_text())["target"] == P6_TARGET
    counts = set()
    for sample in manifest["samples"]:
        result = subprocess.run(
            [runner, "model.cmd", "model.params", "-", sample + ".cmd.rgbx", sample + ".c.trace"],
            cwd=folder, capture_output=True, check=True, env=dict(os.environ, TN_MODEL_STATS="1"))
        status, idx, reads, writes = map(int, result.stderr.split())
        assert status == 2 and idx+1 == manifest["command_count"]
        assert (folder / (sample + ".c.trace")).read_bytes() == (
            folder / (sample + ".reference.tensors")).read_bytes()
        gold = bytearray()
        for head in manifest["outputs"]:
            offset = head["address"] - 0x30000000
            gold.extend(result.stdout[offset:offset + head["bytes"]])
        assert gold == (folder / (sample + ".gold")).read_bytes()
        counts.add((reads * 4, writes * 4))
    assert len(counts) == 1
    return counts.pop()


def compare(root, name):
    case = root / "inputs" / name / "g.onnx"
    fixture(name, case)
    data = root / "data.npy"
    p6, p7 = root / "p6" / name, root / "p7" / name
    runner = root / "reference_runner"
    try:
        original = compile_model(case, data, p6, samples=2, target=P6_TARGET)
    except ValueError as exc:
        if name not in CASES[-7:]:
            raise
        (case.parent / "p6_error.txt").write_text(str(exc) + "\n")
        old_count = old_reads = old_writes = matched = ""
    else:
        old_count = original["command_count"]
        old_reads, old_writes = replay(p6, runner, original)
        matched = 0

    manifest = compile_model(case, data, p7, samples=2, target=P7_TARGET)
    reads, writes = replay(p7, runner, manifest)
    if old_count:
        for sample in manifest["samples"]:
            for ext in (".cmd.rgbx", ".gold"):
                tag = sample + ext
                assert (p6 / tag).read_bytes() == (p7 / tag).read_bytes(), (name, tag)
            matched += (p7 / (sample + ".gold")).stat().st_size
    stats = json.loads((p7 / "accuracy.json").read_text())
    heads = [h for sample in stats["reports"] for h in sample["outputs"]]
    with (p7 / "schedule.csv").open() as stream:
        ops = " ".join(entry["op"] for entry in csv.DictReader(stream))
    return dict(case=name, p6_cmd=old_count, p6_read_B=old_reads, p6_write_B=old_writes,
                cmd=manifest["command_count"], read_B=reads, write_B=writes,
                params_B=manifest["parameter_bytes"], ops=ops, samples=stats["samples"],
                p6_matched_B=matched, fp32_opt_max_abs=stats["fp32_optimization_max_abs"],
                fp32_mean_abs=sum(h["mae"]*h["elements"] for h in heads)/sum(h["elements"] for h in heads),
                fp32_worst_abs=max(h["max_abs"] for h in heads),
                cosine_min=min((h["cosine"] for h in heads if h["cosine"] is not None), default=""),
                sha256=manifest["artifact_sha256"]["model.cmd"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="a new output folder")
    root = parser.parse_args().out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    data = np.random.default_rng(20261230).uniform(-5, 5, (2, 16, 16, 16)).astype(np.float32)
    np.save(root / "data.npy", data)
    build_reference(root / "reference_runner", "cc", p6=True)
    rows = []
    for name in CASES:
        row = compare(root, name)
        rows.append(row)
        print(name, row["p6_cmd"] or "rejected", "->", row["cmd"], row["ops"], flush=True)
    paired = [r for r in rows if r["p6_cmd"]]
    assert len(rows) == 34 and len(paired) == 27
    assert sum(r["p6_matched_B"] for r in paired) == 282624
    with (root / "graphs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("PASS 34 P7 packages, 27 paired P6 graphs and 282624 matched output bytes")


if __name__ == "__main__":
    main()
