"""Extract the eight real YOLO11 Softmax/QuantizeLinear boundaries for the area test."""

import csv
import hashlib
from pathlib import Path

import numpy as np

from dv.npu.v2.staged import models
from tools.tinynpu.v2.espdl import reader, samples, segments

root = Path("work/espdl/upstream")
out = Path("work/stage_a_samples")
out.mkdir(exist_ok=True)
delta = np.arange(256, dtype=np.float64)
np.rint(np.exp(-delta / 8) * (1 << 22)).astype("<u4").tofile(out / "table.bin")
lines = []
with Path("evaluation/npu/v2/reports/v2_stage_models.csv").open(encoding="utf-8") as f:
    identities = {row["path"]: row["input_sha256"] for row in csv.DictReader(f)}
for index, row in models("y11"):
    path = root / row["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["source_sha256"]:
        raise ValueError(path)
    g = reader.load(path)
    saved = Path("work/espdl/staged") / row["name"] / "input.npy"
    feeds = (
        {g.inputs[0]: np.load(saved, allow_pickle=False)}
        if saved.is_file()
        else samples.example(path, g, root)
    )
    if hashlib.sha256(feeds[g.inputs[0]].tobytes()).hexdigest() != identities[row["path"]]:
        raise ValueError(f"{path}: input differs from archived run, check the JPEG decoder")
    values = {**g.constants, **feeds}
    state = {}
    for i, node in enumerate(g.nodes):
        segments._one(g, node, values, row["target"], state)
        if node.op == "Softmax":
            quant = g.nodes[i + 1]
            assert quant.op == "QuantizeLinear" and quant.inputs[0] == node.outputs[0]
            segments._one(g, quant, values, row["target"], state)
            src, dst = node.inputs[0], quant.outputs[0]
            assert values[src].shape == values[dst].shape == (1, 2, 400, 400)
            assert values[src].dtype == values[dst].dtype == np.int8
            assert list(g.exponents[src]) == [-3]
            bits = -g.exponents[dst][0]
            assert bits in (8, 9, 11)
            values[src].tofile(out / f"{index}.in")
            values[dst].tofile(out / f"{index}.ref")
            lines.append(f"{index} {bits} {int(row['target'] == 'p4')}\n")
            break
    else:
        raise ValueError(f"No attention softmax in {path}")
    del values
(out / "meta.txt").write_text("".join(lines))
print(f"{len(lines)} input/output pairs")
