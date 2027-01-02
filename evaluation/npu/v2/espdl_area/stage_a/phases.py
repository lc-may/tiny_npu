"""Check four-phase pointwise lowering against the original ESP-DL sample graphs."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.tinynpu.v2.espdl import reader, samples, segments, weights, wide

ROOT = Path(__file__).resolve().parents[5]
UPSTREAM = ROOT / "work/espdl/upstream"


def phases(g, insert, conv, x, target):
    """Compute four 1x1 projections directly from the pre-insertion input codes."""
    a = conv.attrs
    if (
        insert.attrs["stride"] != [2, 2]
        or insert.attrs["output_padding"] != [0, 0]
        or a["kernel_shape"] != [2, 2]
        or a["pads"] != [1, 1, 1, 1]
        or a["dilations"] != [1, 1]
        or a["strides"] != [1, 1]
        or a["activation"] not in ("Linear", "Relu")
        or a["quant_type"] != "S8"
        or a["group"] != 1
    ):
        raise ValueError(f"Unsupported geometry for {conv.name}")
    src, w = conv.inputs[:2]
    dst = conv.outputs[0]
    kernel, bias, _ = weights.conv(g, conv)
    # InsertZeros copies input codes even when the intermediate exponent changes.
    shift = wide.exponent(g, src) + np.asarray(g.exponents[w], np.int64) - wide.exponent(g, dst)
    y = np.empty(g.shapes[dst], dtype=np.int8)
    flat = x.reshape(-1, x.shape[-1]).astype(np.int32)
    for dy, dx in np.ndindex(2, 2):
        # Only tap (1-dy, 1-dx) hits a non-inserted sample with top/left pad 1.
        matrix = kernel[:, 1 - dy, 1 - dx, :].astype(np.int32)
        acc = (flat @ matrix.T).astype(np.int64) + bias
        part = wide.requantize(acc, shift, np.int8, wide.rounding("Conv", target))
        if a["activation"] == "Relu":
            part = np.maximum(part, 0)
        y[:, dy::2, dx::2, :] = part.reshape(*x.shape[:-1], -1)
    return y


def check(row):
    path = UPSTREAM / row["path"]
    if sha256(path.read_bytes()).hexdigest() != row["source_sha256"]:
        raise ValueError(f"Wrong source file for {path}")
    g = reader.load(path)
    (src,) = g.inputs
    saved = ROOT / "work/espdl/staged" / row["name"] / "input.npy"
    x = np.load(saved, allow_pickle=False) if saved.is_file() else samples.example(path, g, UPSTREAM)[src]
    if sha256(x.tobytes()).hexdigest() != row["input_sha256"]:
        raise ValueError(f"Expected archived sample input for {path}")
    values = {**g.constants, src: x}
    state = {}
    # Follow data edges. Unrelated convolutions can occur between producer and consumer.
    insertions = {n.outputs[0]: n for n in g.nodes if n.op == "InsertZeros"}
    total = 0
    for i, n in enumerate(g.nodes):
        segments._one(g, n, values, row["target"], state)
        if n.op != "Conv" or n.inputs[0] not in insertions:
            continue
        insert = insertions.pop(n.inputs[0])
        y = phases(g, insert, n, values[insert.inputs[0]], row["target"])
        dst = n.outputs[0]
        np.testing.assert_array_equal(y, values[dst])
        values[dst] = y
        total += y.size
        print(f"{row['name']} Conv[{i}] {y.shape} PASS {y.size} codes", flush=True)
    if insertions or not total:
        raise ValueError(f"Missing convolution consumers for {path}")
    outputs = {k: sha256(values[k].tobytes()).hexdigest() for k in g.outputs}
    if outputs != json.loads(row["output_sha256"]):
        raise ValueError(f"Final graph output changed for {path}")
    return total


if __name__ == "__main__":
    with (ROOT / "evaluation/npu/v2/reports/v2_stage_models.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if "coco_seg" in r["name"] or "pp_ocr_v6_det" in r["name"]]
    total = sum(check(row) for row in rows)
    if len(rows) != 3 or total != 2 * 160 * 160 * 64 + 368 * 368 * 16 + 736 * 736:
        raise ValueError("Incomplete stage A phase coverage")
    print(f"PASS {len(rows)} samples, {total} intermediate codes and all graph output hashes")
