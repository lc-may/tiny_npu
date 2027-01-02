"""Recompute coverage gaps and logical tensor sizes of the staged ESP-DL exports."""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from math import prod
from pathlib import Path

import numpy as np

from tools.tinynpu.v2.espdl import reader, weights

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def load_csv(name):
    with (HERE.parent / "reports" / f"v2_stage_{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def survey(model, records, source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != model["source_sha256"]:
        raise ValueError(f"Wrong ESP-DL revision for {source}")
    g = reader.load(source)
    # Allocate each op's outputs before freeing dead edges. No aliases, fusion,
    # physical padding, scratch, weight staging, or reordering.
    remaining = Counter(k for n in g.nodes for k in n.inputs)
    remaining.update(g.outputs)

    def size(k):
        return prod(g.shapes[k]) * np.dtype(g.dtypes[k]).itemsize

    live = {k: size(k) for k in g.inputs}
    peak = largest = max(live.values())
    host = Counter()
    softmax = set()
    attention = dw = projections = bias_max = 0
    for i, (n, r) in enumerate(zip(g.nodes, records, strict=True)):
        if (i, n.op) != (int(r["index"]), r["op"]):
            raise ValueError(f"Node mismatch for {source} at {i}")
        live.update({k: size(k) for k in n.outputs})
        largest = max(largest, max(live.values()))
        peak = max(peak, sum(live.values()))
        for k in n.inputs:
            remaining[k] -= 1
            if not remaining[k]:
                live.pop(k, None)
        for k in n.outputs:
            if not remaining[k]:
                live.pop(k)
        if r["wide"] == "host":
            host[n.op] += 1
        if n.op == "Attention":
            q, k, v = (g.shapes[t] for t in n.inputs[:3])
            if not (q == k == v and len(q) == 4):
                raise ValueError(n.name)
            b, h, s, d = q
            attention += 2 * b * h * s * s * d  # QK^T and PV, no softmax
        if n.op == "Softmax":
            softmax.add(g.shapes[n.inputs[0]][n.attrs.get("axis", -1)])
        if r["quant"] == "W8A16" and n.op == "Gemm":
            projections += 1
        if r["quant"] == "S16" and n.op in ("Conv", "Gemm"):
            if n.op == "Conv":
                _, bias, group = weights.conv(g, n)
                dw += int(group > 1)
            else:
                _, bias = weights.gemm(g, n)
            bias_max = max(bias_max, int(np.abs(bias.astype(np.int64)).max()))
    return {
        "model": model["name"],
        "nodes": len(g.nodes),
        "host_nodes_wide": sum(host.values()),
        "explicit_macs": int(model["logical_macs"]),
        "device_macs_wide": int(model["wide_macs"]),
        "extra_attention_macs": attention,
        "softmax_lengths": " ".join(map(str, sorted(softmax))),
        "s16_dw": dw,
        "w8a16_gemm": projections,
        "max_abs_s16_bias": bias_max,
        "constant_bytes": sum(a.nbytes for a in g.constants.values()),
        "max_activation_bytes": largest,
        "peak_live_bytes": peak,
        "host_ops_wide": " ".join(f"{op}={count}" for op, count in sorted(host.items())),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=ROOT / "work/espdl/upstream")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    nodes = defaultdict(list)
    for n in load_csv("nodes"):
        nodes[n["model"]].append(n)
    rows = [
        survey(r, nodes.pop(r["name"]), a.upstream / r["path"])
        for r in load_csv("models")
        if r["scope"] == "host_assisted"
    ]
    if len(rows) != 19 or nodes:
        raise ValueError("Unexpected graph count")
    path = HERE / "models.csv"
    if a.write:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    with path.open(encoding="utf-8") as f:
        if list(csv.DictReader(f)) != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise ValueError("Stale survey")
    for key in (
        "nodes",
        "host_nodes_wide",
        "s16_dw",
        "w8a16_gemm",
        "explicit_macs",
        "device_macs_wide",
        "extra_attention_macs",
    ):
        print(key, sum(r[key] for r in rows))
    print("Verified", len(rows), "models")


if __name__ == "__main__":
    main()
