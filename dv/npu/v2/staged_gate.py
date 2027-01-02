"""Combine pure and host-assisted ESP-DL runs, preserving their measurement boundaries."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import prod
from pathlib import Path

from tools.tinynpu.v2.espdl import reader, segments

from . import gate, optimization_gate, suite
from .staged import GROUPS, REPORTS, ROOT, models

BUILD = "ed80b8a9060212763ded580f884df1f721c2cce063d4785f098a7a32945dc478"
POLICIES = ("compute", "wide", "uart")
check = gate.check
read = optimization_gate.read


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def load(file):
    return json.loads(file.read_text())


def dump(name, records):
    with (REPORTS / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in records for k in r))
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def ops(rows, device):
    return " ".join(
        f"{op}={n}"
        for op, n in sorted(Counter(row["op"] for row in rows if (row["kind"] != "host") == device).items())
    )


def count(g, n):
    if n.op == "MatMul":
        return prod(g.shapes[n.outputs[0]]) * g.shapes[n.inputs[0]][-1]
    return segments.macs(g, n)


def generate(root):
    results = {}
    details = []
    for row in read("v2_opt_results"):
        path = row["path"]
        check(digest(root / path) == row["source_sha256"], "Input file changed: " + path)
        info = results[path] = {k: row[k] for k in ("path", "name", "target", "nodes", "source_sha256")}
        if row["family"] == "doanet":
            info["scope"] = "deferred_float"
            continue
        if row["status"] == "PASS":
            g = reader.load(root / path)
            macs = sum(count(g, n) for n in g.nodes)
            info.update(
                scope="pure",
                logical_macs=macs,
                compute_macs=macs,
                wide_macs=macs,
                uart_macs=macs,
                compute_nodes=len(g.nodes),
                wide_nodes=len(g.nodes),
                uart_nodes=len(g.nodes),
                suite=row["suite"],
                packets=1,
                launches=row["launches"],
                dv_cycles=row["dv_cycles"],
                board_cycles=row["board_cycles"],
                board_bytes=row["board_bytes"],
                input_sha256=row["input_sha256"],
                output_sha256=json.dumps(
                    {k: v["tiny_sha256"] for k, v in json.loads(row["outputs"]).items()}, sort_keys=True
                ),
            )
    for group in GROUPS:
        name = "v2_stage_" + group
        folder = suite.P1 / name
        proof = load(folder / "verified.json")
        check(
            proof["mixed_sha256"] == digest(folder / "mixed.json")
            and proof["simulation_sha256"] == digest(folder / "simulated.json")
            and proof["uart_sha256"] == digest(folder / ("board-npu_v2-" + proof["tag"]) / "uart.log"),
            "Repeat staged verify for " + group,
        )
        mixed = load(folder / "mixed.json")
        compute = load(folder / "compute.json")
        wide = compute if group == "y11" else load(folder / "wide.json")
        records = read(name)
        cases = load(folder / "plan.json")["cases"]
        offset = 0
        for i, row in models(group):
            path = row["path"]
            g = reader.load(root / path)
            info = results[path]
            data = compute[path], wide[path], mixed[path]
            uart = mixed[path]
            check(uart["source_sha256"] == info["source_sha256"] and uart["target"] == row["target"], path)
            check(uart["first"] == offset and uart["count"] > 0, path)
            selected = records[offset : offset + uart["count"]]
            check(
                [case["case"] for case in selected]
                == [f"m{i:02d}_s{p:04d}" for p in range(offset, offset + uart["count"])],
                path,
            )
            size = sum(
                part["length"]
                for c in cases[offset : offset + uart["count"]]
                for k, part in c.items()
                if k in suite.KEYS
            )
            offset += uart["count"]
            info.update(
                scope="host_assisted",
                suite=name,
                packets=len(selected),
                upload_bytes=size,
                logical_macs=sum(count(g, n) for n in g.nodes),
                input_sha256=next(iter(uart["inputs"].values())),
                output_sha256=json.dumps(uart["outputs"], sort_keys=True),
            )
            for k in ("launches", "board_bytes", "dv_cycles", "board_cycles"):
                info[k] = sum(int(r[k]) for r in selected)
            for policy, run in zip(POLICIES, data, strict=True):
                check(
                    run["inputs"] == uart["inputs"] and run["outputs"] == uart["outputs"],
                    path + " policy mismatch",
                )
                check(len(g.nodes) == len(run["nodes"]), path + " incomplete graph")
                info[policy + "_host_ops"] = ops(run["nodes"], False)
                info[policy + "_npu_ops"] = ops(run["nodes"], True)
                on_device = [g.nodes[n["index"]] for n in run["nodes"] if n["kind"] != "host"]
                info[policy + "_nodes"] = len(on_device)
                info[policy + "_macs"] = sum(count(g, n) for n in on_device)
            for j, n in enumerate(g.nodes):
                node = {
                    "model": row["name"],
                    "index": j,
                    "op": n.op,
                    "quant": n.attrs.get("quant_type", ""),
                    "logical_macs": count(g, n),
                }
                for policy, run in zip(POLICIES, data, strict=True):
                    r = run["nodes"][j]
                    check((r["index"], r["op"], r["name"]) == (j, n.op, n.name), path + " changed node")
                    node[policy] = r["kind"]
                details.append(node)
        check(offset == len(records) == len(cases), name + " excess packets")
    check(len(results) == 55 and all("scope" in r for r in results.values()), "Missing exports")
    dump("v2_stage_models", list(results.values()))
    dump("v2_stage_nodes", details)


def audit(local=False):
    source = suite.source_digest() if local else optimization_gate.HISTORY["p2"]
    runs = read("v2_stage_models")
    base = read("v2_opt_results")
    check([r["path"] for r in runs] == [r["path"] for r in base], "Inventory mismatch")
    check(
        Counter(r["scope"] for r in runs) == {"pure": 33, "host_assisted": 19, "deferred_float": 3},
        "Scope mismatch",
    )
    nodes = defaultdict(list)
    for node in read("v2_stage_nodes"):
        nodes[node["model"]].append(node)
    for row, b in zip(runs, base, strict=True):
        check(all(row[k] == b[k] for k in ("name", "target", "nodes", "source_sha256")), b["path"])
        if row["scope"] == "pure":
            check(
                b["status"] == "PASS"
                and all(row[k] == b[k] for k in ("input_sha256", "dv_cycles", "board_cycles", "board_bytes")),
                b["name"],
            )
        elif row["scope"] == "deferred_float":
            check(b["family"] == "doanet" and not row["board_cycles"], b["name"])
        else:
            nn = nodes.pop(row["name"])
            check([int(n["index"]) for n in nn] == list(range(int(row["nodes"]))), b["name"])
            check(sum(int(n["logical_macs"]) for n in nn) == int(row["logical_macs"]), b["name"])
            for key in POLICIES:
                device = [n for n in nn if n[key] != "host"]
                check(0 < len(device) == int(row[key + "_nodes"]), b["name"])
                check(sum(int(n["logical_macs"]) for n in device) == int(row[key + "_macs"]), b["name"])
            check(
                all(
                    n["compute"] != "host"
                    for n in nn
                    if n["op"] in ("Conv", "Gemm", "MatMul") and n["quant"] == "S8"
                ),
                b["name"] + " host S8",
            )
    check(not nodes, "Unexpected nodes")
    for group in GROUPS:
        name = "v2_stage_" + group
        group_rows = [r for r in runs if r["suite"] == name]
        records = gate.verify(name, sum(int(r["packets"]) for r in group_rows), 1, {BUILD}, source, local)
        for i, model in models(group):
            (r,) = [r for r in group_rows if r["path"] == model["path"]]
            captures = [c for c in records if c["case"].startswith(f"m{i:02d}_")]
            check(len(captures) == int(r["packets"]), r["name"])
            for key in ("launches", "board_bytes", "board_cycles", "dv_cycles"):
                check(sum(int(c[key]) for c in captures) == int(r[key]), r["name"] + " " + key)
    print("PASS 33 pure graphs + 19 host-assisted graphs, 3 streaming float graphs deferred")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="build the inventory from verified local runs")
    parser.add_argument("--root", type=Path, default=ROOT / "work/espdl/upstream")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    optimization_gate.main(args.local or args.write)
    if args.write:
        generate(args.root)
    audit(args.local or args.write)
