"""Recompile the pinned ESP-DL tree with A+B. No historical pass list is used for selection."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from dv.npu.v2 import suite
from dv.npu.v2.staged_gate import count, ops
from tools.tinynpu.v2.espdl import (
    compiler,
    inputs,
    inventory,
    package,
    reader,
    segments,
    staged,
)
from tools.tinynpu.v2.isa import decode

from . import compare
from .public import COMMIT, require

SCAN = compare.REPORTS / "v2_ab_scan.csv"
NODES = compare.REPORTS / "v2_ab_native_nodes.csv"


def direct(source, root, g, program, row):
    x, _ = inputs.example(source, g, root)
    image = program.image(x)
    _, heads, result = package._replay(program, image)
    row.update(
        scope="pure",
        input_sha256=sha256(x.tobytes()).hexdigest(),
        output_sha256=sha256(b"".join(heads)).hexdigest(),
        descriptor_sha256=sha256(decode(program.cmd)).hexdigest(),
        read_words=result.reads,
        write_words=result.writes,
        launches=len(program.steps),
        native_npu_nodes=len(g.nodes),
        native_host_nodes=0,
        native_macs=row["logical_macs"],
    )
    return {"image": image, "params": program.params, "params2": program.params2, "cmd": program.cmd}


def mixed(source, root, g, row, details):
    feeds = staged.feeds(source, g, root)
    outputs, schedule = segments.execute(g, feeds, row["target"], policy="native", check=True)
    on_device = 0
    for i, (node, step) in enumerate(zip(g.nodes, schedule, strict=True)):
        require((i, node.name, node.op) == (step["index"], step["name"], step["op"]), row["path"])
        macs = count(g, node)
        if step["kind"] != "host":
            on_device += macs
        details.append(
            {
                "model": row["name"],
                "index": i,
                "op": node.op,
                "quant": node.attrs.get("quant_type", ""),
                "logical_macs": macs,
                "native": step["kind"],
            }
        )
    (key,) = g.inputs
    host = sum(s["kind"] == "host" for s in schedule)
    require(host > 0, row["name"] + " has no CPU nodes. Audit packing and stage an all-device test.")
    row.update(
        scope="host_assisted",
        input_sha256=staged.digest(feeds)[key],
        output_sha256=json.dumps(staged.digest(outputs), sort_keys=True),
        native_npu_nodes=len(g.nodes) - host,
        native_host_nodes=host,
        native_host_ops=ops(schedule, False),
        native_macs=on_device,
    )


def scan(root, check, verify_packets):
    rows, details = [], []
    packets = {}
    for info in inventory.inventory(root):
        require(info["revision"] == COMMIT, "ESP-DL checkout differs from the timing corpus")
        source = root / info["path"]
        g = reader.load(source)
        row = {k: info[k] for k in ("path", "target", "family", "nodes", "revision")}
        row.update(
            name=info["target"] + "_" + info["model"],
            source_sha256=info["sha256"],
            scope="",
            lower_error="",
            input_sha256="",
            output_sha256="",
            descriptor_sha256="",
            read_words="",
            write_words="",
            launches="",
            logical_macs="",
            native_macs="",
            native_npu_nodes="",
            native_host_nodes="",
            native_host_ops="",
        )
        try:
            p = compiler.lower(g, info["target"])
        except compiler.Unsupported as e:
            row["lower_error"] = str(e)
            if info["family"] == "doanet":
                row["scope"] = "deferred_float"
            else:
                row["logical_macs"] = sum(count(g, n) for n in g.nodes)
                mixed(source, root, g, row, details)
        else:
            row["logical_macs"] = sum(count(g, n) for n in g.nodes)
            payload = direct(source, root, g, p, row)
            if verify_packets:
                packets[row["name"]] = payload
        print(row["scope"], row["name"], row["native_host_nodes"], flush=True)
        rows.append(row)
    require(len(rows) == 55, "unexpected source count")
    if verify_packets:
        archived = {r["name"]: r for r in compare.read(compare.REPORTS / "v2_ab_pure_models.csv")}
        require(
            archived.keys() == packets.keys(),
            "Updated full-graph coverage, new FPGA captures required: "
            + str(sorted(archived.keys() ^ packets.keys())),
        )
        for name, parts in packets.items():
            capture = archived[name]
            folder = suite.P1 / capture["suite"]
            (case,) = [c for c in compare.load(folder / "plan.json")["cases"] if c["name"] == capture["case"]]
            for key, data in parts.items():
                require(
                    data == (suite.contents(folder, case[key]) if key in case else b""),
                    name + " changed " + key,
                )
    compare.save(SCAN, rows, check)
    compare.save(NODES, details, check)
    print("PASS A+B", dict(Counter(r["scope"] for r in rows)), len(details), "mixed nodes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=inventory.UPSTREAM)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--verify-packets",
        action="store_true",
        help="compare new direct commands, weights and inputs to the local A+B runs",
    )
    a = p.parse_args()
    scan(a.root, a.check, a.verify_packets)
