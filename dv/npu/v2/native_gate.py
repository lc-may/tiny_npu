"""Audit A+B FPGA records and the two YOLO26 execution schedules."""

import argparse
import json
from collections import Counter

from . import compact_gate, compact_resources, gate, native_errors, suite
from .staged import GROUPS, models
from .staged_gate import check, digest, dump, load, ops, read

BOARD = "v2_ab_y26"
SUITES = {"v2_native": 34, "v2_ab_compat": 55, "v2_ab_invalid": 28, BOARD: 110}


def c_summary():
    """Keep complete C-model schedules separate from measured UART subsets."""
    base = {r["path"]: r for r in read("v2_stage_models")}
    result = []
    for group in GROUPS:
        data = load(suite.P1 / ("v2_stage_" + group) / "native.json")
        for _, model in models(group):
            path = model["path"]
            ref, run = base[path], data[path]
            check(list(run["inputs"].values()) == [ref["input_sha256"]], path)
            check(run["outputs"] == json.loads(ref["output_sha256"]), path)
            nn = run["nodes"]
            check(len(nn) == int(ref["nodes"]), path)
            check(all(n["kind"] != "host" for n in nn if n["op"] in ("Conv", "Gemm", "MatMul")), path)
            kinds = Counter(n["kind"] for n in nn)
            info = {k: ref[k] for k in ("name", "target", "nodes", "input_sha256", "output_sha256")}
            info.update(
                dot16=kinds["dot16"],
                q22_pairs=kinds["q22"] // 2,
                host=kinds["host"],
                host_ops=ops(nn, False),
                npu_ops=ops(nn, True),
            )
            result.append(info)
    return result


def generate():
    """Require verified UART replay before publishing mixed execution totals."""
    base = {r["path"]: r for r in read("v2_stage_models")}
    prior = read("v2_stage_nodes")
    folder = suite.P1 / BOARD
    native = load(suite.P1 / "v2_stage_y26/native.json")
    mixed = load(folder / "mixed.json")
    proof = load(folder / "verified.json")
    check(
        proof["mixed_sha256"] == digest(folder / "mixed.json")
        and proof["simulation_sha256"] == digest(folder / "simulated.json")
        and proof["uart_sha256"] == digest(folder / ("board-npu_v2-" + proof["tag"]) / "uart.log"),
        "Run staged verify on the current A+B packets",
    )
    records = read(BOARD)
    cases = load(folder / "plan.json")["cases"]
    results, nodes = [], []
    offset = 0
    for i, row in models("y26"):
        path = row["path"]
        old, full, board = base[path], native[path], mixed[path]
        check(board["policy"] == "native_uart" and board["first"] == offset, path)
        check(board["source_sha256"] == row["source_sha256"] == old["source_sha256"], path)
        check(
            full["inputs"] == board["inputs"] and list(full["inputs"].values()) == [old["input_sha256"]], path
        )
        check(full["outputs"] == board["outputs"] == json.loads(old["output_sha256"]), path)
        check(len(full["outputs"]) == 6, path)
        end = offset + board["count"]
        group = records[offset:end]
        check([r["case"] for r in group] == [f"m{i:02d}_s{j:04d}" for j in range(offset, end)], path)
        info = {
            k: old[k]
            for k in (
                "path",
                "name",
                "target",
                "source_sha256",
                "nodes",
                "logical_macs",
                "input_sha256",
                "output_sha256",
            )
        }
        info.update(
            packets=len(group),
            upload_bytes=sum(c[k]["length"] for c in cases[offset:end] for k in suite.KEYS if k in c),
        )
        for k in ("launches", "dv_cycles", "board_cycles", "board_bytes", "read_words", "write_words"):
            info[k] = sum(int(r[k]) for r in group)
        offset = end
        previous = [n for n in prior if n["model"] == row["name"]]
        for old_node, a, b in zip(previous, full["nodes"], board["nodes"], strict=True):
            check(a["name"] == b["name"] and a["op"] == b["op"] == old_node["op"], path)
            check(a["index"] == b["index"] == int(old_node["index"]), path)
            nodes.append(dict(old_node, native=a["kind"], native_uart=b["kind"]))
        for label, data in (("native", full), ("native_uart", board)):
            info[label + "_host_ops"] = ops(data["nodes"], False)
            info[label + "_npu_ops"] = ops(data["nodes"], True)
            on_device = [n for n in previous if data["nodes"][int(n["index"])]["kind"] != "host"]
            info[label + "_nodes"] = len(on_device)
            info[label + "_macs"] = sum(int(n["logical_macs"]) for n in on_device)
        results.append(info)
    check(offset == len(cases) == len(records), "Unaccounted packets")
    dump("v2_ab_models", results)
    dump("v2_ab_nodes", nodes)
    dump("v2_ab_native_c", c_summary())


def audit(local, write):
    (build,) = read("v2_ab_resources")
    compact_gate.check_resources(build)
    if local:
        row = compact_resources.collect()
        check(all(str(row[k]) == v for k, v in build.items()), "Different routed build")
    source = suite.source_digest()
    for name, count in SUITES.items():
        args = {}
        if name == native_errors.SUITE:
            args.update(errors=native_errors.REJECTIONS, partial_dma=native_errors.PARTIAL_DMA)
        rows = gate.verify(name, count, 1, {build["fs_sha256"]}, source, local, **args)
        if name == BOARD:
            captures = rows
    if write:
        generate()
    c_rows = read("v2_ab_native_c")
    refs = {r["name"]: r for r in read("v2_stage_models") if r["scope"] == "host_assisted"}
    check(len(c_rows) == len(refs) == 19 and {r["name"] for r in c_rows} == refs.keys(), "C inventory")
    for r in c_rows:
        check(all(refs[r["name"]][k] == r[k] for k in ("input_sha256", "output_sha256", "nodes")), r["name"])
    check(sum(int(r["dot16"]) for r in c_rows) == 392, "C wide dot coverage")
    check(sum(int(r["q22_pairs"]) for r in c_rows) == 16, "C row Softmax coverage")
    if local:
        check(c_rows == [{k: str(v) for k, v in r.items()} for r in c_summary()], "C schedule mismatch")
    index = read("v2_ab_models")
    nodes = read("v2_ab_nodes")
    base = {r["path"]: r for r in read("v2_stage_models")}
    check(len(index) == 4, "Expected four YOLO26 models")
    for (i, model), row in zip(models("y26"), index, strict=True):
        name = row["name"]
        check(name == model["name"], name)
        for k in ("source_sha256", "input_sha256", "output_sha256", "logical_macs", "nodes"):
            check(row[k] == base[model["path"]][k], name + " " + k)
        nn = [n for n in nodes if n["model"] == name]
        check([int(n["index"]) for n in nn] == list(range(int(row["nodes"]))), name)
        for policy in ("native", "native_uart"):
            selected = [n for n in nn if n[policy] != "host"]
            check(len(selected) == int(row[policy + "_nodes"]), name)
            check(sum(int(n["logical_macs"]) for n in selected) == int(row[policy + "_macs"]), name)
            kinds = Counter(n[policy] for n in nn)
            check(kinds["dot16"] == (27 if policy == "native" else 1), name)
            check(kinds["dynamic"] == kinds["q22"] == 4, name)
        check(row["logical_macs"] == row["native_macs"], name)
        group = [r for r in captures if r["case"].startswith(f"m{i:02d}_")]
        check(len(group) == int(row["packets"]), name)
        for k in ("launches", "dv_cycles", "board_cycles", "board_bytes", "read_words", "write_words"):
            check(sum(int(r[k]) for r in group) == int(row[k]), name + " " + k)
        print(name, row["board_cycles"], "FPGA segment cycles", row["native_nodes"], "native nodes")
    print("PASS A+B, four host-assisted YOLO26 graphs and 24 matching output tensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="also check the bitstream and all raw captures")
    parser.add_argument(
        "--write", action="store_true", help="publish the locally verified model and node CSVs"
    )
    args = parser.parse_args()
    audit(args.local or args.write, args.write)
