"""Archive-only comparison of the route_reg and post_overlap builds from commit 599735b.

Use run_dw_pw.sh for the current hardware, which writes work/dw_pw/npu/profile.csv.
"""
import csv
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORTS = ROOT / "evaluation/npu/reports"
REPORTS.mkdir(parents=True, exist_ok=True)
WORK = ROOT/"work/dw_pw"
PED = ROOT/"work/ped"
sys.path.insert(0, str(HERE.parent/"operators"))
sys.path.insert(0, str(HERE.parent/"yolo"))
from program import graph, lower, OP
from step_report import packet
from summarize import GROUPS

VARIANTS = ("route_reg", "post_overlap")


def parse(line):
    return {k: int(v) for k, v in re.findall(r"\b(\w+)=(\d+)", line)}


def board(name, kind, nodes):
    fs = ROOT/f"fpga/{name}/impl/pnr/tangnano20k_{name}.fs"
    digest = hashlib.sha256(fs.read_bytes()).hexdigest().upper()
    folder = PED/f"board-{name}-dw_pw"
    full = kind == "full"
    path = ROOT/f"sdk/out/{name}-mb224-uart.txt" if full else folder/"uart.log"
    log = path.read_text()
    assert "fs_sha256="+digest in log and "FreeRTOS" in log and "tick" in log
    seq, runs = [], []
    if full:
        assert "NPU PASS" in log and "NPU FAIL" not in log
        assert log.count("LOGITS PASS count=1000") == 3 and log.count("NODES PASS count=54") == 2
        seq.append([parse(s) for s in log.splitlines() if s.startswith("MB224 index=")])
        runs = [parse(s) for s in log.splitlines() if s.startswith("FULL54 ")]
        assert len(runs) == 3
        for n, r in zip(nodes, seq[0]):
            assert OP[n["op"]] == r["op"] and r["npu_hz"] == 54000000
    else:
        plan = json.loads((PED/"plan.json").read_text())
        assert log.endswith("tick PASS\n") and "repeat=2\n" in log
        assert packet("W", plan["params"]) in log
        assert log.count(packet("W", plan["models"]["silu"]["cmd"])) == 12
        for c in plan["cases"]:
            key = c["name"]
            assert packet("C", c["png"]) in log and log.count(packet("C", c["image"])) == 4
            gold = (PED/(key+".gold")).read_bytes()
            for suffix in ("", "-r2"):
                for mode in ("silu", "profile"):
                    stem = key+"-"+mode+suffix
                    assert (folder/(stem+".raw")).read_bytes() == gold and len(gold) == 20580
                    assert stem+" matched=20580 bytes PASS" in log
                    records = [parse(s) for s in log.splitlines()
                               if s.startswith(stem+(" rc=" if mode == "silu" else " index="))]
                    if mode == "profile":
                        seq.append(records)
                    else:
                        assert len(records) == 1
                        r = records[0]
                        assert r["rc"] == 0 and r["status"] == 2 and r["index"] == len(nodes)-1
                        runs.append(r)
        assert len(seq) == len(runs) == 6
    for trial in seq:
        assert len(trial) == len(nodes)
        for i, r in enumerate(trial):
            assert r["index"] == i and r["cycles"] == r["fetch"]+r["exec"]+1
    for r in runs:
        assert r["cycles"] == r["fetch"]+r["exec"]+len(nodes)
        assert r["npu_hz" if full else "hz"] == 54000000
        assert abs(r["cycles"] - 2*r["cpu_ticks"]) < 5400
        for field in (("rd_words", "wr_words") if full else ("reads", "writes")):
            assert all(sum(s[field] for s in trial) == r[field] for trial in seq)
    cycles = statistics.mean(r["cycles"] for r in runs)
    print(name, kind, "continuous", len(runs), round(cycles/54000, 6), "ms")
    (REPORTS/f"npu_dw_pw_{kind}_{name}.txt").write_text(log)
    return seq, cycles/54000


def profile(name, kind):
    if kind == "full":
        nodes = lower(graph((224, 1., 1000)), "fused")
        fields = ("rd_words", "wr_words")
    else:
        nodes = json.loads((PED/"silu.json").read_text())["nodes"]
        fields = ("reads", "writes")
    trials, elapsed = board(name, kind, nodes)
    with (WORK/f"{name}-{kind}.csv").open() as f:
        hist = list(csv.DictReader(f))
    assert len(hist) == len(nodes)
    sv = (ROOT/"rtl/npu/v1/tn_engine.sv").read_text()
    ids = {s: int(i) for block in re.findall(r"localparam \[5:0\] ([^;]+);", sv)
           for s, i in re.findall(r"([A-Z0-9_]+)=(\d+)", block)}
    rows = []
    for i, (n, trace) in enumerate(zip(nodes, hist)):
        assert int(trace["index"]) == i and int(trace["checks"]) == 1
        bins = list(map(int, trace["state_histogram"].split()))
        assert bins[ids["DONE"]] == 1 and bins[ids["ERROR"]] == 0
        parts = {k: sum(bins[ids[s]] for s in states.split()) for k, states in GROUPS.items()}
        front = int(trace["fetch"])+1
        total = front+sum(bins)
        parts["other"] = sum(bins)-sum(parts.values())
        rd, wr = int(trace["reads"]), int(trace["writes"])
        assert all((t[i][fields[0]], t[i][fields[1]]) == (rd, wr) for t in trials)
        cycles = [t[i]["cycles"] for t in trials]
        avg = statistics.mean(cycles)
        dot, mac = parts["dot"], n["mac"]
        if n["op"] == "DW":
            assert dot == n["ho"]*((n["ho"]+3)//4)*(n["co"]//4)*9
        if n["op"] == "PW":
            assert dot == ((n["ho"]**2+3)//4)*(n["co"]//4)*(n["ci"]//2)
        rows.append(dict(model=kind, variant=name, idx=i, layer=n["name"], op=n["op"],
                         post=n["post"], hin=n["h"], cin=n["ci"], hout=n["ho"], cout=n["co"],
                         mac=mac, board_cycles=avg, samples=len(cycles), min_cycles=min(cycles),
                         max_cycles=max(cycles), board_ms=round(avg/54000, 6),
                         utilization_pct=round(mac*100/(32*avg), 5),
                         lane_pct=round(mac*100/(32*dot), 5) if dot else "",
                         reads=rd, writes=wr, sim_total=total, sim_front=front,
                         **{"sim_"+k: v for k, v in parts.items()}))
    stats = list(map(int, (WORK/f"{name}-{kind}.cmd.stats").read_text().split()))
    assert [sum(r[k] for r in rows) for k in ("sim_total", "reads", "writes")] == stats[2:]
    return rows, elapsed


def groups(rows):
    layers = [r for r in rows if r["model"] == "full" or r["layer"].startswith("mb.")]
    dw = [r for r in layers if r["op"] == "DW"]
    pw = [r for r in layers if r["op"] == "PW"]
    proj = [r for r in pw if r["layer"].endswith(".project")]
    assert len(dw) == len(proj) == 17
    assert all(a["idx"]+1 == b["idx"] for a, b in zip(dw, proj))
    return {"DW": dw, "PW": pw, "DW+project": dw+proj, "DW+PW": dw+pw,
            "expand": [r for r in pw if r["layer"].endswith(".expand")], "project": proj}


def summarize(group, rows):
    totals = {k: sum(r[k] for r in rows) for k in rows[0]
              if k in ["mac", "board_cycles", "reads", "writes"] or k.startswith("sim_")}
    mac, cycles, dot = (totals[k] for k in ("mac", "board_cycles", "sim_dot"))
    return dict(model=rows[0]["model"], variant=rows[0]["variant"], group=group, layers=len(rows),
                **totals, ms=round(cycles/54000, 6), utilization_pct=round(100*mac/(32*cycles), 5),
                lane_pct=round(100*mac/(32*dot), 5), dot_time_pct=round(100*dot/totals["sim_total"], 5))


def save(name, rows):
    with (REPORTS/("npu_dw_pw_"+name+".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def chart(before, after):
    result = {}
    for key in ("pair", "DW", "PW", "expand", "project"):
        values, groups_by_variant = [], []
        for src in (before, after):
            grouped = groups(src)
            sets = list(zip(grouped["DW"], grouped["project"])) if key == "pair" else [[r] for r in grouped[key]]
            groups_by_variant.append([summarize(block[0]["layer"], block) for block in sets])
            values.append(summarize(key, grouped["DW+project" if key == "pair" else key]))
        data = []
        for a, b in zip(*groups_by_variant):
            label = a["group"].removeprefix("mb.").removesuffix(".depthwise")
            data.append([label, a["ms"], b["ms"], a["utilization_pct"], b["utilization_pct"], b["lane_pct"]])
        result[key] = dict(rows=data, t0=values[0]["ms"], t1=values[1]["ms"],
                           a=values[0]["utilization_pct"], b=values[1]["utilization_pct"])
    return result


def main():
    if not __debug__:
        raise ValueError("Assertions required")
    all_rows, summary, pair_rows = [], [], []
    dashboard = {}
    for kind in ("full", "ped"):
        (before, t0), (after, t1) = [profile(v, kind) for v in VARIANTS]
        dashboard[kind] = dict(time=[t0, t1], **chart(before, after))
        for a, b in zip(before, after):
            assert all(a[k] == b[k] for k in ("idx", "op", "mac", "reads", "writes", "sim_dot"))
        for rows in (before, after):
            all_rows.extend(rows)
            by_op = groups(rows)
            for dw, pw in zip(by_op["DW"], by_op["project"]):
                pair_rows.append(summarize(dw["layer"].rsplit(".", 1)[0], [dw, pw]))
            for key, group in by_op.items():
                record = summarize(key, group)
                summary.append(record)
                print(kind, record["variant"], key, *(record[k] for k in
                      ("mac","ms","utilization_pct","lane_pct","dot_time_pct")))
    save("layers", all_rows)
    save("summary", summary)
    save("pairs", pair_rows)
    template = (HERE/"dw_pw.html").read_text(encoding="utf-8")
    (REPORTS/"npu_dw_pw.html").write_text(template.replace("__DATA__", json.dumps(dashboard)), encoding="utf-8")


if __name__ == "__main__":
    main()
