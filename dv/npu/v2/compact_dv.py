"""Verify staged C/BL4 replays and report simulation results independently of JTAG."""

import argparse
import hashlib
import json
from collections import defaultdict
from statistics import fmean

from . import suite
from .compact_gate import BASELINES, MODELS, REPORTS, SIZES, check, layer_deltas, persist, read, references
from .before_after import collect as archived
from .layers import load_profiles, semantic_groups


def cases(name):
    folder = suite.P1 / name
    suite.audit(name)
    stamp = json.loads((folder / "simulated.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    entries = plan["cases"]
    check(len(entries) == SIZES[name], name + " count")
    baseline = {}
    if name in BASELINES:
        baseline = {r["case"]: r for r in read(REPORTS / (BASELINES[name] + ".csv")) if r["trial"] == "1"}
        check(set(baseline) == {c["name"] for c in entries}, name + " baseline case set")
    for case in entries:
        key = case["name"]
        status, index, reads, writes, size, total, fetch, execute = map(
            int, (folder / (key + ".dv")).read_text().split()
        )
        check((status, index) == suite.expected(case), key + " status")
        check(reads == case.get("read_words", reads) and writes == case.get("write_words", writes), key + " DMA")
        layers = list(suite.profile_rows(folder, case, total))
        row = dict(
            suite=name, case=key, launches=case["count"], words=case["words"],
            status=status, index=index, read_words=reads, write_words=writes,
            tensor_bytes=size, dv_cycles=total, dv_fetch=fetch, dv_exec=execute,
            dot_cycles=sum(p["dot_cycles"] for p in layers), old_dv_cycles="",
            input_sha256=stamp["inputs"][key], descriptor_sha256="",
            result_sha256=stamp["results"][key], profile_sha256=stamp["profiles"][key],
            sources_sha256=stamp["sources"],
        )
        if baseline:
            ref = baseline[key]
            original = case.copy()
            if "read_words" in case:
                original["read_words"] = int(ref["read_words"])
            check(suite.bind(folder, plan, original)[1] == ref["input_sha256"], key + " packet identity")
            for field in ("launches", "status", "index", "write_words"):
                check(row[field] == int(ref[field]), key + " different " + field)
            row["old_dv_cycles"] = int(ref["dv_cycles"])
        if name in MODELS:
            raw = suite.decode(suite.contents(folder, case["cmd"]))
            row["descriptor_sha256"] = hashlib.sha256(raw).hexdigest()
            check(row["descriptor_sha256"] == baseline[key]["descriptor_sha256"], key + " descriptors")
        yield row, [tuple(r[k] for k in ("cycles", "dot_cycles", "ahead_cycles", "captures")) for r in layers]


def collect():
    targets = references()
    records, models, semantic = [], [], []
    for name in SIZES:
        groups, profiles = defaultdict(list), {}
        for r, profile in cases(name):
            records.append(r)
            if name in MODELS:
                key = r["case"]
                model = "kws" if key.startswith("tst_") else key.split("__")[0]
                groups[model].append(r)
                tail = profile.pop()
                profile[-1] = tuple(a + b for a, b in zip(profile[-1], tail))
                profiles[key] = profile
        print(name, SIZES[name], "C+DV", flush=True)
        if not groups:
            continue
        previous = defaultdict(list)
        for row in read(REPORTS / (BASELINES[name] + ".csv")):
            previous[row["case"]].append(row)
        old = load_profiles(BASELINES[name], previous)
        if name == "v2_slim_bench":
            semantic = semantic_groups(profiles, archived(REPORTS / "v2_benchmark.csv", False))
            for row, prev in zip(semantic, read(REPORTS / "v2_pipe_bench_layers.csv"), strict=True):
                for field in ("model", "launches", "ops", "deep"):
                    check(str(row[field]) == prev[field], "Different Vela grouping")
                row["phase_b_dv"] = prev["dv_cycles"]
                row["delta_phase_b"] = round(row["dv_cycles"] - float(prev["dv_cycles"]), 4)
        for model, rows in groups.items():
            deep, high, _ = targets[model]
            label = "vww_pruned" if name == "v2_slim_pruned" else model
            layers = layer_deltas(name, label, rows, profiles, old, True)
            result = dict(
                suite=name, model=label, samples=len(rows),
                previous_dv_mean=round(fmean(r["old_dv_cycles"] for r in rows), 3),
                dv_mean=round(fmean(r["dv_cycles"] for r in rows), 3),
                dv_max=max(r["dv_cycles"] for r in rows),
                deep_estimate=deep, high_estimate=high,
            )
            for op in ("RGB", "DW", "DW5"):
                for field in ("old_dv_cycles", "dv_cycles"):
                    result[op.lower() + "_" + field] = round(sum(r[field] for r in layers if r["op"] == op), 3)
            models.append(result)
    check(len({r["sources_sha256"] for r in records}) == 1, "Mixed simulator sources")
    check(len(semantic) == 175, "Incomplete benchmark groups")
    return records, models, semantic


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    records, models, semantic = collect()
    persist(REPORTS / "v2_slim_dv.csv", records, args.write)
    persist(REPORTS / "v2_slim_dv_models.csv", models, args.write)
    persist(REPORTS / "v2_slim_dv_groups.csv", semantic, args.write)
    print(len(records), "C+DV cases,", sum(r["status"] != 2 for r in records), "expected failures")
