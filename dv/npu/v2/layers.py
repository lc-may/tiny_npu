"""Aggregate per-launch BL4 observations on the same 175 Vela groups as v2.0."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from statistics import fmean

from .before_after import REPORTS, benchmark_groups, collect, read
from .suite import checked_name


PROFILE_KEYS = ("cycles", "dot_cycles", "ahead_cycles", "captures")


def load_profiles(suite, current, folder=REPORTS):
    stamp = json.loads((folder / (suite + "_simulated.json")).read_text())
    profiles = defaultdict(list)
    for row in read(folder / (suite + "_profile.csv")):
        records = profiles[row["case"]]
        expected = -1 if len(records) == int(current[row["case"]][0]["launches"]) else len(records)
        if int(row["index"]) != expected:
            raise ValueError(f"Out-of-order launch in {row['case']}")
        records.append(tuple(int(row[k]) for k in PROFILE_KEYS))
    if set(profiles) != set(current):
        raise ValueError(f"{suite}: incomplete profiles")
    for name, runs in current.items():
        r = runs[0]
        records = profiles[name]
        raw = "".join(" ".join(map(str, t)) + "\n" for t in records).encode()
        if (
            len(records) != int(r["launches"]) + 1
            or sum(t[0] for t in records) != int(r["dv_cycles"])
            or hashlib.sha256(raw).hexdigest() != stamp["profiles"][name]
        ):
            raise ValueError(f"{name}: profile does not match audited DV")
        # The original read-only probe charged the END suffix to the last op.
        tail = records.pop()
        records[-1] = tuple(a + b for a, b in zip(records[-1], tail))
    return profiles


def layers(suite, folder=REPORTS):
    baseline = collect(folder / "v2_benchmark.csv", False)
    current = collect(folder / (suite + ".csv"), False)
    if set(current) != set(baseline):
        raise ValueError("Expected the complete 17-sample run")
    for name, runs in current.items():
        if runs[0]["input_sha256"] != baseline[name][0]["input_sha256"]:
            raise ValueError(f"{name}: graph or inputs changed")
    profiles = load_profiles(suite, current, folder)
    rows = semantic_groups(profiles, baseline, folder)
    with (folder / (suite + "_layers.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def semantic_groups(profiles, baseline, folder=REPORTS):
    """Aggregate verified launch profiles on the same boundaries as Vela."""
    table = read(folder.parent / "design" / "deep_groups.csv")
    if set(profiles) != set(baseline):
        raise ValueError("Incomplete profile set")
    rows = []
    for model, names, deep in benchmark_groups(folder, baseline):
        groups = [r for r in table if r["model"] == model]
        indices = [[int(i) for i in g["launches"].split("+")] for g in groups]
        if sum(int(g["deep"]) for g in groups) != deep or any(
            sum(indices, []) != list(range(len(profiles[n]))) for n in names
        ):
            raise ValueError(f"{model}: incomplete semantic mapping")
        slower = 0
        for g, launches in zip(groups, indices):
            means = [
                fmean(sum(profiles[n][i][k] for i in launches) for n in names)
                for k in range(len(PROFILE_KEYS))
            ]
            cycles, dots, ahead, captures = means
            ref = int(g["deep"])
            slower += cycles > ref
            rows.append(
                dict(
                    model=model,
                    launches=g["launches"],
                    ops=g["tiny_ops"],
                    vela_ops=g["vela_ops"],
                    samples=len(names),
                    deep=ref,
                    dv20=g["dv20"],
                    dv_cycles=round(cycles, 4),
                    dv_minus_deep=round(cycles - ref, 4),
                    dv_delta=round(cycles - float(g["dv20"]), 4),
                    dot_cycles=round(dots, 4),
                    ahead_cycles=round(ahead, 4),
                    captures=round(captures, 4),
                )
            )
        print(f"{model}  {slower}/{len(groups)} groups over Deep")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=checked_name)
    layers(parser.parse_args().suite)
