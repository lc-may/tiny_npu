"""Compare an audited five-model suite with the archived P7 and Vela runs."""

import argparse
import csv
from collections import defaultdict
from statistics import fmean, geometric_mean

from .suite import ROOT, checked_name


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(suite):
    archive = ROOT / "evaluation/npu/reports"
    folder = ROOT / "evaluation/npu/v2/reports"
    p7 = read(archive / "npu_p7_summary.csv")
    history = defaultdict(list)
    benchmarks = {"p7_"+ref["model"] for ref in p7}
    for row in read(archive / "npu_p7_board.csv"):
        if row["suite"] in benchmarks and row["case"].endswith("__p7"):
            history[row["case"]].append(row)
    current = defaultdict(list)
    for row in read(folder / (suite+".csv")):
        current[row["case"]].append(row)
    if len(current) != 17 or set(current) != set(history):
        raise ValueError("Expected exactly the 17 P7 reference inputs")

    summary = []
    for ref in p7:
        model = ref["model"]
        cases = [k for k, rows in history.items() if rows[0]["suite"] == "p7_"+model]
        if len(cases) != int(ref["samples"]):
            raise ValueError(f"Missing samples for {model}")
        repeats = len(current[cases[0]])
        for name in cases:
            runs = current[name]
            if not repeats or sorted(int(r["trial"]) for r in runs) != list(range(1, repeats+1)):
                raise ValueError(f"{name}: missing or duplicated trial")
            for old in history[name]:
                for new in runs:
                    for v1, v2 in (("input_crc32", "image_crc32"), ("crc32", "output_crc32"),
                                   ("cmd_sha256", "descriptor_sha256"), ("commands", "launches"),
                                   ("reads", "read_words"), ("writes", "write_words"),
                                   ("output_bytes", "board_bytes"), ("hz", "hz")):
                        if old[v1] != new[v2]:
                            raise ValueError(f"{name}: different {v1} in P7 and v2")
                    if new["result"] != "PASS" or old["result"] != "PASS" or int(new["status"]) != 2:
                        raise ValueError(f"{name}: failed trial")
        runs = [r for k in cases for r in current[k]]
        cycles = [int(r["board_cycles"]) for r in runs]
        avg = fmean(cycles)
        old_avg = fmean(int(r["cycles"]) for k in cases for r in history[k])
        if abs(old_avg - float(ref["p7_cycles"])) > 0.0001:
            raise ValueError(f"{model}: P7 mean differs from archive")
        deep, high = (int(ref[k+"_vela_est_cycles"]) for k in ("deep", "high"))
        row = dict(model=model, samples=len(cases), trials=len(runs),
                   v1_cycles=round(old_avg, 4),
                   dv_cycles=round(fmean(int(current[k][0]["dv_cycles"]) for k in cases), 4),
                   board_cycles=round(avg, 4), board_min=min(cycles), board_max=max(cycles),
                   v1_delta_pct=round(100*(avg/old_avg-1), 5),
                   deep_cycles=deep, ratio_deep=round(avg/deep, 6),
                   high_cycles=high, ratio_high=round(avg/high, 6),
                   macs_per_cycle=round(int(ref["useful_macs"])/avg, 4))
        print(model, *(f"{v}" for v in list(row.values())[1:]))
        summary.append(row)
    for k in ("ratio_deep", "ratio_high"):
        print(k, "geomean", round(geometric_mean(r[k] for r in summary), 5),
              "at or below target", sum(r[k] <= 1 for r in summary), "/", len(summary))
    with (folder/(suite+"_summary.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=checked_name, nargs="?", default="v2_benchmark")
    compare(parser.parse_args().suite)
