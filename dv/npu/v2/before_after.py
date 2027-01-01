"""Compare audited v2.0 runs. Deltas are candidate minus baseline (negative is faster).

python3 -B -m dv.npu.v2.before_after v2_overlap_bench
python3 -B -m dv.npu.v2.before_after v2_overlap_full --operators

Each FPGA trial contributes once. The DV counters in a sample's repeated
rows come from a single simulation, so DV and DMA averages use one per input.
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean


REPORTS = Path(__file__).resolve().parents[3] / "evaluation/npu/v2/reports"
SAMPLES = {"vww": 3, "resnet8": 3, "mbv2": 3, "lite0": 3, "kws": 5}
# input_sha256 covers the case record, all packets (including the wire command
# and resident weights), offsets and gold bytes. The descriptor hash additionally
# checks the decoded launches. DMA measurements are deliberately not identity.
IDENTITY = (
    "launches",
    "words",
    "status",
    "index",
    "hz",
    "dv_tensor_bytes",
    "board_bytes",
    "image_crc32",
    "output_crc32",
    "descriptor_sha256",
    "input_sha256",
    "board_sha256",
)
DMA = ("read_words", "write_words")
DV = ("dv_cycles", "dv_fetch", "dv_exec")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def collect(path, operators, *, model_repeats=3):
    cases = defaultdict(list)
    builds = set()
    for row in read(path):
        name = row["case"]
        if operators and (row["launches"] != "1" or row["status"] != "2"):
            continue
        if row["result"] != "PASS" or row["status"] != "2" or row["hz"] != "54000000":
            raise ValueError(f"{path.name}/{name}: failed trial or unexpected clock")
        launches = int(row["launches"])
        if (
            not 1 <= launches <= 1024
            or int(row["index"]) != launches - 1
            or not launches < int(row["words"]) <= 16384
        ):
            raise ValueError(f"{path.name}/{name}: invalid command counters")
        for key in (
            "input_sha256",
            "descriptor_sha256",
            "board_sha256",
            "bitstream_sha256",
            "firmware_sha256",
            "image_crc32",
            "output_crc32",
        ):
            width = 8 if key.endswith("crc32") else 64
            if not re.fullmatch(rf"[0-9a-fA-F]{{{width}}}", row[key]):
                raise ValueError(f"{path.name}/{name}: invalid {key}")
        if (
            min(int(row[k]) for k in DMA) < 0
            or min(int(row[k]) for k in ("dv_tensor_bytes", "board_bytes")) <= 0
        ):
            raise ValueError(f"{path.name}/{name}: invalid DMA or tensor lengths")
        for device in ("dv", "board"):
            total, fetch, execute = (int(row[f"{device}_{k}"]) for k in ("cycles", "fetch", "exec"))
            if min(fetch, execute) < 0 or total != fetch + execute + launches:
                raise ValueError(f"{path.name}/{name}: inconsistent {device} counters")
        builds.add((row["bitstream_sha256"], row["firmware_sha256"]))
        cases[name].append(row)
    if len(builds) != 1:
        raise ValueError(f"{path.name}: empty report or mixed bitstream/firmware")
    repeats = len(next(iter(cases.values()))) if operators else model_repeats
    for name, rows in cases.items():
        if sorted(int(r["trial"]) for r in rows) != list(range(1, repeats + 1)):
            raise ValueError(f"{path.name}/{name}: missing or duplicate trials")
        for key in IDENTITY + DMA + DV:
            if any(r[key] != rows[0][key] for r in rows):
                raise ValueError(f"{path.name}/{name}: inconsistent {key} across trials")
    return cases


def metrics(cases, names):
    unique = [cases[name][0] for name in names]
    runs = [row for name in names for row in cases[name]]
    result = {key: fmean(int(r[key]) for r in unique) for key in DMA}
    for device, rows in (("dv", unique), ("board", runs)):
        for counter in ("cycles", "fetch", "exec"):
            key = f"{device}_{counter}"
            result[key] = fmean(int(r[key]) for r in rows)
        cycles = [int(r[device + "_cycles"]) for r in rows]
        result[device + "_min"] = min(cycles)
        result[device + "_max"] = max(cycles)
    return result


def benchmark_groups(folder, cases):
    summary = read(folder / "v2_benchmark_summary.csv")
    if len(summary) != len(SAMPLES) or {r["model"] for r in summary} != set(SAMPLES):
        raise ValueError("Expected exactly five reference models")
    if len(cases) != sum(SAMPLES.values()):
        raise ValueError("Expected exactly 17 reference samples")
    for ref in summary:
        model = ref["model"]
        prefix = "tst_" if model == "kws" else model + "__"
        names = [name for name in cases if name.startswith(prefix) and name.endswith("__p7")]
        if (
            len(names) != SAMPLES[model]
            or len(names) != int(ref["samples"])
            or len(names) * 3 != int(ref["trials"])
        ):
            raise ValueError(f"{model}: inconsistent reference sample count")
        old = metrics(cases, names)
        for key in ("board_cycles", "dv_cycles", "board_min", "board_max"):
            if round(old[key], 4) != float(ref[key]):
                raise ValueError(f"{model}: reference {key} differs from summary")
        deep = int(ref["deep_cycles"])
        if deep <= 0 or round(old["board_cycles"] / deep, 6) != float(ref["ratio_deep"]):
            raise ValueError(f"{model}: invalid Deep Embedded reference")
        yield model, names, deep


def compare(suite, *, operators=False, folder=REPORTS):
    baseline = "v2_full" if operators else "v2_benchmark"
    if not re.fullmatch(r"v2_[A-Za-z0-9_-]+", suite) or suite == baseline:
        raise ValueError("Choose a different v2_* suite name")
    before = collect(folder / (baseline + ".csv"), operators)
    after = collect(folder / (suite + ".csv"), operators)
    if set(before) != set(after):
        raise ValueError(f"{suite}: different case set: {sorted(set(before) ^ set(after))}")
    for name in before:
        for key in IDENTITY:
            if before[name][0][key] != after[name][0][key]:
                raise ValueError(f"{name}: {key} changed between runs")

    groups = ((k, [k], None) for k in before) if operators else benchmark_groups(folder, before)
    rows = []
    for label, names, deep in groups:
        old, new = metrics(before, names), metrics(after, names)
        row = {
            "case" if operators else "model": label,
            "samples": len(names),
            "before_trials": sum(len(before[n]) for n in names),
            "after_trials": sum(len(after[n]) for n in names),
        }
        for device in ("board", "dv"):
            key = device + "_cycles"
            row[f"{device}_delta_pct"] = round(100 * (new[key] / old[key] - 1), 5)
            if deep is not None:
                row["deep_cycles"] = deep
                for side, values in (("before", old), ("after", new)):
                    row[f"{side}_{device}_gap_deep"] = round(values[key] - deep, 4)
                    row[f"{side}_{device}_ratio_deep"] = round(values[key] / deep, 6)
        for key in old:
            row["before_" + key] = round(old[key], 4)
            row["after_" + key] = round(new[key], 4)
            if not key.endswith(("_min", "_max")):
                row["delta_" + key] = round(new[key] - old[key], 4)
        row["dma_changed_samples"] = sum(any(before[n][0][k] != after[n][0][k] for k in DMA) for n in names)
        rows.append(row)
    # Open the destination only after all samples and references have passed.
    path = folder / (suite + "_delta.csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("suite", nargs="?", default="v2_overlap_bench")
    parser.add_argument(
        "--operators", action="store_true", help="compare all successful single-launch cases with v2_full"
    )
    args = parser.parse_args()
    try:
        results = compare(args.suite, operators=args.operators)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if not args.operators:
        for r in results:
            print(
                f"{r['model']}: board {r['board_delta_pct']:+.3f}%, DV {r['dv_delta_pct']:+.3f}%, "
                f"board vs Deep {r['after_board_ratio_deep']:.4f}x, DMA changed in {r['dma_changed_samples']} samples"
            )
    print(f"{len(results)} rows written to {args.suite}_delta.csv")
