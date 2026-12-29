"""Compare P0 and P1 runs without mixing RTL and board clocks."""
import argparse
import csv
import json
from statistics import mean
import sys
import zlib

from dv.p0_compare import REPORTS, WORK, cases, prepare, public_cases, stats


def compare_case(name, folder, baseline=None):
    commands, size, cycles, reads, writes = stats(folder, name)
    before = saved = ""
    if baseline:
        for suffix in (".cmd", ".cmd.params", ".cmd.params2", ".cmd.rgbx", ".cmd.rhs",
                       ".reference.tensors"):
            a, b = baseline / (name + suffix), folder / (name + suffix)
            if (a.exists() or b.exists()) and a.read_bytes() != b.read_bytes():
                raise ValueError(f"Different P0/P1 inputs or gold: {name}{suffix}")
        n, length, before, r, w = stats(baseline, name)
        if (commands, size, reads, writes) != (n, length, r, w):
            raise ValueError(f"Different P0/P1 tensor or DMA counts: {name}")
        saved = round(100 * (1 - cycles / before), 2)
    return dict(case=name, tensors=commands, bytes=size, read_words=reads, write_words=writes,
                p0_rtl_cycles=before, p1_rtl_cycles=cycles, saved_pct=saved)


def results(public):
    base, new = WORK / "tn_model_p0", WORK / "tn_model_p1"
    common = {case["name"] for case in cases(base)}
    for case in cases(new):
        name = case["name"]
        row = compare_case(name, new, base if name in common else None)
        if (row["tensors"], row["read_words"], row["write_words"]) != (
                case["count"], case["read_words"], case["write_words"]):
            raise ValueError(f"Mismatch with P1 C reference: {name}")
        common.discard(name)
        yield row
    if common:
        raise ValueError(f"Missing P0 cases: {sorted(common)}")
    if public:
        for case, _ in public_cases():
            yield compare_case(case["name"], WORK / "p1_public", WORK / "p0_public")


def public_board():
    folder = WORK / "p1_first"
    board = folder / "board-p2_p1"
    logs = [path.read_text().splitlines() for path in (
        REPORTS / "npu_p0_public_uart.txt", board / "uart.log")]
    if not all(any("tick PASS" in line for line in log) for log in logs):
        raise ValueError("Incomplete board run, missing firmware heartbeat")
    with (REPORTS / "npu_p0_public_board.csv").open(newline="") as stream:
        baseline = {row["model"]: row for row in csv.DictReader(stream)}
    expected = [case for case, _ in public_cases()]
    if cases(folder) != expected:
        raise ValueError("Stale P1 board plan")
    for case in expected:
        name = case["name"]
        old = baseline[case["model"]]
        rtl = compare_case(name, WORK / "p1_public", WORK / "p0_public")
        for key in ("cmd", "params", "params2", "image"):
            if key in case:
                p = case[key]
                sent = (f"W {p['file']} addr=0x{0x30000000 + p['offset']:08X} "
                        f"bytes={p['length']} crc={p['crc']:08X} PASS")
                if any(log.count(sent) != (2 if key in ("cmd", "image") else 1) for log in logs):
                    raise ValueError(f"Missing or different board data: {p['file']}")
        gold = (WORK / "p0_public" / (name + ".gold")).read_bytes()
        crc = f"{zlib.crc32(gold):08X}"
        if (old["sample"] != case["sample"] or old["crc32"] != crc
                or old["trials_per_build"] != "2" or int(old["p0_reads"]) != rtl["read_words"]
                or int(old["writes"]) != rtl["write_words"]):
            raise ValueError(f"Different P0 board workload: {name}")
        cycles = []
        for suffix in ("-npu", "-npu-r2"):
            stem = board / (name + suffix)
            r = json.loads(stem.with_suffix(".json").read_text())
            if (stem.with_suffix(".raw").read_bytes() != gold or r["rc"] or r["status"] != 2
                    or r["index"] + 1 != case["count"] or r["hz"] != 54000000
                    or r["cycles"] != r["exec"] + r["fetch"] + case["count"]
                    or r["reads"] != rtl["read_words"] or r["writes"] != rtl["write_words"]):
                raise ValueError(f"Unexpected P1 board result: {stem}")
            status = f"{stem.name} rc=0 status=2 index={r['index']} cycles={r['cycles']} "
            if not any(line.startswith(status) for line in logs[1]):
                raise ValueError(f"Missing timing record for {stem.name}")
            cycles.append(r["cycles"])
        before, after = float(old["p0_mean_cycles"]), mean(cycles)
        yield dict(model=case["model"], sample=case["sample"], trials_per_build=2, crc32=crc,
                   p0_mean_cycles=before, p1_trial1=cycles[0], p1_trial2=cycles[1],
                   p1_mean_cycles=after, p1_rtl_cycles=rtl["p1_rtl_cycles"],
                   p0_ms=round(before/54000, 5), p1_ms=round(after/54000, 5),
                   saved_pct=round(100*(1-after/before), 2), reads=r["reads"], writes=r["writes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--public", action="store_true", help="include the four vision networks")
    mode.add_argument("--prepare-public", action="store_true", help="stage P1 board samples")
    mode.add_argument("--public-board", action="store_true", help="compare two trials per network")
    args = parser.parse_args()
    if args.prepare_public:
        prepare("p1")
        sys.exit(0)
    rows = list(public_board() if args.public_board else results(args.public))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
