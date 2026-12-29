"""Check full_pipe vs P0 RTL traces and optionally the two P0 FPGA suites."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work/p1"
REPORTS = ROOT / "evaluation/npu/reports"
SAMPLE = "FudanPed00001"


def cases(folder):
    return json.loads((folder / "plan.json").read_text())["cases"]


def stats(folder, name):
    prefix = folder / (name + ".cmd")
    n, size, cycles, reads, writes = map(int, prefix.with_suffix(".cmd.stats").read_text().split())
    data = prefix.with_suffix(".cmd.tensors").read_bytes()
    if len(data) != size or size != writes * 4 or data != (folder / (name + ".reference.tensors")).read_bytes():
        raise ValueError(f"RTL trace mismatch: {folder.name}/{name}")
    return n, size, cycles, reads, writes


def compare():
    old, new = WORK / "tn_model_p0_base", WORK / "tn_model_p0"
    baseline = {r["name"]: r for r in cases(old)}
    for r in cases(new):
        name = r["name"]
        ref = baseline.pop(name)
        for key in ("cmd", "params", "params2", "rhs", "image", "heads"):
            if r.get(key) != ref.get(key):
                raise ValueError(f"Different {key}: {name}")
        n, size, cycles, reads, writes = stats(new, name)
        m, length, before, old_reads, old_writes = stats(old, name)
        trace = name + ".reference.tensors"
        if (n != r["count"] or n != ref["count"] or (n, size, writes) != (m, length, old_writes)
                or (new / trace).read_bytes() != (old / trace).read_bytes()
                or (reads, writes) != (r["read_words"], r["write_words"])
                or (old_reads, old_writes) != (ref["read_words"], ref["write_words"])):
            raise ValueError(f"Unexpected count or tensor change: {name}")
        yield dict(case=name, tensors=n, bytes=size, full_pipe_rtl_cycles=before,
                   p0_rtl_cycles=cycles, speedup=round(before/cycles, 4),
                   full_pipe_reads=old_reads, p0_reads=reads, writes=writes)
    if baseline:
        raise ValueError(f"Missing P0 cases: {list(baseline)}")


def public_cases():
    src = WORK / "p0_public"
    selected = [c for c in cases(src) if c["sample"] == SAMPLE]
    if {c["model"] for c in selected} != {"vww", "resnet8", "mbv2", "lite0"} or len(selected) != 4:
        raise ValueError("Prepare the four public classifiers before running this step")
    for c in selected:
        n, _, cycles, reads, writes = stats(src, c["name"])
        if n != c["count"]:
            raise ValueError(c["name"])
        c.update(read_words=reads, write_words=writes)
        yield c, cycles


def prepare(variant="p0"):
    src, dst = WORK / "p0_public", WORK / (variant + "_first")
    dst.mkdir(exist_ok=True)
    selected = []
    for c, _ in public_cases():
        for key in ("cmd", "params", "params2", "image"):
            if key in c:
                filename = c[key]["file"]
                shutil.copyfile(src / filename, dst / filename)
        name = c["name"] + ".gold"
        shutil.copyfile(src / name, dst / name)
        selected.append(c)
    (dst / "plan.json").write_text(json.dumps(dict(cases=selected, target="p2_" + variant), indent=2))


def public_board():
    folder = WORK / "p0_first"
    board = folder / "board-p2_p0"
    uploads = [set(p.read_text().splitlines()) for p in (
        REPORTS / "npu_u55_public_classifiers_uart.txt", board / "uart.log")]
    with (REPORTS / "npu_u55_public_board.csv").open(newline="") as fp:
        previous = list(csv.DictReader(fp))
    for c, rtl_cycles in public_cases():
        name = c["name"]
        old = [r for r in previous if r["sample"] == SAMPLE and r["model"] == c["model"]]
        if len(old) != 2 or {r["trial"] for r in old} != {"1", "2"}:
            raise ValueError(f"Expected two full_pipe trials: {name}")
        for key in ("cmd", "params", "params2", "image"):
            if key in c:
                p = c[key]
                sent = (f"W {p['file']} addr=0x{0x30000000 + p['offset']:08X} "
                        f"bytes={p['length']} crc={p['crc']:08X} PASS")
                if not all(sent in log for log in uploads):
                    raise ValueError(f"Different board packets: {p['file']}")
        gold = (WORK / "p0_public" / (name + ".gold")).read_bytes()
        crc = f"{zlib.crc32(gold):08X}"
        if any(r["crc32"] != crc or int(r["dma_writes"]) != c["write_words"]
               or int(r["npu_commands"]) != c["count"] or int(r["checked_bytes"]) != len(gold)
               or r["dma_reads"] != old[0]["dma_reads"] for r in old):
            raise ValueError(f"Different baseline: {name}")
        runs = []
        for suffix in ("-npu", "-npu-r2"):
            stem = board / (name + suffix)
            r = json.loads(stem.with_suffix(".json").read_text())
            if (stem.with_suffix(".raw").read_bytes() != gold or r["rc"] or r["status"] != 2
                    or r["index"] + 1 != c["count"] or r["hz"] != 54000000
                    or r["cycles"] != r["exec"] + r["fetch"] + c["count"]
                    or r["reads"] != c["read_words"] or r["writes"] != c["write_words"]):
                raise ValueError(f"Unexpected P0 board result: {stem}")
            runs.append(r["cycles"])
        before = mean(int(r["npu_cycles"]) for r in old)
        after = mean(runs)
        yield dict(model=c["model"], sample=SAMPLE, trials_per_build=2, crc32=crc,
                   full_pipe_mean_cycles=before, p0_mean_cycles=after, p0_rtl_cycles=rtl_cycles,
                   full_pipe_ms=round(before/54000, 5), p0_ms=round(after/54000, 5),
                   speedup=round(before/after, 4), saved_pct=round(100*(1-after/before), 2),
                   full_pipe_reads=old[0]["dma_reads"], p0_reads=c["read_words"], writes=c["write_words"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-public", action="store_true", help="stage four verified samples for the board")
    mode.add_argument("--public-board", action="store_true", help="check two trials per classifier")
    args = parser.parse_args()
    if args.prepare_public:
        prepare()
    else:
        rows = list(public_board() if args.public_board else compare())
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
