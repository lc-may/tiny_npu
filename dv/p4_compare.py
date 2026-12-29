"""P4 regression measurements for the P3 classifier and operator fixtures."""
import argparse
import csv
from statistics import mean
import sys
from zlib import crc32

from .p0_compare import ROOT, WORK, REPORTS, prepare, stats
from .p2_compare import public_board
from .p3_compare import check_trial, rows

VISION = ROOT / "work/p4/vision"


def layers():
    """Use the same command groups as the P3 ResNet8 breakdown."""
    count, _, cycles, reads, writes = stats(VISION, "resnet8__FudanPed00001")
    with (ROOT / "work/npu_profile/states.csv").open() as stream:
        ops = [r for r in csv.DictReader(stream) if int(r["count"]) == count]
    if [int(r["index"]) for r in ops] != list(range(17)):
        raise ValueError("Expected a single ResNet8 pass")
    ref = rows(REPORTS / "npu_u55_32_resnet8_layers.csv", "p3_indices")
    result = []
    for key, previous in ref.items():
        subset = [ops[int(i)] for i in key.split("+")]
        hist = [list(map(int, r["state_histogram"].split())) for r in subset]
        total = sum(map(sum, hist)) + sum(int(r["fetch"]) + int(r["checks"]) for r in subset)
        dense = previous["op"].startswith("dense3")
        result.append(dict(indices=key, op=previous["op"], p3_rtl_cycles=previous["p3_rtl_cycles"],
                           p4_rtl_cycles=total, vela_high_end_est_cycles=previous["vela_high_end_est_cycles"],
                           p4_patch_cycles=sum(h[10] for h in hist) if dense else 0,
                           p4_dot_cycles=sum(h[17] for h in hist),
                           **{k: sum(int(r[k]) for r in subset) for k in
                              ("patch_requests", "patch_reads", "reads", "writes")}))
    if [sum(r[k] for r in result) for k in ("p4_rtl_cycles", "reads", "writes")] != [cycles, reads, writes]:
        raise ValueError("Layer counters do not match the C-checked RTL run")
    return result


def board_log(suite, reference):
    old = (REPORTS / reference).read_text().splitlines()
    new = (WORK / suite / "board-p2_p4/uart.log").read_text().splitlines()
    # The two builds must see identical uploads and every chunk of output.
    def packets(log):
        return [s for s in log if s.startswith(("W ", "head "))]
    if (" SRAM p2_p4 BOOT=True" not in new[0] or not new[-1].endswith("tick PASS")
            or packets(old) != packets(new)):
        raise ValueError(f"P4 board suite incomplete or differs from P3: {suite}")
    return new


def vision():
    board_log("p4_first", "npu_p3_stream_public_uart.txt")
    baseline = rows(REPORTS / "npu_p3_stream_public_board.csv", "model")
    for r in public_board("p4", VISION):
        ref = baseline[r["model"]]
        if any(str(r[k]) != ref[k] for k in ("sample", "commands", "crc32", "output_bytes", "writes")):
            raise ValueError(f"Classifier mismatch: {r['model']}")
        before = float(ref["p3_mean_cycles"])
        yield dict(**r, p3_mean_cycles=before, p3_reads=ref["reads"],
                   speedup=round(before/r["p4_mean_cycles"], 4))


def probes():
    folder = WORK / "u55_32_p4"
    log = board_log(folder.name, "npu_p3_stream_uart.txt")
    before = rows(REPORTS / "npu_p3_stream_compare.csv", "case")
    rtl = rows(ROOT / "work/p4/replay.csv", "case")
    if len(rtl) != 25 or rtl.keys() != before.keys():
        raise ValueError("Expected the same 20 probes and five KWS samples")
    for name, row in rtl.items():
        ref = before[name]
        if row["build"] != "p4" or row["crc32"] != ref["output_crc32"]:
            raise ValueError(f"Unexpected reference: {name}")
        trials = []
        for suffix in ("-npu", "-npu-r2"):
            trials.append(check_trial(log, row, suffix))
            raw = (folder / "board-p2_p4" / (name + suffix + ".raw")).read_bytes()
            if raw != (folder / (name + ".gold")).read_bytes() or f"{crc32(raw):08X}" != row["crc32"]:
                raise ValueError(f"Raw readback mismatch: {name}")
        avg = mean(trials)
        yield dict(case=name, kind=row["kind"], p3_mean_cycles=ref["p3_mean_cycles"],
                   p4_trial1=trials[0], p4_trial2=trials[1], p4_mean_cycles=avg,
                   p4_rtl_cycles=row["rtl_cycles"], speedup=round(float(ref["p3_mean_cycles"])/avg, 4),
                   p4_dma_bytes=4*(int(row["reads"])+int(row["writes"])), output_crc32=row["crc32"],
                   vela_high_end_est_cycles=ref["vela_high_end_est_cycles"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-public", action="store_true")
    mode.add_argument("--public-board", action="store_true")
    mode.add_argument("--layers", action="store_true")
    mode.add_argument("--probes", action="store_true")
    args = parser.parse_args()
    if args.prepare_public:
        prepare("p4", VISION)
        sys.exit(0)
    records = layers() if args.layers else list(vision() if args.public_board else probes())
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
