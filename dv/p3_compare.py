"""Check P3 board results against the P2 UART captures and C-checked RTL."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import sys
from zlib import crc32

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "evaluation/npu/reports"
SUITE = ROOT / "work/p1/u55_32_p3"
BOARD = SUITE / "board-p2_p3"


def rows(path, key):
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    result = {r[key]: r for r in records}
    if len(result) != len(records):
        raise ValueError(f"Duplicate {key} in {path}")
    return result


def check_trial(log, row, suffix):
    tag = row["case"] + suffix
    line, = (s for s in log if s.startswith(tag + " rc="))
    s = dict(item.split("=") for item in line.split()[1:])
    n, size = int(row["commands"]), int(row["output_bytes"])
    expected = dict(rc="0", hz="54000000", reads=row["reads"], writes=row["writes"])
    if row["kind"] == "probe":
        expected.update(status="2", index=str(n - 1))
    else:
        expected.update(stages_completed="2", stage_index="1", npu_commands=str(n),
                        cpu_stages="1", npu_status="2")
    cycles = int(s["cycles"])
    if (not expected.items() <= s.items() or cycles != int(s["exec"]) + int(s["fetch"]) + n
            or log.count(f"{tag} matched={size} bytes PASS") != 1):
        raise ValueError(f"Board counters or output mismatch: {tag}")
    return cycles


def compare(local_rtl=None):
    ref = rows(REPORTS / "npu_u55_32_p2_rtl.csv", "case")
    probes = rows(REPORTS / "npu_u55_32_probes.csv", "probe")
    rtl = rows(local_rtl or REPORTS / "npu_p3_stream_rtl.csv", "case")
    p2 = (REPORTS / "npu_u55_32_p2_uart.txt").read_text().splitlines()
    p3 = ((BOARD / "uart.log") if local_rtl else REPORTS / "npu_p3_stream_uart.txt").read_text().splitlines()
    if (len(ref) != 25 or rtl.keys() != ref.keys() or len(probes) != 20
            or set(probes) != {k for k, r in rtl.items() if r["kind"] == "probe"}
            or " SRAM p2_p3 BOOT=True" not in p3[0] or not p3[-1].endswith("tick PASS")):
        raise ValueError("Expected 20 probes and five KWS inputs on the P3 bitstream")
    # Compare every upload and output chunk, including split UART transfers.
    def transfers(log):
        return [s for s in log if s.startswith(("W ", "head "))]
    if transfers(p2) != transfers(p3):
        raise ValueError("Different P2/P3 command, input, parameter or output packets")
    result = []
    for name, row in rtl.items():
        old = ref[name]
        if row["build"] != "p3" or any(row[k] != old[k] for k in
                ("kind", "commands", "trace_bytes", "output_bytes", "writes", "crc32",
                 "litert_max_lsb", "litert_unequal", "top1_equal")):
            raise ValueError(f"Output changed: {name}")
        reads = int(old["reads"])
        if int(row["reads"]) != (reads // 4 if name == "nearest2" else reads):
            raise ValueError(f"Unexpected read count: {name}")
        before, after = [], []
        for suffix in ("-npu", "-npu-r2"):
            before.append(check_trial(p2, old, suffix))
            after.append(check_trial(p3, row, suffix))
            if local_rtl:
                raw = (BOARD / (name + suffix + ".raw")).read_bytes()
                if (raw != (SUITE / (name + ".gold")).read_bytes()
                        or f"{crc32(raw):08X}" != row["crc32"]):
                    raise ValueError(f"Raw readback mismatch: {name}{suffix}")
        a, b = mean(before), mean(after)
        if not local_rtl and name in probes and b != float(probes[name]["p3_mean_cycles"]):
            raise ValueError(f"Archived P3 probe mismatch: {name}")
        vela = int(probes[name]["vela_est_cycles"]) if name in probes else None
        result.append(dict(case=name, kind=row["kind"], p2_mean_cycles=a,
                           p3_trial1=after[0], p3_trial2=after[1], p3_mean_cycles=b,
                           p3_rtl_cycles=row["rtl_cycles"], speedup=round(a/b, 4),
                           p3_npu_ms=round(b/54000, 6), p3_dma_bytes=4*(int(row["reads"])+int(row["writes"])),
                           output_crc32=row["crc32"], vela_high_end_est_cycles=vela,
                           p3_over_vela_est=round(b/vela, 4) if vela else None))
    return result


VISION = ROOT / "work/p3/vision"


def vision():
    """Compare P3 RTL against archived RTL cycles for the same four classifiers."""
    if __package__:
        from .p0_compare import public_cases
    else:
        from p0_compare import public_cases
    folder = VISION
    ref = rows(REPORTS / "npu_p2_window_public_board.csv", "model")
    old_log = (REPORTS / "npu_p2_window_public_uart.txt").read_text().splitlines()
    for case, cycles in public_cases(folder):
        baseline = ref[case["model"]]
        for key in ("image", "params", "params2", "cmd"):
            if key in case:
                part = case[key]
                data = (folder / part["file"]).read_bytes()
                upload = (f"W {part['file']} addr=0x{0x30000000 + part['offset']:08X} "
                          f"bytes={len(data)} crc={crc32(data):08X} PASS")
                if upload not in old_log:
                    raise ValueError(f"Changed packet: {part['file']}")
        before = int(baseline["p2_rtl_cycles"])
        yield dict(model=case["model"], sample=case["sample"], commands=case["count"],
                   p2_rtl_cycles=before, p3_rtl_cycles=cycles, saved_pct=round(100*(1-cycles/before), 3),
                   reads=case["read_words"], writes=case["write_words"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local-rtl", type=Path, help="Use fresh --p3 RTL CSV with local board logs and readbacks")
    mode.add_argument("--vision", action="store_true", help="Check C/RTL traces of the four vision classifiers")
    mode.add_argument("--prepare-public", action="store_true", help="Stage four C/RTL-checked P3 classifiers")
    mode.add_argument("--public-board", action="store_true", help="Check P3 classifier results and DMA counts")
    args = parser.parse_args()
    if args.prepare_public or args.public_board:
        if __package__:
            from .p0_compare import prepare
            from .p2_compare import public_board
        else:
            from p0_compare import prepare
            from p2_compare import public_board
        if args.prepare_public:
            prepare("p3", VISION)
            sys.exit(0)
        records = list(public_board("p3", VISION))
    else:
        records = list(vision()) if args.vision else compare(args.local_rtl)
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
