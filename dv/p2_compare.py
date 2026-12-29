"""Prepare or verify P2 vision board runs, or compare the three window probes with P1."""
import argparse
import csv
import json
from statistics import mean
import sys
from zlib import crc32

if __package__:
    from .p0_compare import REPORTS, WORK, prepare, public_cases
else:
    from p0_compare import REPORTS, WORK, prepare, public_cases

SUITE = WORK / "u55_32_p2"
PUBLIC = WORK / "p2_public"


def compare():
    board = SUITE / "board-p2_p2"
    probes = {r["probe"]: r for r in csv.DictReader((REPORTS / "npu_u55_32_probes.csv").read_text().splitlines())}
    refs = {r["case"]: r for r in csv.DictReader((REPORTS / "npu_u55_32_p1_rtl.csv").read_text().splitlines())}
    old_log = (REPORTS / "npu_u55_32_p1_uart.txt").read_text().splitlines()
    log = (board / "uart.log").read_text().splitlines()
    if "SRAM p2_p2 BOOT=True" not in log[0] or not log[-1].endswith("tick PASS"):
        raise ValueError("P2 board run incomplete")
    for name in ("avg2_s2", "max3_s2", "bilinear2"):
        base, ref = probes[name], refs[name]
        inp = (SUITE / (name + ".cmd.rgbx")).read_bytes()
        upload = f"W {name}.cmd.rgbx addr=0x30390000 bytes={len(inp)} crc={crc32(inp):08X} PASS"
        if old_log.count(upload) != 2 or log.count(upload) != 2:
            raise ValueError(f"{name}: P1/P2 inputs differ")
        n, size, rtl, reads, writes = map(int, (SUITE / (name + ".cmd.stats")).read_text().split())
        gold = (SUITE / (name + ".cmd.tensors")).read_bytes()
        if (n != 1 or size != len(gold) or size != writes * 4 or size != int(ref["output_bytes"])
                or f"{crc32(gold):08X}" != ref["crc32"]):
            raise ValueError(f"{name}: P2 output differs from P1")
        cycles = []
        for suffix in ("-npu", "-npu-r2"):
            tag = name + suffix
            stats = json.loads((board / (tag + ".json")).read_text())
            actual = [stats[k] for k in ("rc", "status", "index", "reads", "writes", "hz")]
            if (actual != [0, 2, 0, reads, writes, 54000000]
                    or stats["cycles"] != stats["fetch"] + stats["exec"] + n
                    or (board / (tag + ".raw")).read_bytes() != gold
                    or f"{tag} matched={size} bytes PASS" not in log):
                raise ValueError(f"{tag}: board counter or output mismatch")
            cycles.append(stats["cycles"])
        previous = []
        for suffix in ("-npu", "-npu-r2"):
            line, = (s for s in old_log if s.startswith(name + suffix + " rc=0 "))
            previous.append(int(line.split(" cycles=")[1].split()[0]))
        before, after = float(mean(previous)), mean(cycles)
        yield dict(probe=name, input_crc32=f"{crc32(inp):08X}", output_crc32=ref["crc32"],
                   p1_mean_cycles=before, p2_trial1=cycles[0], p2_trial2=cycles[1],
                   p2_mean_cycles=after, p2_rtl_cycles=rtl, speedup=round(before / after, 4),
                   p2_ms=round(after / 54000, 6), p1_bytes=4 * (int(ref["reads"]) + int(ref["writes"])),
                   p2_bytes=4 * (reads + writes), p2_reads=reads, p2_writes=writes,
                   vela_high_end_est_cycles=base["vela_est_cycles"])


def public_board(variant="p2", src=PUBLIC):
    """Check either window or stream builds against their own C/RTL run."""
    board = WORK / f"{variant}_first/board-p2_{variant}"
    log = (board / "uart.log").read_text().splitlines()
    if f"SRAM p2_{variant} BOOT=True" not in log[0] or not log[-1].endswith("tick PASS"):
        raise ValueError(f"{variant} public board run incomplete")
    for c, rtl in public_cases(src):
        name = c["name"]
        for key in ("cmd", "params", "params2", "image"):
            if key in c:
                p = c[key]
                data = (src / p["file"]).read_bytes()
                sent = (f"W {p['file']} addr=0x{0x30000000 + p['offset']:08X} "
                        f"bytes={len(data)} crc={crc32(data):08X} PASS")
                if log.count(sent) != (1 if key.startswith("params") else 2):
                    raise ValueError(f"Upload mismatch: {p['file']}")
        commands = (src / c["cmd"]["file"]).read_bytes()
        if len(commands) != c["count"] * 64:
            raise ValueError(f"Bad command list: {name}")
        # Local MAXPOOL, AVGPOOL and native BILINEAR2, excluding global pooling.
        windows = sum(op in (15, 16, 21) for op in commands[::64])
        gold = (src / (name + ".gold")).read_bytes()
        cycles = []
        for suffix in ("-npu", "-npu-r2"):
            tag = name + suffix
            s = json.loads((board / (tag + ".json")).read_text())
            expected = dict(rc=0, status=2, index=c["count"] - 1, hz=54000000,
                            reads=c["read_words"], writes=c["write_words"])
            if (not expected.items() <= s.items() or s["cycles"] != s["fetch"] + s["exec"] + c["count"]
                    or (board / (tag + ".raw")).read_bytes() != gold
                    or log.count(f"{tag} matched={len(gold)} bytes PASS") != 1):
                raise ValueError(f"{tag}: board counter or output mismatch")
            cycles.append(s["cycles"])
        result = dict(model=c["model"], sample=c["sample"], trials_per_build=len(cycles),
                      crc32=f"{crc32(gold):08X}", output_bytes=len(gold), commands=c["count"],
                      local_pool_or_bilinear=windows)
        if variant in ("p3", "p4"):
            ops = commands[::64]
            result.update(clip=ops.count(5), gap=ops.count(6), up2=ops.count(8),
                          concat=ops.count(9), lut=ops.count(18))
        timing = dict(trial1=cycles[0], trial2=cycles[1], mean_cycles=mean(cycles),
                      rtl_cycles=rtl, ms=round(mean(cycles) / 54000, 6))
        result.update({f"{variant}_{key}": value for key, value in timing.items()})
        result.update(reads=c["read_words"], writes=c["write_words"])
        yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-public", action="store_true", help="Stage four C/RTL-checked images for FPGA")
    mode.add_argument("--public-board", action="store_true", help="Verify the four P2 vision board runs")
    args = parser.parse_args()
    if args.prepare_public:
        prepare("p2", PUBLIC)
        sys.exit(0)
    results = list(public_board() if args.public_board else compare())
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
