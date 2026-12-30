r"""Build a dedicated SRAM KWS pack benchmark, or verify its capture.

From repo root after staging work/p7/kws:
    python3 -B -m dv.p7_pack
    .\dv\p7_pack.ps1 -Port COM27
    python3 -B -m dv.p7_pack --check
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work/p7/pack"
SRC = ROOT / "work/p7/kws"
FRAME = OUT / "p7_pack.frame"
FS = ROOT / "fpga/npu/impl/pnr/tangnano20k_npu.fs"
ARCHIVED_FS = ROOT / "fpga/p2_p6/impl/pnr/tangnano20k_p2_p6.fs"


def fixtures():
    paths = sorted(SRC.glob("*__base.cmd.rgbx"))
    if len(paths) != 5:
        raise ValueError("Prepare the five KWS inputs with dv.p7_kws")
    for path in paths:
        name = path.name.removesuffix("__base.cmd.rgbx")
        base = path.read_bytes()
        compact = (SRC / (name + "__p7.cmd.rgbx")).read_bytes()
        if (len(base) != 1960 or len(compact) != 600 or
                any(base[i::4] != bytes([83])*490 for i in range(1, 4))):
            raise ValueError(f"{name}: expected P6 and P7 MFCC layouts with input zero 83")
        yield name, base, compact


def build(rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "p7_pack_vectors.h").open("w") as f:
        for i, label, n in ((1, "expanded", 1960), (2, "compact", 600)):
            f.write(f"static const uint8_t {label}[5][{n}] = {{\n")
            for r in rows:
                f.write("{" + ",".join(map(str, r[i])) + "},\n")
            f.write("};\n")
    host = OUT / "host_pack"
    subprocess.run(["cc", "-std=c11", "-Os", "-Wall", "-Wextra", "-Werror", "-DPACK_HOST",
                    "-I", OUT, ROOT / "dv/p7_pack.c", "-o", host], check=True)
    test = subprocess.check_output([host], text=True)
    if test.count(" p6_ticks=0 p7_ticks=0 PASS") != 50 or not test.endswith("PACK PASS\n"):
        raise ValueError("Host layout check failed")
    print("PASS all five P6 and P7 inputs match byte-for-byte on host", flush=True)
    subprocess.run(["bash", "sdk/build.sh", "-f", "Makefile", "-f", "../dv/p7_pack.mk",
                    "../work/p7/pack/p7_pack.frame"], cwd=ROOT, check=True)
    print(f"frame_sha256={sha256(FRAME.read_bytes()).hexdigest()}")


def check(rows):
    log = (OUT / "uart.log").read_text().splitlines()
    fs = FS
    if not fs.is_file() or log[:1] != ["fs_sha256=" + sha256(fs.read_bytes()).hexdigest()]:
        archive = ROOT / "evaluation/npu/reports/npu_p7_pack_uart.txt"
        if archive.read_text().splitlines() != log:
            raise ValueError("No matching NPU bitstream for the recorded SHA-256")
        fs = ARCHIVED_FS
        print(f"Using archived capture {archive}")
    target = ["fs_sha256=" + sha256(fs.read_bytes()).hexdigest(),
              "frame_sha256=" + sha256(FRAME.read_bytes()).hexdigest(),
              "PACK1 hz=27000000 samples=5 trials=10"]
    if log[:3] != target or len(log) != 54 or log[-1] != "PACK PASS":
        raise ValueError("Missing capture, wrong frame or unexpected firmware banner")
    results = []
    for i, line in enumerate(log[3:-1]):
        sample, trial = divmod(i, 10)
        first = 6 + ((sample+trial) & 1)
        m = re.fullmatch(f"PACK sample={sample} trial={trial} first={first} "
                         r"p6_ticks=([1-9]\d*) p7_ticks=([1-9]\d*) PASS", line)
        if m is None:
            raise ValueError(f"Invalid trial {i}: {line!r}")
        p6, p7 = map(int, m.groups())
        results.append(dict(sample=rows[sample][0], trial=trial, first=first,
                            p6_ticks=p6, p7_ticks=p7, p6_us=round(p6/27, 4), p7_us=round(p7/27, 4)))
    with (OUT / "pack.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for key in ("p6_ticks", "p7_ticks"):
        ticks = [row[key] for row in results]
        print(f"{key} n={len(ticks)} median={statistics.median(ticks)} "
              f"mean={statistics.mean(ticks):.2f} min={min(ticks)} max={max(ticks)} "
              f"mean_us={statistics.mean(ticks)/27:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    (check if parser.parse_args().check else build)(list(fixtures()))
