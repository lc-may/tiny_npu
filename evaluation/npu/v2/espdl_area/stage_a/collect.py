"""Collect stage A placement trials without publishing a production bitstream."""

import argparse
import csv
import re
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

from dv.npu.v2.compact_resources import DESIGN, _storage

HERE = Path(__file__).resolve().parent


def collect(mode):
    build = Path("fpga/npu_v2") if mode == "baseline" else Path("work") / f"stage_a_{mode}"
    impl = build / "impl"
    base = impl / "pnr"

    def text(ext):
        return (base / (DESIGN + ext)).read_text(encoding="utf-8")

    resources = text(".rpt.txt")
    paths = text(".timing_paths")
    timing = " ".join(re.sub(r"<[^>]*>", " ", text("_tr_content.html")).split())
    r = {"mode": mode}
    for unit in ("Logic", "Register", "CLS", "BSRAM", "--SSRAM(RAM16)", "DSP"):
        key = "SSRAM" if unit.startswith("--") else unit
        r[key] = re.search(r"^\s*" + re.escape(unit) + r"\s*\|\s*([0-9.]+)", resources, re.MULTILINE)[1]
    r["LUT"], r["ALU"] = re.search(r"\((\d+) LUT, (\d+) ALU,", resources).groups()
    for clock, name in (("CLKOUT", "npu"), ("CLKOUTD", "cpu")):
        r[name + "_mhz"] = re.search(clock + r"\.default_gen_clk \S+ ([0-9.]+)\(MHz\)", timing)[1]
    for kind in ("SETUP", "HOLD"):
        r[kind.lower() + "_ns"] = min(
            map(float, re.findall("^" + kind + r"\s+(-?[\d.]+)", paths, re.MULTILINE))
        )
    r["timing"] = (
        "PASS"
        if min(r["setup_ns"], r["hold_ns"]) >= 0 and float(r["npu_mhz"]) >= 54 and float(r["cpu_mhz"]) >= 27
        else "FAIL"
    )
    syn = impl / "gwsynthesis"
    root = ElementTree.parse(syn / (DESIGN + "_syn_rsc.xml")).getroot()
    stats = _storage(root, (syn / (DESIGN + "_syn.rpt.html")).read_text(encoding="utf-8"), r)
    for k in ("npu_register_bits", "npu_storage_upper_bytes"):
        r[k] = stats[k]
    r["fs_sha256"] = sha256((base / (DESIGN + ".fs")).read_bytes()).hexdigest()
    if mode != "baseline":
        log = (build / "build.log").read_bytes().replace(b"\0", b"")
        if b"EX3988" in log or b"ERROR  (" in log:
            raise ValueError(f"Check {build} build log")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    rows = [collect(m) for m in ("baseline", "stride", "serial", "guard", "shared")]
    dest = HERE / "routed.csv"
    if args.write:
        with dest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with dest.open(encoding="utf-8") as f:
        snapshot = list(csv.DictReader(f))
    # Gowin embeds build timestamps in .fs, even for an identical netlist.
    for r, prior in zip(rows, snapshot, strict=True):
        for k, v in r.items():
            if k != "fs_sha256" and str(v) != prior[k]:
                raise ValueError(f"{r['mode']} changed {k}")
        print(r["mode"], r["Logic"], r["CLS"], r["npu_mhz"], r["setup_ns"], r["hold_ns"], r["timing"])


if __name__ == "__main__":
    main()
