"""Run separate Gowin synthesis jobs and two standalone packing tests."""

import argparse
import csv
import os
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = ROOT / "work/espdl_area"
CELLS = ("address_walk", "byte_merge", "wide_dot", "narrow", "rank_pair", "scalar_lane")
TOPS = ("area_two", "area_harness")


def measure(top, gw):
    folder = WORK / top
    if gw:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "syn.log").open("wb") as f:
            subprocess.run(
                [str(gw), (HERE / "probe.tcl").as_posix()],
                cwd=folder,
                check=True,
                env=dict(os.environ, TN_AREA_TOP=top),
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    xml = ElementTree.parse(folder / "impl/gwsynthesis/estimate_syn_rsc.xml").getroot()
    if xml.attrib["name"] != top:
        raise ValueError("Incorrect top")
    record = {"top": top}
    for key in ("Lut", "Alu", "Register", "Bsram", "Ssram", "MULTADDALU18X18", "ALU54D"):
        record["syn_" + key] = int(xml.attrib.get("T_" + key, "0").split("(")[0])
    if top in TOPS:
        text = (folder / "impl/pnr/estimate.rpt.txt").read_text(encoding="utf-8")
        for key in ("Logic", "Register", "CLS", "DSP"):
            record["pnr_" + key] = re.search(r"^ +" + key + r" +\| +([\d.]+)/", text, re.MULTILINE)[1]
        record["pnr_LUT"], record["pnr_ALU"] = re.search(r"\((\d+) LUT, (\d+) ALU,", text).groups()
    print(record, flush=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gw", type=Path, help="path to gw_sh.exe, omit to parse existing builds")
    p.add_argument("--write", action="store_true", help="replace the area snapshot")
    a = p.parse_args()
    data = [measure(top, a.gw.resolve() if a.gw else None) for top in (*CELLS, *TOPS)]
    fields = list(data[-1])
    result = HERE / "gowin.csv"
    if a.write:
        with result.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    with result.open(encoding="utf-8") as f:
        if list(csv.DictReader(f)) != [{k: str(row.get(k, "")) for k in fields} for row in data]:
            raise ValueError("Area differs from archived run")


if __name__ == "__main__":
    main()
