"""Check the latest npu_v2 synthesis and routed timing from the repository root.

Run python -B -m dv.npu.v2.compact_resources to print the CSV row. Add
--write to publish only after the resource, clock and slack checks pass.

Gowin UG285-1.3.7E sections 2.1 and 5 (Table 5-1) specify 18 Kibit
BSRAMs and 16-deep SSRAM primitives. The XML T_Ssram counts instances.
The synthesis HTML gives the width breakdown. Charge each whole CFU
RAM16 at 16 x 4 bits even when a narrower primitive is configured.
"""

import argparse
import csv
import io
import re
from pathlib import Path
from xml.etree import ElementTree

from dv.p6_board import resource_summary


IMPL = Path("fpga/npu_v2/impl")
OUTPUT = Path("evaluation/npu/v2/reports/v2_slim_resources.csv")
DESIGN = "tangnano20k_npu_v2"
LIMIT = 32_000
BLOCK_BYTES = 18 * 1024 // 8
RAM16_WIDTHS = {f"RAM16{port}{width}": width for port in ("S", "SDP") for width in (1, 2, 4)}


def _total(module, field):
    # T_Field has the form total(local). Only Field is additive across nodes.
    match = re.fullmatch(r"(\d+)\((\d+)\)", module.get("T_" + field, ""))
    if not match:
        raise ValueError(f"Missing or invalid T_{field} on {module.get('name')}")
    total, local = map(int, match.groups())
    if local != int(module.get(field, 0)) or total != sum(int(m.get(field, 0)) for m in module.iter()):
        raise ValueError(f"Inconsistent T_{field} hierarchy on {module.get('name')}")
    return total


def _ram16(html, count):
    # This Gowin release writes the indentation as repeated semicolon-free &nbsp.
    rows = re.findall(r'<td class="label">(?:&nbsp;?)+(RAM16\w+)</td>\s*<td>(\d+)</td>', html)
    parts = dict.fromkeys(RAM16_WIDTHS, 0)
    for name, number in rows:
        if name not in parts or parts[name]:
            raise ValueError(f"Unknown or repeated SSRAM type {name}")
        parts[name] = int(number)
    if not count or sum(parts.values()) != count:
        raise ValueError("RAM16 primitive counts disagree with synthesis XML")
    return parts


def _storage(root, html, routed):
    nodes = root.findall("./SubModule[@name='u_soc']/SubModule[@name='u_npu']")
    if len(nodes) != 1:
        raise ValueError("Expected one u_soc/u_npu instance")
    npu = nodes[0]
    for field, key in (("Bsram", "BSRAM"), ("Ssram", "SSRAM"), ("Register", "Register")):
        if _total(root, field) != int(routed[key]):
            raise ValueError(f"SoC {key} counts disagree between synthesis and place and route")
    blocks = _total(npu, "Bsram")
    ssrams = _total(npu, "Ssram")
    regs = _total(npu, "Register")
    # Full-chip primitive counts include two independent 32x24 CPU
    # register-file mirrors. Account for them separately, after checking
    # the synthesized hierarchy, without relaxing the SoC budget.
    parts = _ram16(html, int(routed["SSRAM"]))
    external = int(routed["SSRAM"]) - ssrams
    if external:
        rf = [n for n in root.iter() if n.get("name") == "gen_regfile_fpga.register_file_i"]
        if len(rf) != 1 or external != 24 or _total(rf[0], "Ssram") != external:
            raise ValueError("Unexpected distributed RAM outside the NPU")
        if parts["RAM16SDP4"] < external:
            raise ValueError("Missing register file RAM16SDP4 cells")
        parts["RAM16SDP4"] -= external
    payload = sum(parts[k] * 16 * width for k, width in RAM16_WIDTHS.items()) // 8
    bbytes = blocks * BLOCK_BYTES
    sbytes = ssrams * 8
    rbytes = (regs + 7) // 8
    upper = bbytes + sbytes + rbytes
    return dict(
        npu_bsram_blocks=blocks, npu_bsram_bytes=bbytes,
        npu_ssram_count=ssrams, **parts, npu_ssram_payload_bytes=payload,
        npu_ssram_upper_bytes=sbytes, npu_register_bits=regs, npu_register_upper_bytes=rbytes,
        npu_storage_upper_bytes=upper, limit_exclusive_bytes=LIMIT, margin_to_limit_bytes=LIMIT - upper,
    )


def collect():
    xml = IMPL / "gwsynthesis" / (DESIGN + "_syn_rsc.xml")
    html = IMPL / "gwsynthesis" / (DESIGN + "_syn.rpt.html")
    outputs = [IMPL / "pnr" / (DESIGN + ext) for ext in (".fs", ".rpt.txt", ".timing_paths", "_tr_content.html")]
    paths = [xml, html, *outputs]
    times = {p: p.stat().st_mtime_ns for p in paths}
    if max(times[xml], times[html]) > min(times[p] for p in outputs):
        raise ValueError("Routed outputs predate synthesis. Finish the npu_v2 build before checking")
    row = dict(resource_summary("npu_v2"), build="npu_v2_slim")
    row.update(_storage(ElementTree.parse(xml).getroot(), html.read_text(encoding="utf-8"), row))
    if any(p.stat().st_mtime_ns != times[p] for p in paths):
        raise ValueError("Build artifacts changed while checking resources")
    return row


def check(row):
    if row["npu_storage_upper_bytes"] >= LIMIT:
        raise ValueError(f"NPU storage must be strictly below {LIMIT} bytes")
    for key, minimum in (("setup_ns", 0), ("hold_ns", 0), ("npu_fmax_mhz", 54), ("cpu_fmax_mhz", 27)):
        if not float(row[key]) >= minimum:
            raise ValueError(f"{key}={row[key]} misses {minimum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help=f"Publish a passing row to {OUTPUT}")
    args = parser.parse_args()
    try:
        row = collect()
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=row.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
        print(text.getvalue(), end="")
        check(row)
        if args.write:
            OUTPUT.write_text(text.getvalue(), encoding="utf-8", newline="")
    except (OSError, ValueError, ElementTree.ParseError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
