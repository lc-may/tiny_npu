"""Check archived P0/P1/P2 captures. Local P2 checks require matching current sources."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json

from . import compact_gate, gate, suite


REPORTS = suite.ROOT / "evaluation/npu/v2/reports"
HISTORY = {
    "p0": "511569adcb445fe4074d5d03de15160b3b0ac9ac5e5e2a8c7022cee94cf3d2e8",
    "p1": "564ea126ac8ec5c136f31d7290586aeabfccd7652080a69e8c9fce26ae057eed",
    "p2": "07355e2b36f1646d536838e114de7b35a2bff021d36e670116b97c7cc3536a10",
}
MODELS = {"qsmall": 10, "q224": 8, "q416": 6, "qocr": 1, "qlarge": 6, "320": 2}
REJECTIONS = {
    "v2_attention__p2_invalid_" + name: (0x304 if name == "weight_misaligned" else 0x404, 0)
    for name in (
        "alias_x",
        "alias_y",
        "weight_shift",
        "weight_misaligned",
        "over_slot",
        "bank2_q",
        "flags",
        "missing_tag",
        "table_span",
        "row_length",
        "row_height",
        "row_zy",
        "bad_row_marker",
    )
}


def read(name):
    with (REPORTS / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_phase(phase, groups, local=False):
    (build,) = read(f"v2_opt_{phase}_resources")
    compact_gate.check_resources(build)
    gate.check(int(build["SSRAM"]) == int(build["npu_ssram_count"]) + 24, "Missing CPU RAM16 cells")
    digest = suite.source_digest() if local else HISTORY[phase]
    records = {}
    for suffix, count in groups.items():
        name = "v2_opt_" + suffix
        rows = gate.verify(
            name, count, 1, {build["fs_sha256"]}, digest, local, errors=REJECTIONS if suffix == "p2" else None
        )
        hashes = json.loads((REPORTS / (name + "_simulated.json")).read_text())["profiles"]
        profiles = defaultdict(list)
        for entry in read(name + "_profile"):
            profiles[entry["case"]].append(entry)
        for row in rows:
            key = row["case"]
            entries = profiles[key]
            gate.check(key not in records, key + " duplicate test")
            indices = [int(e["index"]) for e in entries]
            gate.check(indices == [*range(int(row["launches"])), -1], key + " DV profile indices")
            gate.check(sum(int(e["cycles"]) for e in entries) == int(row["dv_cycles"]), key + " DV cycles")
            fields = ("cycles", "dot_cycles", "ahead_cycles", "captures")
            data = "".join(" ".join(e[f] for f in fields) + "\n" for e in entries)
            gate.check(hashlib.sha256(data.encode()).hexdigest() == hashes[key], key + " DV profile hash")
            records[key] = row
        gate.check(
            profiles.keys() == hashes.keys() == {r["case"] for r in rows}, name + " unexpected profile"
        )
    return records


def main(local):
    base = {r["name"]: r for r in read("espdl_results") if r["status"] == "PASS"}
    gate.check(len(base) == 31, "Expected the original 31 samples")
    for phase, groups in (("p0", {"p0": 5}), ("p1", {"p1": 6, "reduce": 12})):
        captures = check_phase(phase, groups)
        c = read("v2_opt_" + phase + "_c")
        gate.check(len(c) == 31 and {r["name"] for r in c} == base.keys(), "Missing historical samples")
        for r in c:
            key = r["name"]
            gate.check(base[key]["gold_sha256"] == r["gold_sha256"], key + " changed C output")
            if key in captures:
                gate.check(captures[key]["board_sha256"] == r["gold_sha256"], key + " changed board output")

    captures = check_phase("p2", {**MODELS, "p2": 37}, local)
    current = [r for r in read("v2_opt_results") if r["status"] == "PASS"]
    gate.check(len(current) == len({r["name"] for r in current}) == 33, "Expected 33 distinct graphs")
    gate.check(
        {r["name"] for r in current}
        == base.keys() | {c + "_coco_detect_yolo11n_320_s8_v1" for c in ("p4", "s3")},
        "Model inventory changed",
    )
    for r in current:
        key = r["name"]
        board = captures[key]
        for field in ("board_cycles", "dv_cycles", "read_words", "write_words", "bitstream_sha256"):
            gate.check(board[field] == r[field], f"{key} mismatched {field}")
        gate.check(board["board_sha256"] == r["gold_sha256"], key + " C/board mismatch")
        if key in base:
            for field in ("input_sha256", "source_sha256", "gold_sha256"):
                gate.check(r[field] == base[key][field], f"{key} changed {field}")
    print("PASS 5 P0 + 18 P1 + 70 P2 captures, including 13 expected error responses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="also require local P2 packets and UART reads")
    main(parser.parse_args().local)
