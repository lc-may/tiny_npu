"""Convert the pinned ESP-DL inventory and stage independent board/DV suites."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

from tools.tinynpu.v2.codegen import inspect_package
from tools.tinynpu.v2.espdl import compiler, package, reader
from tools.tinynpu.v2.espdl.inputs import example
from . import suite

REPORTS = suite.ROOT / "evaluation/npu/v2/reports"
DEFAULT = suite.ROOT / "work/espdl"
GROUPS = {
    "q224": ["224"],
    "qsmall": ["hand_gesture_recognition", "human_face_detect", "pedestrian_detect", "person_reid"],
    "qocr": ["pp_ocr_v6"],
    "q416": ["416"],
    "q320": ["coco320"],
    "qlarge": ["human_face_recognition", "imagenet_cls"],
    "unsupported": [
        "coco_detect",
        "coco_pose",
        "coco_seg",
        "doanet",
        "ltdetrv2",
        "ocr_other",
        "speaker_verification",
        "yolo26",
    ],
}


def group(path):
    if path.stem == "coco_detect_yolo11n_320_s8_v1":
        return "coco320"
    if path.parts[-4] == "pp_ocr_v6" and path.stem != "pp_ocr_v6_rec_s8":
        return "ocr_other"
    if "224_224" in path.stem:
        return "224"
    if "416_416" in path.stem:
        return "416"
    return path.parts[-4]


def stage(base, folder, name, info):
    plan = json.loads((base / "plan.json").read_text())
    c = plan["cases"][0]
    item = dict(name=name, words=c["words"], count=c["count"], heads=c["heads"])
    for k in ("read_words", "write_words"):
        item[k] = info["espdl"][k]
    for k in suite.KEYS:
        part = c.get(k, plan.get(k))
        if part:
            suite.check_upload(part)
            item[k] = suite.packet(folder, name + "." + k, part["offset"], suite.contents(base, part))
    (folder / (name + ".gold")).write_bytes((base / "sample_0.gold").read_bytes())
    return item


def prepare(root, output, match, suite_name, check=False):
    with tempfile.TemporaryDirectory(prefix="espdl-check-") as scratch:
        return build(root, output, match, suite_name, Path(scratch) if check else None)


def build(root, output, match, suite_name, scratch):
    with (REPORTS / "espdl_inventory.csv").open(encoding="utf-8") as stream:
        inventory = list(csv.DictReader(stream))
    records = []
    cases = []
    source = suite.P1 / suite.checked_name(suite_name)
    folder = scratch / suite_name if scratch else source
    folder.mkdir(exist_ok=False, parents=True)
    for row in inventory:
        path = Path(row["path"])
        if match and group(path) not in match:
            continue
        p = root / path
        if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"wrong revision for {p}")
        g = reader.load(p)
        name = suite.checked_name(row["target"] + "_" + row["model"])
        record = dict(path=row["path"], name=name, suite=suite_name)
        records.append(record)
        try:
            m = compiler.lower(g, row["target"])
        except compiler.Unsupported as exc:
            record.update(status="unsupported", reason=str(exc))
            print("SKIP", name, str(exc)[:100], flush=True)
            continue
        feed, meta = example(p, g, root)
        base = (scratch or output) / name
        info = package.write(base, p, g, m, feed, meta, row["target"])
        if scratch and info != inspect_package(output / name):
            raise ValueError(f"regenerated manifest or packet hash changed for {name}")
        cases.append(stage(base, folder, name, info))
        record.update(status="C_PASS", reason="")
        print("C PASS", name, len(m.steps), len(m.cmd), flush=True)
    if not records:
        raise ValueError("no inventory matches")
    (folder / "plan.json").write_text(
        json.dumps(dict(target="tinynpu_v2", abi="0x544e0200", cases=cases), indent=2)
    )
    (folder / "conversion.json").write_text(json.dumps(records, indent=2))
    if scratch:
        for p in folder.iterdir():
            if p.read_bytes() != (source / p.name).read_bytes():
                raise ValueError(f"simulation input changed for {suite_name}/{p.name}")
    print(f"{suite_name}: {len(cases)}/{len(records)} passed C and NumPy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?")
    parser.add_argument("--all", action="store_true", help="prepare the pinned corpus in fresh suites")
    parser.add_argument(
        "--check",
        action="store_true",
        help="rebuild in temporary storage and verify existing packages and staged packets",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT / "upstream")
    parser.add_argument("--output", type=Path, default=DEFAULT / "packages")
    parser.add_argument("--group", nargs="+")
    args = parser.parse_args()
    if args.all:
        if args.suite or args.group:
            parser.error("use --all or a single suite")
        with (REPORTS / "espdl_inventory.csv").open(encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                if sum(group(Path(r["path"])) in match for match in GROUPS.values()) != 1:
                    parser.error("missing or duplicate group for " + r["path"])
        for suffix, groups in GROUPS.items():
            prepare(args.root, args.output, groups, "v2_ed_" + suffix, args.check)
    elif args.suite:
        prepare(args.root, args.output, args.group, args.suite, args.check)
    else:
        parser.error("specify --all or a new suite name")
