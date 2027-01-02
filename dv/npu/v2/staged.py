"""Build and verify the ESP-DL mixed-execution regression suites."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

from tools.tinynpu.v2.espdl import reader, segments, staged

from . import suite

ROOT = suite.ROOT
REPORTS = ROOT / "evaluation/npu/v2/reports"
GROUPS = {
    "y11": ("coco_detect", "coco_seg", "coco_pose"),
    "y26": ("yolo26",),
    "vision": ("ltdetrv2", "pp_ocr_v6"),
    "tdnn": ("speaker_verification",),
}
EXPECTED = {"y11": 8, "y26": 4, "vision": 5, "tdnn": 2}


def models(group, *, ab=False):
    if ab:
        # Keep the ordinal of skipped floating-point files in packet IDs.
        with (REPORTS / "v2_ab_scan.csv").open(newline="", encoding="utf-8") as f:
            entries = [row for row in csv.DictReader(f) if row["scope"] != "pure"]
        return [
            (i, r)
            for i, r in enumerate(entries)
            if r["scope"] == "host_assisted" and r["family"] in GROUPS[group]
        ]
    with (REPORTS / "v2_opt_results.csv").open(newline="") as f:
        entries = [row for row in csv.DictReader(f) if row["status"] == "unsupported"]
    subset = [(i, r) for i, r in enumerate(entries) if r["family"] in GROUPS[group]]
    if len(subset) != EXPECTED[group]:
        raise ValueError(f"Unexpected {group} model count")
    return subset


def packages(root, folder, policy):
    """Create a local 52-model directory, keeping the original pure packages intact."""
    from tools.tinynpu.v2.codegen import inspect_package

    with (REPORTS / "v2_opt_results.csv").open(newline="") as f:
        entries = list(csv.DictReader(f))
    inventory = {}
    for row in entries:
        if row["family"] == "doanet":
            continue
        source = root / row["path"]
        dest = folder / row["name"]
        if sha256(source.read_bytes()).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Model changed: {source}")
        if not dest.exists():
            staged.compile_file(source, dest, row["target"], example_root=root, policy=policy)
        if row["status"] == "PASS":
            info = inspect_package(dest)
            if (
                info["espdl"]["source_sha256"] != row["source_sha256"]
                or sha256((dest / "sample_0.gold").read_bytes()).hexdigest() != row["gold_sha256"]
            ):
                raise ValueError("Pure output changed: " + row["name"])
        else:
            info = staged.inspect_staged(dest)
            if info["source_sha256"] != row["source_sha256"] or info["policy"] != policy:
                raise ValueError("Staged package changed: " + row["name"])
        inventory[row["path"]] = {"folder": dest.name, "format": info["format"]}
        print(len(inventory), dest.name, info["format"], flush=True)
    if len(inventory) != 52:
        raise ValueError("Incomplete model inventory")
    (folder / "index.json").write_text(json.dumps(inventory, indent=2) + "\n")


def process(group, root, mode, tag, *, native_board=False):
    name = ("v2_ab_" if native_board else "v2_stage_") + group
    folder = suite.P1 / name
    folder.mkdir(parents=True, exist_ok=True)
    board = None
    if mode == "verify":
        suite.audit(name, tag=tag, verify_only=True)
        board = folder / ("board-npu_v2-" + suite.checked_name(tag))
    recorder = staged.Packets(folder, board)
    details = {}
    for i, row in models(group, ab=native_board):
        path = root / row["path"]
        if sha256(path.read_bytes()).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Model changed: {path}")
        g = reader.load(path)
        inputs = staged.feeds(path, g, root)
        if mode in ("compute", "wide", "native"):
            outputs, nodes = segments.execute(g, inputs, row["target"], policy=mode, check=True)
            info = {"inputs": staged.digest(inputs), "outputs": staged.digest(outputs), "nodes": nodes}
        else:
            info, outputs = staged.run_model(
                path,
                row["target"],
                inputs,
                g,
                recorder,
                "native_uart" if native_board else "uart",
                prefix=f"m{i:02d}",
            )
        print(mode, path.name, info.get("count"), len(outputs), flush=True)
        details[row["path"]] = info
    if mode not in ("compute", "wide", "native"):
        recorder.finish()
    file = folder / (mode + ".json" if mode in ("compute", "wide", "native") else "mixed.json")
    if mode == "verify":
        if details != json.loads(file.read_text()):
            raise ValueError("Host replay differs")
        (folder / "verified.json").write_text(
            json.dumps(
                {
                    "tag": tag,
                    "mixed_sha256": sha256(file.read_bytes()).hexdigest(),
                    "uart_sha256": sha256((board / "uart.log").read_bytes()).hexdigest(),
                    "simulation_sha256": sha256((folder / "simulated.json").read_bytes()).hexdigest(),
                },
                indent=2,
            )
            + "\n"
        )
    else:
        file.write_text(json.dumps(details, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "compute", "verify", "wide", "native", "packages"))
    p.add_argument("group", nargs="?", choices=tuple(GROUPS))
    p.add_argument("--out", type=Path, default=ROOT / "work/espdl/staged")
    p.add_argument("--policy", choices=("compute", "uart", "wide", "native"), default="compute")
    p.add_argument("--root", type=Path, default=ROOT / "work/espdl/upstream")
    p.add_argument("--tag", default="mix02")
    p.add_argument("--native-board", action="store_true", help="A+B mixed FPGA regression")
    a = p.parse_args()
    if a.mode == "packages":
        packages(a.root, a.out, a.policy)
    elif not a.group:
        p.error("a group is required for this mode")
    else:
        if a.native_board and a.mode not in ("prepare", "verify"):
            p.error("--native-board requires prepare or verify")
        process(a.group, a.root, a.mode, a.tag, native_board=a.native_board)


if __name__ == "__main__":
    main()
