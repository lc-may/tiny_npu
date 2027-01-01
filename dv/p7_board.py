"""Stage paired P7 programs for the NPU SRAM loader and audit captures."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

from dv.p5_board import records, upload
from dv.tn_model_vectors import A, BASE, DESC, LIST, P1_ROOT, RUNNER, capture_dir

ROOT = Path("work/p7")
MODELS = ("resnet8", "vww", "mbv2", "lite0")
# Two passes on each of three photos. Short tests provide extra repeats.
REPEATS = {**dict.fromkeys(MODELS, 2), "kws": 3, "view": 1, "ew": 1, "windows": 1}


def specs(group):
    """Yield name, source command, output regions (None = final contiguous result)."""
    folder = {"ew": Path("work/compiler/elementwise"),
              "windows": Path("work/compiler/window_rewrite")}.get(group, ROOT / group)
    if group in MODELS:
        for row in csv.DictReader((ROOT / "models/stats.csv").read_text().splitlines()):
            if row["model"] != group:
                continue
            if row["variant"] == "all" and (group != "lite0" or row["sample"] != "FudanPed00001"):
                continue
            name = row["case"]
            yield name, ROOT / "models" / (name + ".cmd"), None
        if group == "resnet8":
            yield "resnet8__FudanPed00001__p6", Path("work/p6/resnet/resnet_p6.cmd"), None
    elif group == "view":
        plan = json.loads((folder / "plan.json").read_text())
        for case in plan["cases"]:
            yield case["name"], folder / case["cmd"]["file"], case["heads"]
    elif group in ("ew", "kws", "windows"):
        for path in sorted(folder.glob("*.cmd")):
            yield path.stem, path, None


def stage(group):
    dst = P1_ROOT / ("p7_" + group)
    dst.mkdir(parents=True, exist_ok=True)
    cases, banks, seen = [], {}, {}
    for name, cmd, heads in specs(group):
        data = cmd.read_bytes()
        n = len(data) // DESC.size
        params, bank2, image = [cmd.with_suffix(".cmd." + ext) for ext in ("params", "params2", "rgbx")]
        gold = cmd.with_suffix(".gold").read_bytes()
        if heads is None:
            heads = [dict(address=DESC.unpack(data[-64:])[3] & ~2047, bytes=len(gold), stride=0)]
        proc = subprocess.run([RUNNER, cmd, params if params.exists() else "-",
                               bank2 if bank2.exists() else "-", image, os.devnull],
                              env=dict(os.environ, TN_MODEL_STATS="1"), check=True, capture_output=True)
        status, index, rd, wr = map(int, proc.stderr.split())
        ref = b"".join(proc.stdout[h["address"]-BASE:h["address"]-BASE+h["bytes"]] for h in heads)
        if status != 2 or index != n-1 or ref != gold or not gold or len(data) != n*64:
            raise ValueError(f"{name}: stale C11 reference, output address or packet")
        if group != "windows" and "__" in name:
            prefix = name.rsplit("__", 1)[0]
            if seen.setdefault(prefix, gold) != gold:
                raise ValueError(f"{name}: candidate differs from control")
        (dst / (name + ".gold")).write_bytes(gold)
        item = dict(name=name, count=n, heads=heads, read_words=rd, write_words=wr,
                    cmd=upload(dst, name+".cmd", data, LIST),
                    image=upload(dst, name+".cmd.rgbx", image.read_bytes(), A))
        for key, path, addr in (("params", params, BASE), ("params2", bank2, 0x30630000)):
            payload = path.read_bytes() if path.exists() else b""
            # Transfer shared weights once. Classifier programs keep bank 2
            # reserved; don't reuse it across programs without that reservation.
            if payload and banks.get(key) != payload:
                item[key] = upload(dst, name+".cmd."+key, payload, addr)
            banks[key] = payload
        cases.append(item)
    if not cases or len(cases) != len({x["name"] for x in cases}):
        raise ValueError(f"{group}: missing cases or duplicate names")
    expected = dict(resnet8=7, vww=6, lite0=7, mbv2=6, kws=10, ew=59, view=24, windows=76)
    if len(cases) != expected[group]:
        raise ValueError(f"{group}: expected {expected[group]} cases")
    plan = dict(target="p2_p6", cases=cases)
    (dst / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"{dst}: {len(cases)} cases x {REPEATS[group]} trials")


def collect(groups, tag=None):
    out = ROOT / "board"
    out.mkdir(parents=True, exist_ok=True)
    rows, logs = [], []
    images = set()
    for group in groups:
        directory = P1_ROOT / ("p7_" + group)
        plan = json.loads((directory / "plan.json").read_text())
        board = capture_dir(directory, tag, archive="p2_p6")
        runs = list(records(directory, board, repeat=REPEATS[group]))
        log = (board / "uart.log").read_text()
        header = log.splitlines()
        images.add((header[1].split()[0], header[2]))
        if len(images) != 1:
            raise ValueError("Cannot combine captures from different bitstreams or firmware")
        if "CRC mismatch" in log:
            print(f"{group}: retry count {log.count('CRC mismatch')}")
        if len(runs) != len(plan["cases"]) * REPEATS[group] or not runs:
            raise ValueError(f"{group}: incomplete captures")
        programs = {c["name"]: c for c in plan["cases"]}
        for r in runs:
            case = programs[r["case"]]
            cmd = (directory / case["cmd"]["file"]).read_bytes()
            r.update(input_bytes=case["image"]["length"], input_crc32=f"{case['image']['crc']:08X}",
                     cmd_sha256=hashlib.sha256(cmd).hexdigest(), dma_bytes=4*(r["reads"]+r["writes"]),
                     npu_ms=round(r["cycles"]/54000, 6), submit_ms=round(r["cpu_ticks"]/27000, 6))
        rows.extend(runs)
        logs.extend([f"== p7_{group} ==\n", log])
        print(f"PASS {group}: {len(runs)} runs, {sum(r['output_bytes'] for r in runs)} output bytes")
    with (out / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "uart.txt").write_text("".join(logs))
    print(f"PASS {len(rows)} runs, {sum(r['output_bytes'] for r in rows)} bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--groups", nargs="+", choices=list(REPEATS), default=list(REPEATS))
    p.add_argument("--run-tag", help="SDK -RunTag for capture verification")
    args = p.parse_args()
    if args.run_tag is not None and args.prepare:
        p.error("--run-tag is only for verification")
    if args.prepare:
        for group in args.groups:
            stage(group)
    else:
        collect(args.groups, args.run_tag)
