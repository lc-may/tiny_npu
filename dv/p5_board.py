"""Stage EW and channel-view SRAM tests after dv/run_p5.sh, then check raw captures.

Run python3 -B -m dv.p5_board --prepare [--photos] before the SDK board
commands, then drop --prepare to verify.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from zlib import crc32

from dv.p5_compare import ROOT, counters
from dv.p5_ped import SOURCE
from dv.p5_vectors import cases
from dv.tn_model_vectors import A, BASE, C, DESC, LIST, P1_ROOT, capture_dir, packet

PHOTOS = ("FudanPed00001", "FudanPed00006", "PennPed00002")
LEGACY = SOURCE.parent
OUT = ROOT / "board"


def upload(folder, name, data, addr):
    (folder / name).write_bytes(data)
    return packet(folder, name, addr - BASE)


def program(folder, name, path, image, heads, gold):
    count, _, rd, wr = counters(path)
    if sum(h["bytes"] for h in heads) != len(gold):
        raise ValueError(f"Invalid output length for {name}")
    (folder / (name + ".gold")).write_bytes(gold)
    return dict(name=name, count=count, heads=heads, image=image,
                cmd=upload(folder, path.name, path.read_bytes(), LIST),
                read_words=rd // 4, write_words=wr // 4)


def vectors(folder):
    for c in cases():
        src = ROOT / "vectors"
        path = src / (c.name + ".cmd")
        for file, data in c.inputs():
            if (src / file.name).read_bytes() != data:
                raise ValueError(f"Regenerate {src / file.name}")
        if path.with_suffix(".cmd.tensors").read_bytes() != b"".join(c.trace):
            raise ValueError(f"RTL trace mismatch for {c.name}")
        gold = c.trace[-1]
        dst = DESC.unpack(c.program[-64:])[3] & ~2047
        heads = [dict(address=dst, bytes=len(gold), stride=0)]
        image = upload(folder, path.name + ".rgbx", c.x, A)
        row = program(folder, c.name, path, image, heads, gold)
        if c.params:
            row["params"] = upload(folder, path.name + ".params", c.params, BASE)
        if c.name.startswith("view_"):
            # Initialize the entire parent, then check guard channels too.
            if dst != C or c.rhs:
                raise ValueError("Expected a free C slot for the guard pattern")
            row["rhs"] = upload(folder, path.name + ".guard", b"\xa5" * len(gold), C)
        elif c.rhs:
            row["rhs"] = upload(folder, path.name + ".rhs", c.rhs, C)
        yield row


def detector(folder, photos):
    ref = next(c for c in json.loads((LEGACY / "plan.json").read_text())["cases"]
               if c["name"] == "ped035")
    heads = ref["heads"]
    params = SOURCE.with_suffix(".cmd.params")
    args = [str(h[key]) for h in heads for key in ("address", "bytes")]
    images = [("synthetic", SOURCE.with_suffix(".cmd.rgbx"))]
    if photos:
        images.extend((s, Path("work/ped") / (s + ".rgbx")) for s in PHOTOS)
    paths = [SOURCE, ROOT / "ped/ped_base.cmd", ROOT / "ped/ped_p5.cmd"]
    rows = []
    for sample, file in images:
        if file.stat().st_size != 224 * 224 * 4:
            raise ValueError(file)
        # Independent scalar implementation of the original 128 commands.
        gold = subprocess.check_output(["work/tn_model_p6/ped_ref", SOURCE, params, *args, file])
        if sample == "synthetic" and gold != (LEGACY / "ped035.gold").read_bytes():
            raise ValueError("Detector scalar/C11 mismatch")
        image = upload(folder, sample + ".rgbx", file.read_bytes(), A)
        for path in paths:
            if path.with_suffix(".cmd.params").read_bytes() != params.read_bytes():
                raise ValueError(f"Different weights for {path}")
            name = path.stem + "__" + sample
            rows.append(program(folder, name, path, image, heads, gold))
    return dict(cases=rows, params=upload(folder, params.name, params.read_bytes(), BASE))


def prepare(photos):
    for suite in ("ew", "ped"):
        folder = P1_ROOT / f"p5_{suite}_p5"
        folder.mkdir(exist_ok=True)
        plan = dict(cases=list(vectors(folder))) if suite == "ew" else detector(folder, photos)
        plan["target"] = "p2_p6"
        (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(f"{folder.name}: {len(plan['cases'])} programs")


def check_model(folder, plan, case, gold):
    """Check each detector input against the standalone C11 model."""
    def file(key):
        part = case.get(key, plan.get(key))
        return folder / part["file"] if part else "-"

    result = subprocess.run(["work/tn_model_p6/reference_runner", file("cmd"), file("params"),
                             file("params2"), file("image"), os.devnull],
                            env=dict(os.environ, TN_MODEL_STATS="1"), check=True, capture_output=True)
    heads = bytearray()
    for h in case["heads"]:
        start = h["address"] - BASE
        heads.extend(result.stdout[start:start + h["bytes"]])
    expected = [2, case["count"] - 1, case["read_words"], case["write_words"]]
    if heads != gold or list(map(int, result.stderr.split())) != expected:
        raise ValueError(f"{folder}/{case['name']}: C11 output or traffic mismatch")


def records(folder, board, repeat=1):
    """Cross-check the completed UART log against each saved capture and plan."""
    plan = json.loads((folder / "plan.json").read_text())
    log = (board / "uart.log").read_text().splitlines()
    if board.name in ("board-p2_p5", "board-p2_p6"):
        # Only accept an old firmware hash when the *whole suite*, including
        # both hashes, is identical to the archived UART transcript.
        variant = board.name.removeprefix("board-")
        version = variant.removeprefix("p2_")
        report = "p5_ew" if version == "p5" else "p7" if folder.name.startswith("p7_") else "p6"
        archive = Path("evaluation/npu/reports") / f"npu_{report}_board_uart.txt"
        marker = f"== {folder.name} ==\n"
        text = archive.read_text()
        expected = text.partition(marker)[2].partition("== ")[0].splitlines()
        if text.count(marker) != 1 or len(expected) < 4 or expected != log:
            raise ValueError(f"{board}: capture does not match {archive}")
        fw = expected[2].removeprefix("firmware_sha256=")
    else:
        variant, version = "npu", "p6"
        fw = hashlib.sha256(Path("sdk/out/yolotest.frame").read_bytes()).hexdigest()
    fs = Path(f"fpga/{variant}/impl/pnr/tangnano20k_{variant}.fs")
    digest = hashlib.sha256(fs.read_bytes()).hexdigest().upper()
    if (len(log) < 4 or not log[0].endswith(f" SRAM {variant} BOOT=True")
            or log[1] != f"fs_sha256={digest} repeat={repeat}"
            or log[2] != f"firmware_sha256={fw}" or not log[-1].endswith("tick PASS")):
        raise ValueError(f"{board}: incomplete log or different hardware/firmware")
    uploads, chunks = [], []

    def check_packet(part):
        if packet(folder, part["file"], part["offset"]) != part:
            raise ValueError(f"Stale upload: {part['file']}")
        uploads.append(f"W {part['file']} addr=0x{BASE + part['offset']:08X} "
                       f"bytes={part['length']} crc={part['crc']:08X} PASS")

    if "params" in plan:
        check_packet(plan["params"])
    for case in plan["cases"]:
        name = case["name"]
        for key in ("params", "params2", "rhs"):
            if key in case:
                check_packet(case[key])
        gold = (folder / (name + ".gold")).read_bytes()
        if folder.name.startswith("p5_ped_"):
            check_model(folder, plan, case, gold)
        n = case["count"]
        for trial in range(1, repeat + 1):
            check_packet(case["image"])
            check_packet(case["cmd"])
            tag = name + "-npu" + (f"-r{trial}" if trial > 1 else "")
            stats = json.loads((board / (tag + ".json")).read_text())
            expected = dict(rc=0, status=2, index=n - 1, hz=54000000,
                            reads=case["read_words"], writes=case["write_words"])
            line = tag + " " + " ".join(f"{k}={v}" for k, v in stats.items())
            if (not expected.items() <= stats.items() or line not in log
                    or stats["cycles"] != stats["fetch"] + stats["exec"] + n
                    or (board / (tag + ".raw")).read_bytes() != gold
                    or log.count(f"{tag} matched={len(gold)} bytes PASS") != 1):
                raise ValueError(f"{board}: bad output or counters for {tag}")
            pos = 0
            for h in case["heads"]:
                for offset in range(0, h["bytes"], 2048):
                    size = min(2048, h["bytes"] - offset)
                    crc = crc32(gold[pos:pos + size])
                    chunks.append(f"head stride={h['stride']} bytes={size} crc={crc:08X}")
                    pos += size
            yield dict(suite=folder.name, build=version, case=name, trial=trial, commands=n,
                       output_bytes=len(gold), crc32=f"{crc32(gold):08X}",
                       **{k: stats[k] for k in ("cycles", "fetch", "exec", "reads", "writes", "hz", "cpu_ticks")},
                       result="PASS")
    if uploads != [s for s in log if s.startswith("W ") and s.endswith(" PASS")]:
        raise ValueError(f"{board}: unexpected uploads")
    if chunks != [s for s in log if s.startswith("head ")]:
        raise ValueError(f"{board}: readback CRC mismatch")


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(photos, tag=None):
    samples = ("synthetic", *PHOTOS) if photos else ("synthetic",)
    expected = {"ew": {c.name for c in cases()},
                "ped": {f"{graph}__{sample}" for graph in ("ped035", "ped_base", "ped_p5")
                        for sample in samples}}
    rows, logs = [], []
    for suite, names in expected.items():
        folder = P1_ROOT / f"p5_{suite}_p5"
        board = capture_dir(folder, tag, archive="p2_p5")
        runs = list(records(folder, board))
        if len(runs) != len(names) or {r["case"] for r in runs} != names:
            raise ValueError(f"{folder}: incomplete suite, check --photos")
        rows.extend(runs)
        logs.extend([f"== {folder.name} ==\n", (board / "uart.log").read_text()])
    if len({r["build"] for r in rows}) != 1:
        raise ValueError("Cannot combine current and archived hardware runs")
    OUT.mkdir(exist_ok=True)
    write_csv("runs.csv", rows)
    (OUT / "uart.txt").write_text("".join(logs))
    print(f"PASS {len(rows)} runs, {sum(r['output_bytes'] for r in rows)} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--photos", action="store_true", help="include three work/ped RGBX files")
    parser.add_argument("--run-tag", help="SDK -RunTag for capture verification")
    args = parser.parse_args()
    if args.run_tag is not None and args.prepare:
        parser.error("--run-tag is only for verification")
    if args.prepare:
        prepare(args.photos)
    else:
        check(args.photos, args.run_tag)
