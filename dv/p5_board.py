"""Stage P4/P5 SRAM tests after dv/run_p5.sh, then check raw captures.

Run python3 -B -m dv.p5_board --prepare [--photos] before the SDK board
commands, then drop --prepare to verify. See docs/npu_p5_ew_zh.md.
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
from dv.tn_model_vectors import A, BASE, C, DESC, LIST, P1_ROOT, packet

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


def vectors(folder, version):
    for c in cases():
        if version == "p4" and not c.name.endswith(("_base", "_native")):
            continue
        src = ROOT / ("p4" if version == "p4" else "vectors")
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


def detector(folder, version, photos):
    ref = next(c for c in json.loads((LEGACY / "plan.json").read_text())["cases"]
               if c["name"] == "ped035")
    heads = ref["heads"]
    params = SOURCE.with_suffix(".cmd.params")
    args = [str(h[key]) for h in heads for key in ("address", "bytes")]
    images = [("synthetic", SOURCE.with_suffix(".cmd.rgbx"))]
    if photos:
        images.extend((s, Path("work/ped") / (s + ".rgbx")) for s in PHOTOS)
    paths = [SOURCE, ROOT / ("p4" if version == "p4" else "ped") / "ped_base.cmd"]
    if version == "p5":
        paths.append(ROOT / "ped/ped_p5.cmd")
    rows = []
    for sample, file in images:
        if file.stat().st_size != 224 * 224 * 4:
            raise ValueError(file)
        # Independent scalar implementation of the original 128 commands.
        gold = subprocess.check_output(["work/tn_model_p5/ped_ref", SOURCE, params, *args, file])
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
    for version in ("p4", "p5"):
        for suite in ("ew", "ped"):
            folder = P1_ROOT / f"p5_{suite}_{version}"
            folder.mkdir(exist_ok=True)
            plan = (dict(cases=list(vectors(folder, version))) if suite == "ew"
                    else detector(folder, version, photos))
            plan["target"] = "p2_" + version
            (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
            print(f"{folder.name}: {len(plan['cases'])} programs")


def check_model(folder, plan, case, gold):
    """Check each detector/classifier input against the standalone C11 model."""
    def file(key):
        part = case.get(key, plan.get(key))
        return folder / part["file"] if part else "-"

    result = subprocess.run(["work/tn_model_p5/reference_runner", file("cmd"), file("params"),
                             file("params2"), file("image"), os.devnull],
                            env=dict(os.environ, TN_MODEL_STATS="1"), check=True, capture_output=True)
    heads = bytearray()
    for h in case["heads"]:
        start = h["address"] - BASE
        heads.extend(result.stdout[start:start + h["bytes"]])
    expected = [2, case["count"] - 1, case["read_words"], case["write_words"]]
    if heads != gold or list(map(int, result.stderr.split())) != expected:
        raise ValueError(f"{folder}/{case['name']}: C11 output or traffic mismatch")


def records(folder, version, repeat=1):
    """Cross-check the completed UART log against each saved capture and plan."""
    plan = json.loads((folder / "plan.json").read_text())
    board = folder / ("board-p2_" + version)
    log = (board / "uart.log").read_text().splitlines()
    variant = f"p2_{version}"
    fs = Path(f"fpga/{variant}/impl/pnr/tangnano20k_{variant}.fs")
    digest = hashlib.sha256(fs.read_bytes()).hexdigest().upper()
    fw = hashlib.sha256(Path("sdk/out/yolotest.frame").read_bytes()).hexdigest()
    if (f" SRAM {variant} BOOT=True" not in log[0]
            or f"fs_sha256={digest} repeat={repeat}" not in log
            or f"firmware_sha256={fw}" not in log or not log[-1].endswith("tick PASS")):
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
        if folder.name.startswith("p5_ped_") or folder.name == "p4_first":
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


def comparison(rows):
    """Compare P4, identical instructions on P5, and the P5 replacement."""
    runs = {(r["build"], r["case"]): r for r in rows if r["suite"].startswith("p5_")}
    for (version, name), ref in sorted(runs.items()):
        if version != "p4":
            continue
        if name.startswith(("ped035__", "ped_base__")):
            target = "ped_p5__" + name.split("__")[1]
        else:
            target = name.rsplit("_", 1)[0] + "_p5"
        same, cur = runs["p5", name], runs["p5", target]
        paths = [P1_ROOT / r["suite"] / (r["case"] + ".gold") for r in (ref, same, cur)]
        if (not paths[0].read_bytes() == paths[1].read_bytes() == paths[2].read_bytes()
                or any(ref[k] != same[k] for k in ("commands", "reads", "writes"))):
            raise ValueError(f"P4/P5 mismatch for {name}")
        yield dict(baseline=name, optimized=target, p4_ops=ref["commands"], p5_ops=cur["commands"],
                   p4_cycles=ref["cycles"], p5_legacy_cycles=same["cycles"], p5_cycles=cur["cycles"],
                   speedup=round(ref["cycles"] / cur["cycles"], 5),
                   delta_cycles_pct=round((cur["cycles"] / ref["cycles"] - 1) * 100, 5),
                   saved_B=4 * (ref["reads"] + ref["writes"] - cur["reads"] - cur["writes"]),
                   crc32=cur["crc32"])


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_plans(photos):
    """Reject reduced suites or a changed baseline before comparing builds."""
    samples = ("synthetic", *PHOTOS) if photos else ("synthetic",)
    all_vectors = {c.name for c in cases()}
    for suite in ("ew", "ped"):
        baseline = None
        for version in ("p4", "p5"):
            path = P1_ROOT / f"p5_{suite}_{version}" / "plan.json"
            plan = json.loads(path.read_text())
            actual = {r["name"]: r for r in plan["cases"]}
            if suite == "ew":
                names = {n for n in all_vectors if version == "p5" or n.endswith(("_base", "_native"))}
            else:
                graphs = ("ped035", "ped_base") if version == "p4" else ("ped035", "ped_base", "ped_p5")
                names = {f"{graph}__{sample}" for graph in graphs for sample in samples}
            if (set(actual) != names or len(actual) != len(plan["cases"])
                    or plan["target"] != "p2_" + version):
                raise ValueError(f"{path}: incorrect suite, check --photos and regenerate")
            if version == "p4":
                baseline = plan
            elif (plan.get("params") != baseline.get("params")
                  or any(actual[c["name"]] != c for c in baseline["cases"])):
                raise ValueError(f"{path}: P4/P5 uploads or DMA counts differ")


def check(vision, photos):
    check_plans(photos)
    OUT.mkdir(exist_ok=True)
    suites = [(LEGACY, "p5", 1)]
    if vision:
        suites.append((P1_ROOT / "p4_first", "p5", 2))
    for version in ("p4", "p5"):
        for suite in ("ew", "ped"):
            suites.append((P1_ROOT / f"p5_{suite}_{version}", version, 1))
    rows = [row for args in suites for row in records(*args)]
    if (sum(r["suite"] == LEGACY.name for r in rows) != 103
            or (vision and sum(r["suite"] == "p4_first" for r in rows) != 8)):
        raise ValueError("Incomplete legacy or vision tests")
    pairs = list(comparison(rows))
    write_csv("runs.csv", rows)
    write_csv("pairs.csv", pairs)
    with (OUT / "uart.txt").open("w") as stream:
        for folder, version, _ in suites:
            stream.write(f"== {folder.name} ==\n")
            stream.write((folder / f"board-p2_{version}/uart.log").read_text())
    for version in ("p4", "p5"):
        selected = [r for r in rows if r["build"] == version]
        print(f"PASS {version}: {len(selected)} runs, {sum(r['output_bytes'] for r in selected)} bytes")
    print(f"PASS {len(pairs)} comparisons, reports in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--photos", action="store_true", help="include three work/ped RGBX files")
    parser.add_argument("--vision", action="store_true", help="also check the two classifier trials")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.photos)
    else:
        check(args.vision, args.photos)
