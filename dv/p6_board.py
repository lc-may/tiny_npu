"""Stage window and fusion SRAM tests and verify the SDK's saved board captures.

Use python -B -m dv.p6_board --prepare [--kws] [--onnx DIR] after RTL simulation.
After yolo-board.ps1, drop --prepare and optionally include --legacy.
"""
import argparse
import csv
from hashlib import sha256
import json
import re
from pathlib import Path

from dv.p5_board import program, records, upload
from dv.tn_model_vectors import A, BASE, C, DESC, P1_ROOT, capture_dir, packet

ROOT = Path("work/p6")


def stage(folder, src, name, trace, gold, rhs=b""):
    path = src / (name + ".cmd")
    if path.with_suffix(".cmd.tensors").read_bytes() != trace or not trace.endswith(gold):
        raise ValueError(f"{path}: RTL trace differs from reference")
    dst = DESC.unpack(path.read_bytes()[-64:])[3]
    heads = [dict(address=dst & ~2047, bytes=len(gold), stride=0)]
    image = upload(folder, path.name + ".rgbx", path.with_suffix(".cmd.rgbx").read_bytes(), A)
    row = program(folder, name, path, image, heads, gold)
    params = path.with_suffix(".cmd.params").read_bytes()
    if params:
        row["params"] = upload(folder, path.name + ".params", params, BASE)
    if name.startswith("view_"):
        # Preserve guard bytes on both sides of the output channel range.
        if dst != C + 8 or rhs:
            raise ValueError(f"Expected a free C slot for {name}")
        row["rhs"] = upload(folder, path.name + ".guard", b"\xa5" * len(gold), C)
    elif rhs:
        row["rhs"] = upload(folder, path.name + ".rhs", rhs, C)
    return row


def save(folder, plan):
    plan["target"] = "p2_p6"
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"{folder.name}: {len(plan['cases'])} programs")


def stage_kws():
    src, dst = ROOT / "kws", P1_ROOT / "p6_kws"
    dst.mkdir(parents=True, exist_ok=True)
    plan = json.loads((src / "plan.json").read_text())
    if len(plan["cases"]) != 5:
        raise ValueError("Expected five KWS samples")
    for item in [plan, *plan["cases"]]:
        for key in ("params", "params2", "cmd", "rhs", "image"):
            if key in item:
                part = item[key]
                filename = part["file"]
                if Path(filename).name != filename or packet(src, filename, part["offset"]) != part:
                    raise ValueError(f"Invalid KWS packet: {filename}")
                (dst / filename).write_bytes((src / filename).read_bytes())
    for case in plan["cases"]:
        filename = case["name"] + ".gold"
        gold = (src / filename).read_bytes()
        if len(gold) != sum(h["bytes"] for h in case["heads"]):
            raise ValueError(f"Invalid KWS output length: {filename}")
        (dst / filename).write_bytes(gold)
    save(dst, plan)


def onnx_inputs(src):
    for i, item in enumerate(csv.DictReader((src / "conv_grid.csv").read_text().splitlines())):
        if item["case"] != f"grid_{i:02d}.cmd":
            raise ValueError("Unexpected ONNX case order")
        name = "_".join(("grid", item["kind"].lower(), item["kernel"], item["pad"].lower(),
                         "s" + item["stride"].replace("x", ""), "d" + item["dilation"]))
        yield name, src / item["case"]
    for kind in ("dense", "dw"):
        for mode in ("split", "scheduled"):
            yield kind + "_7x7_" + mode, src / (kind + "_" + mode) / "sample_0000.cmd"


def stage_onnx(src):
    """Stage the actual compiler output, including its seven fixed-window choices."""
    temp, dst = ROOT / "compiled", P1_ROOT / "p6_onnx"
    temp.mkdir(parents=True, exist_ok=True)
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path in onnx_inputs(src):
        gold = path.with_suffix(".gold").read_bytes()
        trace = gold if name.startswith("grid_") else path.with_suffix(".reference.tensors").read_bytes()
        for suffix in ("", ".params", ".rgbx", ".stats", ".tensors"):
            (temp / (name + ".cmd" + suffix)).write_bytes(path.with_suffix(".cmd" + suffix).read_bytes())
        rows.append(stage(dst, temp, name, trace, gold))
    for kind in ("dense", "dw"):
        a, b = (dst / (kind + "_7x7_" + mode + ".gold") for mode in ("split", "scheduled"))
        if a.read_bytes() != b.read_bytes():
            raise ValueError(f"7x7 scheduling changed {kind} result")
    save(dst, dict(cases=rows))


def prepare(kws):
    from dv.p6_vectors import cases

    folder = P1_ROOT / "p6_p6"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    src = ROOT / "vectors"
    for case in cases():
        for path, data in case.inputs():
            if (src / path.name).read_bytes() != data:
                raise ValueError(f"Stale inputs: {src / path.name}")
        rows.append(stage(folder, src, case.name, b"".join(case.trace), case.trace[-1], case.rhs))
    src = ROOT / "resnet"
    for name in ("resnet_base", "resnet_p6"):
        rows.append(stage(folder, src, name, (src / (name + ".reference.tensors")).read_bytes(),
                          (src / (name + ".gold")).read_bytes()))
    save(folder, dict(cases=rows))
    check_plans()
    if kws:
        stage_kws()


def check_plans():
    folder = P1_ROOT / "p6_p6"
    plan = json.loads((folder / "plan.json").read_text())
    cases = {c["name"]: c for c in plan["cases"]}
    controls = [name for name in cases if name.endswith("_base")]
    if (len(cases) != 152 or len(plan["cases"]) != 152 or len(controls) != 26
            or plan["target"] != "p2_p6"):
        raise ValueError(f"Incomplete or incorrect suite: {folder}")
    for name in controls:
        target = name[:-5] + "_p6"
        if target not in cases:
            raise ValueError(f"Missing P6 replacement for {name}")
        for key in ("image", "rhs"):
            if any(cases[name].get(key, {}).get(field) != cases[target].get(key, {}).get(field)
                   for field in ("offset", "length", "crc")):
                raise ValueError(f"Different {key} for {name} and {target}")
        if (folder / (name + ".gold")).read_bytes() != (folder / (target + ".gold")).read_bytes():
            raise ValueError(f"Reference output mismatch: {name}, {target}")


def resource_summary(variant):
    """Extract post-route SoC usage for the bitstream checked by records()."""
    name = "tangnano20k_" + variant
    folder = Path("fpga") / variant / "impl/pnr"
    usage = (folder / (name + ".rpt.txt")).read_text()
    paths = (folder / (name + ".timing_paths")).read_text()
    html = (folder / (name + "_tr_content.html")).read_text()
    timing = " ".join(re.sub(r"<[^>]*>", " ", html).split())

    def field(pattern, source):
        match = re.search(pattern, source, re.M)
        if not match:
            raise ValueError(f"Missing {pattern} in {name} reports")
        return match[1]

    result = {"build": "p6"}
    for unit in ("Logic", "Register", "CLS", "BSRAM", "--SSRAM(RAM16)", "DSP"):
        label = "SSRAM" if unit.startswith("--") else unit
        result[label] = field(r"^\s*" + re.escape(unit) + r"\s*\|\s*([0-9.]+)", usage)
    for unit in ("LUT", "ALU"):
        result[unit] = field(r"^\s*--LUT,ALU,ROM16.*?([0-9]+) " + unit, usage)
    for clock, label in (("CLKOUT", "npu"), ("CLKOUTD", "cpu")):
        result[label + "_fmax_mhz"] = field(clock + r"\.default_gen_clk \S+ ([0-9.]+)\(MHz\)", timing)
    for kind in ("SETUP", "HOLD"):
        values = re.findall(r"^" + kind + r"\s+(-?[0-9.]+)", paths, re.M)
        result[kind.lower() + "_ns"] = min(map(float, values))
    result["fs_sha256"] = sha256((folder / (name + ".fs")).read_bytes()).hexdigest()
    return result


def comparison(rows):
    """Compare original and optimized programs on one bitstream."""
    runs = {r["case"]: r for r in rows if r["suite"] == "p6_p6"}
    for name, ref in sorted(runs.items()):
        if not name.endswith("_base"):
            continue
        target = name[:-5] + "_p6"
        cur = runs[target]
        yield dict(baseline=name, optimized=target, base_ops=ref["commands"], optimized_ops=cur["commands"],
                   base_cycles=ref["cycles"], optimized_cycles=cur["cycles"],
                   speedup=round(ref["cycles"] / cur["cycles"], 5),
                   delta_cycles_pct=round((cur["cycles"] / ref["cycles"] - 1) * 100, 5),
                   saved_B=4 * (ref["reads"] + ref["writes"] - cur["reads"] - cur["writes"]),
                   crc32=cur["crc32"])


def check(kws, legacy, onnx, tag=None):
    check_plans()
    suites = [("p6_p6", 152)]
    if kws:
        suites.append(("p6_kws", 5))
    if legacy:
        suites.append(("tn_model_p6", 103))
    if onnx:
        items = list(onnx_inputs(onnx))
        if len(items) != 52:
            raise ValueError("Expected ONNX grid and two residual pairs")
        for name, path in items:
            for suffix in (".cmd", ".cmd.params", ".cmd.rgbx", ".gold"):
                if path.with_suffix(suffix).read_bytes() != (P1_ROOT / "p6_onnx" / (name + suffix)).read_bytes():
                    raise ValueError(f"ONNX package differs from the staged board test: {name}{suffix}")
        suites.append(("p6_onnx", 52))
    rows, logs = [], []
    variants = set()
    for name, count in suites:
        folder = P1_ROOT / name
        board = capture_dir(folder, tag, archive="p2_p6")
        variants.add("p2_p6" if board.name == "board-p2_p6" else "npu")
        selected = list(records(folder, board))
        if len(selected) != count or len({r["case"] for r in selected}) != count:
            raise ValueError(f"Incomplete {name} run")
        rows.extend(selected)
        logs.extend([f"== {name} ==\n", (board / "uart.log").read_text()])
        print(f"PASS {name}: {count} runs, {sum(r['output_bytes'] for r in selected)} bytes")
    pairs = list(comparison(rows))
    out = ROOT / "board"
    out.mkdir(exist_ok=True)
    if len(variants) != 1:
        raise ValueError("Cannot combine current and archived bitstreams")
    resources = [resource_summary(variants.pop())]
    for filename, values in (("runs.csv", rows), ("pairs.csv", pairs), ("resources.csv", resources)):
        with (out / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=values[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    (out / "uart.txt").write_text("".join(logs))
    print(f"PASS {len(pairs)} comparisons, reports in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="stage the matched SDK board suites")
    parser.add_argument("--kws", action="store_true", help="include the five keyword spotting samples")
    parser.add_argument("--legacy", action="store_true", help="also check the original 103-case tn_model_p6 captures")
    parser.add_argument("--onnx", type=Path, help="include the conv_window_selftest grid directory after RTL replay")
    parser.add_argument("--run-tag", help="SDK -RunTag for capture verification")
    args = parser.parse_args()
    if args.run_tag is not None and args.prepare:
        parser.error("--run-tag is only for verification")
    if args.prepare:
        prepare(args.kws)
        if args.onnx:
            stage_onnx(args.onnx)
    else:
        check(args.kws, args.legacy, args.onnx, args.run_tag)
