"""Recompile pinned ESP-DL samples and stage a selected subset for BL4 and board."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

from . import espdl
from .espdl import DEFAULT, REPORTS, compiler, example, package, reader, stage, suite


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(name, selected, root, all_models, scratch=None):
    name = suite.checked_name(name)
    if not name.startswith("v2_") or not selected or len(selected) != len(set(selected)):
        raise ValueError("Expected a v2_* suite and distinct input packages")
    output = (scratch or suite.ROOT) / "work/opt" / name
    dest = scratch / name if scratch else suite.P1 / name
    dest.mkdir(parents=True, exist_ok=False)
    with (REPORTS / "espdl_results.csv").open(encoding="utf-8") as f:
        rows = {r["name"]: r for r in csv.DictReader(f) if r["status"] == "PASS"}
    if set(selected) - rows.keys():
        raise ValueError(set(selected) - rows.keys())
    cases = []
    records = []
    for key in dict.fromkeys([*selected, *(rows if all_models else [])]):
        r = rows[key]
        p = root / r["path"]
        if digest(p.read_bytes()) != r["source_sha256"]:
            raise ValueError(f"model changed: {key}")
        g = reader.load(p)
        program = compiler.lower(g, r["target"])
        feed, meta = example(p, g, root)
        base = output / key
        info = package.write(base, p, g, program, feed, meta, r["target"])
        if scratch and info != espdl.inspect_package(suite.ROOT / "work/opt" / name / key):
            raise ValueError(f"regenerated manifest or packet changed: {key}")
        e = info["espdl"]
        gold = digest((base / "sample_0.gold").read_bytes())
        if gold != r["gold_sha256"] or e["input_sha256"] != r["input_sha256"]:
            raise ValueError(f"input or final head changed: {key}")
        if key in selected:
            cases.append(stage(base, dest, key, info))
        rec = dict(
            name=key,
            launches=len(program.steps),
            command_bytes=len(program.cmd),
            reads=e["read_words"],
            writes=e["write_words"],
            compared=e["compared_steps"],
            gold_sha256=gold,
            cmd_sha256=digest(program.cmd),
        )
        records.append(rec)
        print("PASS C+NumPy", key, rec["launches"], rec["reads"], rec["writes"], flush=True)
        if key == selected[-1]:
            plan = dict(target="tinynpu_v2", abi="0x544e0200", cases=cases)
            (dest / "plan.json").write_text(json.dumps(plan, indent=2))
    filename = f"{name}_c.csv"
    with ((scratch or REPORTS) / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    if scratch:
        for path in dest.iterdir():
            if path.read_bytes() != (suite.P1 / name / path.name).read_bytes():
                raise ValueError(f"staged input changed: {path.name}")
        if (scratch / filename).read_text() != (REPORTS / filename).read_text():
            raise ValueError(f"C results changed: {filename}")


def prepare_p2(root, check):
    """Keep old sample captures intact while generating the six P2 groups."""
    with (REPORTS / "espdl_results.csv").open(encoding="utf-8") as f:
        baseline = [r for r in csv.DictReader(f) if r["status"] == "PASS"]
    if len(baseline) != 31:
        raise ValueError("Expected the 31-model baseline")
    for group in ("qsmall", "q224", "q416", "qocr", "qlarge"):
        selected = [r["name"] for r in baseline if r["suite"] == "v2_ed_" + group]
        with tempfile.TemporaryDirectory() as tmp:
            prepare("v2_opt_" + group, selected, root, False, Path(tmp) if check else None)
    for suffix, group in (("320", "q320"), ("unsupported", "unsupported")):
        espdl.prepare(root, DEFAULT / "packages", espdl.GROUPS[group], "v2_opt_" + suffix, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?")
    parser.add_argument("models", nargs="*")
    parser.add_argument("--all", action="store_true", help="run the other samples through C and NumPy too")
    parser.add_argument(
        "--p2", action="store_true", help="compile the 55-package inventory in separate groups"
    )
    parser.add_argument("--check", action="store_true", help="compare regenerated P2 packets without writing")
    parser.add_argument("--root", type=Path, default=DEFAULT / "upstream")
    args = parser.parse_args()
    if args.p2 and not (args.name or args.models or args.all):
        prepare_p2(args.root, args.check)
    elif args.name and args.models and not (args.p2 or args.check):
        prepare(args.name, args.models, args.root, args.all)
    else:
        parser.error("use --p2 [--check] or a suite name and model names [--all]")
