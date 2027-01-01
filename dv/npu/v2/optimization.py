"""Recompile pinned ESP-DL samples and stage a selected subset for BL4 and board."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .espdl import DEFAULT, REPORTS, compiler, example, package, reader, stage, suite


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(name, selected, root, all_models):
    output = suite.ROOT / "work/opt" / suite.checked_name(name)
    dest = suite.P1 / name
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
    with (REPORTS / f"{name}_c.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("models", nargs="+")
    parser.add_argument("--all", action="store_true", help="run the other samples through C and NumPy too")
    parser.add_argument("--root", type=Path, default=DEFAULT / "upstream")
    args = parser.parse_args()
    prepare(args.name, args.models, args.root, args.all)
