"""Inventory every native model under a pinned ESP-DL checkout's models/.

Run python -B -m tools.tinynpu.v2.espdl.inventory from the repository root.
The checkout is read only. Examples and operator test fixtures are excluded.
"""

import argparse
from collections import Counter
import csv
from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess

from .reader import load


ROOT = Path(__file__).resolve().parents[4]
UPSTREAM = ROOT / "work/espdl/upstream"
REPORT = ROOT / "evaluation/npu/v2/reports/espdl_inventory.csv"


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def inventory(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    revision = git("rev-parse", "HEAD")
    tracked = {}
    for entry in git("ls-tree", "-r", revision, "--", "models").splitlines():
        mode, name = entry.split("\t", 1)
        if name.endswith(".espdl"):
            tracked[name] = mode.split()[-1]
    local = {p.relative_to(root).as_posix() for p in (root / "models").rglob("*.espdl")}
    if not tracked or local != tracked.keys():
        raise ValueError(f"Incomplete models checkout, differing paths: {sorted(local ^ tracked.keys())}")
    for name, oid in sorted(tracked.items()):
        path = root / name
        data = path.read_bytes()
        if sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
            raise ValueError(f"Local model differs from commit {revision}: {name}")
        graph = load(path)
        available = set(graph.inputs) | set(graph.constants)
        for node in graph.nodes:
            missing = [s for s in node.inputs if s and s not in available]
            if missing:
                raise ValueError(f"{name} {node.name}: unresolved inputs {missing}")
            available.update(node.outputs)
        if not set(graph.outputs) <= available or not available <= graph.shapes.keys():
            raise ValueError(f"{name}: missing outputs or shape metadata")

        def describe(names):
            return _json(
                [
                    dict(name=t, dtype=graph.dtypes[t], shape=graph.shapes[t], exponents=graph.exponents[t])
                    for t in names
                ]
            )

        weights = [n.inputs[1] for n in graph.nodes if n.op in ("Conv", "Gemm")]
        yield dict(
            path=name,
            family=Path(name).parts[1],
            target=path.parent.name,
            model=path.stem,
            revision=revision,
            sha256=sha256(data).hexdigest(),
            bytes=len(data),
            container=graph.metadata["container"],
            ir_version=graph.metadata["ir_version"],
            nodes=len(graph.nodes),
            operators=_json(Counter(n.op for n in graph.nodes)),
            quantization=_json(Counter(n.attrs.get("quant_type", "unspecified") for n in graph.nodes)),
            conv_gemm=len(weights),
            per_channel_weights=sum(len(graph.exponents[t]) > 1 for t in weights),
            constants=len(graph.constants),
            constant_bytes=sum(t.nbytes for t in graph.constants.values()),
            inputs=describe(graph.inputs),
            outputs=describe(graph.outputs),
            test_inputs=len(graph.test_inputs),
            test_outputs=len(graph.test_outputs),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    rows = list(inventory(args.upstream))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Verified {len(rows)} ESP-DL files, {sum(r['bytes'] for r in rows)} bytes, {sum(r['nodes'] for r in rows)} nodes"
    )


if __name__ == "__main__":
    main()
