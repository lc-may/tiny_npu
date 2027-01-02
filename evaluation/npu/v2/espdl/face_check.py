"""Compare four standalone center crops per face feature export, without matching identities.

Run python -B -m evaluation.npu.v2.espdl.face_check [--check] from the repository root.
The C model runs the same device descriptors as the pinned A+B board test.
"""

import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.tinynpu.v2.cmodel.replay import replay
from tools.tinynpu.v2.espdl import inputs, load, reference
from tools.tinynpu.v2.espdl.compiler import lower
from tools.tinynpu.v2.espdl.package import describe, unpack_outputs
from tools.tinynpu.v2.isa import decode
from .public import COMMIT, REPORT, ROOT, require


def compare(upstream, row):
    path = upstream / row["path"]
    require(row["revision"] == COMMIT and row["status"] == "PASS", "Expected a verified board record")
    require(sha256(path.read_bytes()).hexdigest() == row["source_sha256"], "Model source changed")
    graph = load(path)
    program = lower(graph, row["target"])
    desc = sha256(decode(program.cmd)).hexdigest()
    require(desc == row["descriptor_sha256"], "Commands changed since board verification")
    layout = describe(graph, program)
    (key,) = graph.outputs
    for filename in ("bill1.jpg", "bill2.jpg", "musk1.jpg", "musk2.jpg"):
        # Use the same standalone preprocessing as the board comparison.
        sample = "human_face_recognition/faces/" + filename
        with patch.dict(inputs.SAMPLES, {"human_face_recognition": sample}):
            x, meta = inputs.example(path, graph, upstream)
        _, heads, _ = replay(program, program.image(x))
        raw = b"".join(heads)
        if meta["source"] == row["input_source"]:
            require(meta["input_sha256"] == row["input_sha256"], "Board input mismatch")
            require(sha256(raw).hexdigest() == row["board_sha256"], "Board output mismatch")
        tiny = unpack_outputs(layout, raw)[key].ravel().astype(np.float64)
        expected = reference.run(graph, {graph.inputs[0]: x}, row["target"])[key].ravel().astype(np.float64)
        require(tiny.shape == expected.shape == (512,), "Expected two 512-element vectors")
        norm = np.linalg.norm(tiny) * np.linalg.norm(expected)
        require(norm > 0, "Undefined cosine for a zero embedding")
        diff = np.abs(tiny - expected)
        yield dict(
            name=row["name"],
            sample=filename,
            input_sha256=meta["input_sha256"],
            elements=tiny.size,
            different=np.count_nonzero(diff),
            max_abs=int(diff.max()),
            mae=f"{diff.mean():.8f}",
            cosine=f"{tiny @ expected / norm:.8f}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--upstream", type=Path, default=ROOT / "work/espdl/upstream")
    args = parser.parse_args()
    with REPORT.with_name("v2_ab_pure_models.csv").open(encoding="utf-8") as stream:
        models = [r for r in csv.DictReader(stream) if r["family"] == "human_face_recognition"]
    require(len(models) == 4, "Expected four board-tested exports")
    rows = [result for row in models for result in compare(args.upstream, row)]
    buf = StringIO()
    table = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    report = REPORT.with_name("v2_face_feature_check.csv")
    if args.check:
        require(report.read_text(encoding="utf-8") == buf.getvalue(), "Face feature comparison changed")
    else:
        report.write_text(buf.getvalue(), encoding="utf-8", newline="")
    print(f"{len(rows)} C and ESP rounding comparisons, {len(models)} board samples checked")


if __name__ == "__main__":
    main()
