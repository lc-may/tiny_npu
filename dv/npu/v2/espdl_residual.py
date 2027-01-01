"""Rebuild 19 pairs of PW / PW-residual BL4 probes from real ESP-DL inputs.

    OPENBLAS_NUM_THREADS=1 python -B -m dv.npu.v2.espdl_residual --sim /path/to/sim

Use the Verilator executable built by dv/npu/v2/run.sh with TN_DOT_PROFILE.
This standalone microbenchmark loads its RHS at B and runs in simulation
only. Without --sim it emits the same fixtures for an external simulator.
No archived model traces or pre-optimized packages are required.
"""

import argparse
from collections import Counter
import csv
from dataclasses import replace
from pathlib import Path
import subprocess

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.espdl import load, reference
from tools.tinynpu.v2.espdl.compiler import Compiler, physical
from tools.tinynpu.v2.espdl.inputs import example
from tools.tinynpu.v2.isa import encode
from dv.npu.v2.suite import ROOT


def models(root):
    for family in ("hand_gesture_recognition", "human_face_recognition", "imagenet_cls", "pp_ocr_v6"):
        for path in sorted((root / "models" / family / "models/p4").glob("*.espdl")):
            if family != "pp_ocr_v6" or path.stem == "pp_ocr_v6_rec_s8":
                yield path


def prepare_pairs(graph):
    """Compile unoptimized adjacent linear PW and equal-scale Add nodes."""
    uses = Counter(t for n in graph.nodes for t in n.inputs)
    uses.update(graph.outputs)
    for conv, join in zip(graph.nodes, graph.nodes[1:]):
        mid = conv.outputs[0]
        if conv.op != "Conv" or join.op != "Add" or mid not in join.inputs or uses[mid] != 1:
            continue
        skip = join.inputs[1 - join.inputs.index(mid)]
        if skip in graph.constants:
            continue
        compiler = Compiler(graph, "p4")
        for tensor in (conv.inputs[0], skip):
            compiler.shapes[tensor] = physical(graph.shapes[tensor])
        compiler.node(conv)
        compiler.node(join)
        if len(compiler.steps) != 2:
            continue
        pw, add = compiler.steps
        if (
            pw.op != abi.PW
            or pw.flags
            or add.op != abi.ADD
            or add.scales != (1, 0, 1, 0)
            or pw.shape != add.shape
        ):
            continue
        # Both scales are one. The projection becomes the implicit left term.
        fused = replace(pw, y=add.y, rhs=skip, flags=abi.F_ADD, scales=add.scales)
        yield compiler, pw, add, fused


def emit_pair(dst, tensors, compiler, pw, add, fused):
    h, w, ci = compiler.shapes[pw.x]
    co = pw.shape[-1]
    stem = f"{h}_{w}_{ci}_{co}"
    x = tensors[pw.x].tobytes()
    skip = tensors[fused.rhs].tobytes()
    gold = tensors[fused.y].tobytes()
    if len(x) != h * w * ci or len(skip) != h * w * co or len(gold) != len(skip) or pw.x == fused.rhs:
        raise ValueError(f"Unexpected activation layout at {pw.y}")
    for flavor, steps in (("base", [pw, add]), ("fused", [fused])):
        name = stem + "_" + flavor
        dst_addr = abi.C if flavor == "fused" else (abi.SCRATCH if len(gold) <= abi.SCRATCH_BYTES else abi.A)
        addresses = {pw.x: abi.A, fused.rhs: abi.B, pw.y: abi.C, add.y: dst_addr}
        cmd = encode(b"".join(s.pack(addresses, compiler.shapes) for s in steps))
        chunks = ((abi.BASE, compiler.params), (abi.A, x), (abi.B, skip), (abi.LIST, cmd))
        # The C model supplies exact read/write counts for the RTL comparison.
        lines = [f"{len(cmd) // 4} 2 {len(steps) - 1} 4294967295 4294967295 {len(chunks)} 1"]
        for i, (address, data) in enumerate(chunks):
            filename = f"{name}.{i}"
            (dst / filename).write_bytes(data)
            lines.append(f"{address - abi.BASE} {len(data)} {filename}")
        lines.append(f"{dst_addr - abi.BASE} {len(gold)}")
        (dst / (name + ".case")).write_text("\n".join(lines) + "\n")
        (dst / (name + ".gold")).write_bytes(gold)


def build(upstream, dst):
    shapes = {}
    for path in models(upstream):
        g = load(path)
        feed, _ = example(path, g, upstream)
        tensors = reference.run(g, {g.inputs[0]: feed}, "tiny_p4")
        for c, pw, add, fused in prepare_pairs(g):
            key = (*c.shapes[pw.x], pw.shape[-1])
            if key not in shapes:
                emit_pair(dst, tensors, c, pw, add, fused)
                shapes[key] = dict(model=path.stem, projection=pw.y, result=add.y, occurrences=0)
            shapes[key]["occurrences"] += 1
    if len(shapes) != 19 or sum(d["occurrences"] for d in shapes.values()) != 51:
        raise ValueError("Expected 19 shapes across 51 published P4 projections")
    with (dst / "sources.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["h", "w", "ci", "co", "model", "projection", "result", "occurrences"])
        for key, source in sorted(shapes.items()):
            writer.writerow([*key, *source.values()])
    return sorted(shapes)


def simulate(sim, dst, shapes):
    names = sorted(p.stem for p in dst.glob("*.case"))
    # Preserve reset and SDRAM refresh phase by grouping six probes per process.
    for i in range(0, len(names), 6):
        subprocess.run([str(sim.resolve()), *names[i : i + 6]], check=True, cwd=dst)
    with (dst / "pairs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["h", "w", "ci", "co", "pw_add", "joined", "gain"])
        for h, w, ci, co in shapes:
            stem = f"{h}_{w}_{ci}_{co}"
            cycles = []
            for mode in ("base", "fused"):
                fields = (dst / f"{stem}_{mode}.dv").read_text().split()
                cycles.append(int(fields[5]))
            writer.writerow([h, w, ci, co, *cycles, cycles[0] - cycles[1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=ROOT / "work/espdl/upstream")
    parser.add_argument("--out", type=Path, default=ROOT / "work/opt/residual_pairs")
    parser.add_argument("--sim", type=Path, help="BL4 v2 simulator executable")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shapes = build(args.upstream, args.out)
    if args.sim:
        simulate(args.sim, args.out, shapes)
    print(f"Prepared {len(shapes)} PW+ADD pairs in {args.out}")


if __name__ == "__main__":
    main()
