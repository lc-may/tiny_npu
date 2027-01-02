"""Replay output tiles against full-tensor NumPy references.

OPENBLAS_NUM_THREADS=1 python -B -m dv.npu.v2.tiling [--all]

By default exercise boundaries using deterministic synthetic tensors. --all
also checks each INT8 Conv/Gemm layer from the pinned ESP-DL model inventory
with its original filters, quantization and full-size random activation.
"""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.espdl import Graph, Node, load, tiling, wide
from tools.tinynpu.v2.espdl.inventory import REPORT, UPSTREAM
from tools.tinynpu.v2.espdl.segments import c_run


def _fixture(rng, shape, weight, result, **attrs):
    op = "Gemm" if len(shape) == 2 else "Conv"
    attrs.update(quant_type="S8")
    node = Node(op, "test", ["x", "w", "b"], ["y"], attrs)
    co = result[-1]
    ew = tuple(-5 - (i % 3) for i in range(co))
    g = Graph(
        nodes=[node],
        inputs=["x"],
        outputs=["y"],
        shapes={"x": shape, "w": weight, "b": (co,), "y": result},
        dtypes={"x": "int8", "w": "int8", "b": "int32", "y": "int8"},
        exponents={"x": (-5,), "w": ew, "b": tuple(e - 5 for e in ew), "y": (-3,)},
        constants={
            "w": rng.integers(-7, 8, weight, dtype=np.int8),
            "b": rng.integers(-1024, 1024, co, dtype=np.int32),
        },
    )
    return g, node


def _check(g, node, target, rng):
    calls = Counter()

    def run(program, image):
        (step,) = program.steps
        (head,) = program.heads
        if step.op not in abi.WEIGHTED or max(head["bytes"], len(image)) > abi.SLOT_BYTES:
            raise AssertionError(f"Invalid MAC packet for {node.name}")
        calls[abi.OP_NAMES[step.op]] += 1
        return c_run(program, image)

    x = rng.integers(-128, 128, g.shapes[node.inputs[0]], dtype=np.int8)
    y = tiling.execute(g, node, x, target, run)
    args = [x, *(g.constants.get(k) for k in node.inputs[1:])]
    (expected,) = wide.evaluate(g, node, args, target, {})
    np.testing.assert_array_equal(y, expected, strict=True, err_msg=node.name)
    return calls


def boundary_cases():
    rng = np.random.default_rng(42)
    fixtures = [
        # A folded RGB stem with seams in both axes.
        _fixture(rng, (1, 640, 640, 3), (3, 3, 3, 5), (1, 320, 320, 5), strides=(2, 2), pads=(1, 1, 1, 1)),
        # Asymmetric, non-square and dilated windows with a one-channel head.
        _fixture(rng, (1, 735, 735, 4), (2, 2, 4, 1), (1, 736, 736, 1), pads=(1, 1, 1, 1)),
        _fixture(
            rng,
            (1, 225, 257, 5),
            (3, 2, 5, 1),
            (1, 112, 257, 5),
            group=5,
            pads=(1, 1, 1, 0),
            strides=(2, 1),
            dilations=(2, 1),
            activation="Relu",
        ),
        # Slot overflow despite spatial dimensions below 224.
        _fixture(rng, (1, 184, 184, 40), (5, 5, 40, 1), (1, 184, 184, 40), group=40, pads=(2, 2, 2, 2)),
        # Both TDNN phases, plus odd lengths and a non-aligned channel count.
        _fixture(rng, (1, 596, 7), (3, 7, 10), (1, 592, 10), dilations=(2,)),
        _fixture(rng, (1, 593, 7), (3, 7, 10), (1, 589, 10), dilations=(3,), pads=(0, 2)),
        # Prime row count, full slot overflow and a wide, unsplit reduction.
        _fixture(rng, (1601, 17), (1, 1, 17, 7), (1601, 7)),
        _fixture(rng, (8400, 192), (1, 1, 192, 5), (8400, 5)),
        _fixture(rng, (1, 3136), (1, 1, 3136, 5), (1, 5)),
    ]
    total = Counter()
    for i, (g, node) in enumerate(fixtures):
        calls = _check(g, node, "p4" if i % 2 else "s3", rng)
        if (sum(calls.values()) > 1) != (i in (0, 1, 2, 3, 7)):
            raise AssertionError(f"Unexpected number of tiles for case {i}: {calls}")
        total.update(calls)
    print(f"PASS {len(fixtures)} boundary cases, C packets {dict(total)}")


def all_models(upstream):
    rng = np.random.default_rng(53)
    total = Counter()
    layers = 0
    with REPORT.open(encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    for row in records:
        path = upstream / row["path"]
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise AssertionError(f"Unexpected model {path}")
        g = load(path)
        for node in g.nodes:
            if node.op in ("Conv", "Gemm") and node.attrs.get("quant_type") == "S8":
                if not tiling.supports(g, node):
                    raise AssertionError(f"Missing INT8 layer {path}: {node.name}")
                total.update(_check(g, node, row["target"], rng))
                layers += 1
    if layers != 4128:
        raise AssertionError(f"Unexpected INT8 layer count {layers}")
    print(f"PASS {layers} real S8 layers, C packets {dict(total)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    args = parser.parse_args()
    boundary_cases()
    if args.all:
        all_models(args.upstream)
