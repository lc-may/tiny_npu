"""Compare runtime MatMul PW tiles against NumPy on ESP-DL attention inputs.

OPENBLAS_NUM_THREADS=1 python -B -m dv.npu.v2.dynamic
"""

import argparse
from pathlib import Path

import numpy as np

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.espdl import Graph, Node, dynamic, load, samples, wide
from tools.tinynpu.v2.espdl.inventory import UPSTREAM
from tools.tinynpu.v2.espdl.segments import c_run


def _tails():
    # Two full OC16 groups and three individual K-vectors. An extra input
    # row forces a second program. A signed exact half checks rounding.
    m, k, n = 225, 8, 35
    node = Node("MatMul", "tail", ["a", "b"], ["y"], {"quant_type": "S8"})
    g = Graph(
        nodes=[node],
        inputs=node.inputs,
        outputs=node.outputs,
        shapes={"a": (m, k), "b": (k, n), "y": (m, n)},
        dtypes=dict.fromkeys("aby", "int8"),
        exponents={"a": (-1,), "b": (0,), "y": (0,)},
    )
    rng = np.random.default_rng(502)
    x = rng.integers(-8, 8, (m, k), dtype=np.int8)
    w = rng.integers(-8, 8, (k, n), dtype=np.int8)
    x[-1, :] = 0
    x[-1, 0] = 1
    w[0, -1] = -1
    b = np.concatenate([w[:, :16].ravel(), w[:, 16:32].ravel(), w[:, 32:].T.ravel()]).reshape(k, n)
    acc = x.astype(np.int64) @ w
    for target in ("p4", "s3"):
        expected = (acc + 1) // 2 if target == "s3" else np.sign(acc) * ((np.abs(acc) + 1) // 2)
        actual = dynamic.execute(g, node, [x, b], target, c_run)
        np.testing.assert_array_equal(actual, expected.clip(-128, 127).astype(np.int8), strict=True)
    node.attrs["input1_layout"] = "native_kn"
    if dynamic.supports(g, node):
        raise AssertionError("Native KxN cannot be consumed as a packed RHS")


def test(upstream):
    _tails()
    models = products = calls = 0

    def run(program, image):
        nonlocal calls
        calls += 1
        if len(program.steps) != 1 or program.steps[0].op != abi.PW:
            raise AssertionError("Expected one PW command per row tile")
        return c_run(program, image)

    for family in ("coco_detect", "coco_pose", "coco_seg", "yolo26"):
        for path in sorted((upstream / "models" / family / "models").glob("*/*.espdl")):
            g = load(path)
            if g.shapes[g.inputs[0]][1] not in (512, 640):
                continue
            models += 1
            values = {**g.constants, **samples.example(path, g, upstream)}
            target = path.parent.name
            stop = max(i for i, n in enumerate(g.nodes) if n.op == "MatMul")
            for node in g.nodes[: stop + 1]:
                args = [values[k] if k else None for k in node.inputs]
                outputs = wide.evaluate(g, node, args, target, {})
                if node.op == "MatMul":
                    actual = dynamic.execute(g, node, args, target, run)
                    np.testing.assert_array_equal(actual, outputs[0], strict=True)
                    outputs = (actual,)
                    products += 1
                values.update(zip(node.outputs, outputs, strict=True))
    if (models, products, calls) != (12, 32, 96):
        raise AssertionError(f"Unexpected coverage {models}, {products}, {calls}")
    print(f"PASS row and OC tails, {models} YOLO models, {products} dynamic MatMuls, {calls} C model PW runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    test(parser.parse_args().upstream)
