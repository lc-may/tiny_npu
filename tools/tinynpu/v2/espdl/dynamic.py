"""Lower batched, runtime INT8 attention products to v2 pointwise MACs."""

import numpy as np

from ...v1 import abi
from . import compiler
from .reader import Graph


def supports(g, node) -> bool:
    if node.op != "MatMul" or len(node.inputs) != 2 or len(node.outputs) != 1:
        return False
    a, b = node.inputs
    (y,) = node.outputs
    if (
        b in g.constants
        or node.attrs.get("input1_layout", "packed") != "packed"
        or node.attrs.get("quant_type") != "S8"
        or node.attrs.get("activation", "Linear") != "Linear"
        or any(g.dtypes[k] != "int8" or len(g.exponents[k]) != 1 for k in (a, b, y))
        or len(g.shapes[a]) < 2
        or len(g.shapes[b]) < 2
    ):
        return False
    *batch, m, k = g.shapes[a]
    n = g.shapes[b][-1]
    shift = g.exponents[y][0] - g.exponents[a][0] - g.exponents[b][0]
    return (
        min(m, k, n, *batch) > 0
        and k % 4 == 0
        and max(k, n) <= 1280
        and g.shapes[b] == (*batch, k, n)
        and g.shapes[y] == (*batch, m, n)
        and -30 <= shift <= 31
    )


def execute(g, node, args, target, run) -> np.ndarray:
    """Install each head's packed RHS as temporary weights. Never split K."""
    compiler.require(supports(g, node), "unsupported runtime MatMul geometry")
    a, b = node.inputs
    (y,) = node.outputs
    x, rhs = args
    for name, value in zip(node.inputs, args, strict=True):
        if value.shape != g.shapes[name] or value.dtype != g.dtypes[name]:
            raise ValueError(f"Unexpected MatMul input {name}")
    *batch, m, k = x.shape
    n = rhs.shape[-1]
    out = np.empty(g.shapes[y], dtype=np.int8)
    for index in np.ndindex(*batch):
        # The ESP-PPQ runtime operand has the same OC16 groups and unpadded
        # tail as a static S8 MatMul. Reuse its decoder and v2 weight packer.
        for start in range(0, m, 224):
            rows = min(m - start, 224)
            tile = Graph(
                nodes=[node],
                inputs=[a],
                outputs=[y],
                shapes={a: (1, 1, rows, k), b: (k, n), y: (1, 1, rows, n)},
                constants={b: rhs[index]},
                dtypes=g.dtypes,
                exponents=g.exponents,
            )
            program = compiler.lower(tile, target)
            image = program.image(x[index][start : start + rows].reshape(program.input_shape))
            codes = np.frombuffer(run(program, image), np.int8).reshape(rows, abi.align4(n))
            out[index][start : start + rows] = codes[:, :n]
    return out
