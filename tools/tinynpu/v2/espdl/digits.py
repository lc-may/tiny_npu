"""Exact INT16 pointwise gates via INT8 TinyNPU v2 pointwise products.

Each signed word is eight radix-4 digits in [-2, 1] plus a fixed offset.
The NPU computes all 64 digit-pair dots. The host shifts and adds them,
corrects the two row sums and applies the graph bias and quantization.
"""

import numpy as np

from ...v1 import abi
from ..isa import encode
from . import compiler, weights, wide
from .reader import Graph

_OFFSET = 2 * (4**7 - 1) // 3
_SHIFTS = 2 * np.arange(8)
_CHUNK = 40


def supports(g, node):
    """Recognize single-position S16 gates with one PW head per K block."""
    if node.op != "Conv" or len(node.inputs) not in (2, 3) or len(node.outputs) != 1:
        return False
    a = node.attrs
    src, weight = node.inputs[:2]
    dst = node.outputs[0]
    x, y = g.shapes[src], g.shapes[dst]
    return (
        a.get("quant_type") == "S16"
        and a.get("group", 1) == 1
        and a.get("activation", "Linear") in ("Linear", "Relu")
        and not any(a.get("pads", ()))
        and tuple(a.get("strides", (1, 1))) == (1, 1)
        and tuple(a.get("dilations", (1, 1))) == (1, 1)
        and x[:-1] == y[:-1] == (1, 1, 1)
        and 0 < x[-1] <= 160
        and 0 < y[-1] <= 160
        and weight in g.constants
        and g.shapes[weight] == (1, 1, x[-1], y[-1])
        and all(g.dtypes[t] == "int16" for t in (src, weight, dst))
    )


def _digits(values):
    # The high digit uses an arithmetic shift. Only the seven lower digits
    # need recentering, hence the fixed offset independent of the value.
    planes = values[..., None, :] >> _SHIFTS[:, None]
    planes[..., :7, :] = (planes[..., :7, :] & 3) - 2
    return planes.astype(np.int8)


def _program(w, target):
    n, _, k = w.shape
    shapes = {"x": (1, 1, 8, k), "y": (1, 1, 8, 8 * n)}
    g = Graph(inputs=["x"], outputs=["y"], shapes=shapes)
    c = compiler.Compiler(g, target)
    # Each product is in [-2, 4]. The centering bias keeps the result in
    # [-3k, 3k], within INT8 even for the largest aligned chunk k=40.
    c.mac("x", "y", w.reshape(n * 8, 1, 1, k), bias=-k, shifts=0)
    cmd = encode(c.steps[0].pack({"x": abi.A, "y": abi.B}, c.shapes))
    heads = [{"name": "y", "address": abi.B, "bytes": 64 * n}]
    return compiler.Program(cmd, bytes(c.params), heads, c.steps, shapes["x"], False, target=target)


def execute(g, node, x, target, run):
    """Run a gate using run(program, image) -> bytes for each physical PW head."""
    if not supports(g, node) or x.shape != g.shapes[node.inputs[0]] or x.dtype != np.int16:
        raise ValueError(f"Unsupported INT16 gate {node.name}")
    kernel, bias, _ = weights.conv(g, node)
    w = kernel[:, 0, 0, :]
    n, k = w.shape
    xd, wd = _digits(x.ravel()), _digits(w)
    partials = np.zeros((8, n, 8), np.int64)
    for start in range(0, k, _CHUNK):
        stop = min(start + _CHUNK, k)
        program = _program(wd[..., start:stop], target)
        image = program.image(xd[None, None, :, start:stop])
        raw = run(program, image)
        dots = np.frombuffer(raw, np.int8).reshape(partials.shape)
        partials += dots.astype(np.int64) + (stop - start)
    shifts = _SHIFTS[:, None, None] + _SHIFTS
    acc = (partials << shifts).sum(axis=(0, 2))
    # Sum (x-offset)*(w-offset), then restore the linear and constant terms.
    acc += _OFFSET * (x.sum(dtype=np.int64) + w.sum(axis=1, dtype=np.int64) - k * _OFFSET)
    src, weight = node.inputs[:2]
    dst = node.outputs[0]
    delta = wide.exponent(g, src) + np.asarray(g.exponents[weight]) - wide.exponent(g, dst)
    y = wide.requantize(acc + bias, delta, np.int16, wide.rounding(node.op, target))
    if node.attrs.get("activation") == "Relu":
        y = np.maximum(y, 0)
    return y.reshape(g.shapes[dst])
