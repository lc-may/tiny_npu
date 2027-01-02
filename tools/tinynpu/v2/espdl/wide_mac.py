"""Optional lossless S16 Conv/Gemm/constant MatMul on TinyNPU v2 PW.

The device forms every digit-pair dot. The host only rearranges tensors,
combines shifted partials and applies the single final graph quantization.
This path exchanges many large intermediate tensors. Use estimate() before
enabling it on a slow link.
"""

from math import ceil, prod

import numpy as np

from ...v1 import abi
from ..isa import encode
from . import compiler, digits, weights, wide
from .compiler import require
from .reader import Graph
from .reference import _windows


def supports(g, node):
    """Accept dense INT16 MACs with static weights and a single output."""
    if node.op not in ("Conv", "Gemm", "MatMul") or len(node.outputs) != 1:
        return False
    if len(node.inputs) not in (2, 3) or node.attrs.get("quant_type") != "S16":
        return False
    src, weight = node.inputs[:2]
    dst = node.outputs[0]
    if (
        weight not in g.constants
        or g.constants[weight].dtype != np.int16
        or any(g.dtypes.get(t) != "int16" for t in (src, dst))
        or node.attrs.get("activation", "Linear") not in ("Linear", "Relu")
    ):
        return False
    if node.op == "MatMul":
        return (
            len(node.inputs) == 2
            and g.constants[weight].ndim == 2
            and node.attrs.get("input1_layout", "packed") in ("packed", "native_kn")
        )
    if node.op == "Conv":
        return node.attrs.get("group", 1) == 1 and len(g.shapes[src]) in (3, 4)
    return not (node.attrs.get("transA") or node.attrs.get("transB"))


def _parameters(g, node):
    src, weight = node.inputs[:2]
    if node.op == "Conv":
        kernel, bias, _ = weights.conv(g, node)
        return kernel.reshape(len(kernel), -1), bias, kernel.shape[1:3]
    if node.op == "Gemm":
        w, bias = weights.gemm(g, node)
        return w, bias, None
    # Only the last dimension of the LHS is needed to unpack the RHS.
    lhs = np.empty(g.shapes[src][-1], np.int16)
    w = wide.matmul_weights(g, node, (lhs, g.constants[weight]))
    return w, np.zeros(len(w), np.int64), None


def _rows(x, attrs, kernel):
    if kernel is None:
        return x.reshape(-1, x.shape[-1])
    if x.ndim == 3:
        left, right = attrs.get("pads", (0, 0))
        x = x[:, None]
        attrs = dict(
            attrs,
            strides=(1, *attrs.get("strides", (1,))),
            dilations=(1, *attrs.get("dilations", (1,))),
            pads=(0, left, 0, right),
        )
    windows = _windows(x, attrs, kernel)
    return windows.transpose(0, 1, 2, 4, 5, 3).reshape(-1, prod(kernel) * x.shape[-1])


def _blocks(w):
    # Eight digit channels per output, at most 1280 channels per descriptor.
    for first in range(0, len(w), 160):
        columns = slice(first, min(first + 160, len(w)))
        planes = digits._digits(w[columns]).reshape(-1, w.shape[1])
        begin = 0
        while begin < w.shape[1]:
            # X digits lie in [-2, 1]. For each W row the range of the
            # dot spans 3*sum(abs(W)) and its midpoint is -sum(W)/2.
            # With span <=255, adding floor(sum(W)/2) fits [-128,127].
            candidate = planes[:, begin : begin + 160]
            prefix = np.cumsum(np.abs(candidate), axis=1, dtype=np.int16)
            count = int(np.searchsorted(prefix.max(axis=0), 85, side="right"))
            if count < candidate.shape[1]:
                count -= count % 4
            part = candidate[:, :count]
            bias = part.sum(axis=1, dtype=np.int32) // 2
            yield columns, slice(begin, begin + count), part, bias
            begin += count


def _tiles(rows, matrix):
    # One logical row occupies eight spatial positions, one per X digit.
    co, k = matrix.shape
    limit = min(224 * 28, abi.SLOT_BYTES // (8 * max(co, abi.align4(k))))
    pos = 0
    while pos < rows:
        size = min(rows - pos, limit)
        groups = ceil(size / 224)
        height = size // groups
        end = pos + height * groups
        yield slice(pos, end), (height, 8 * groups)
        pos = end


def estimate(g, node):
    """Return exact PW payload sizes excluding command words and transport framing."""
    require(supports(g, node), "Unsupported wide MAC")
    w, _, _ = _parameters(g, node)
    rows = prod(g.shapes[node.outputs[0]][:-1])
    calls = image = params = output = macs = 0
    for _, _, matrix, _ in _blocks(w):
        co, k = matrix.shape
        ci = abi.align4(k)
        for _, (h, width) in _tiles(rows, matrix):
            calls += 1
            image += h * width * ci
            params += co * (ci + 12)
            output += h * width * co
            macs += h * width * ci * co
    return {
        "calls": calls,
        "image": image,
        "params": params,
        "output": output,
        "macs": macs,
        "logical": rows * w.size,
    }


def _program(matrix, bias, shape, target):
    co, k = matrix.shape
    shapes = {"x": (1, *shape, k), "y": (1, *shape, co)}
    c = compiler.Compiler(Graph(inputs=["x"], outputs=["y"], shapes=shapes), target)
    c.mac("x", "y", matrix.reshape(co, 1, 1, k), bias=bias, shifts=0)
    cmd = encode(c.steps[0].pack({"x": abi.A, "y": abi.B}, c.shapes))
    heads = [{"name": "y", "address": abi.B, "bytes": prod(shapes["y"])}]
    return compiler.Program(cmd, bytes(c.params), heads, c.steps, shapes["x"], False, target=target)


def _merge(raw, bias, rows):
    # The low-level PW bias centers each dot, independently of the graph
    # bias. Undo it before both radix-4 reductions. The first reduction is
    # bounded by 170 * sum(4**i for i in range(8)), well inside INT32.
    dots = np.frombuffer(raw, np.int8).reshape(rows, 8, len(bias)) - bias
    pairs = dots.reshape(rows, 8, -1, 8)
    wsum = np.left_shift(pairs, digits._SHIFTS, dtype=np.int32).sum(axis=-1, dtype=np.int32)
    return np.left_shift(wsum, digits._SHIFTS[:, None], dtype=np.int64).sum(axis=1)


def execute(g, node, x, target, run):
    """Run every tile using run(program, image) -> bytes and return the logical output."""
    require(supports(g, node), f"{node.name}: unsupported wide MAC")
    src, weight = node.inputs[:2]
    dst = node.outputs[0]
    require(x.dtype == np.int16 and x.shape == g.shapes[src], "Invalid S16 input")
    w, bias, kernel = _parameters(g, node)
    rows = _rows(x, node.attrs, kernel)
    n, k = w.shape
    shape = g.shapes[dst]
    require(0 < k <= 1 << 20 and rows.shape == (prod(shape[:-1]), k) and shape[-1] == n, "MAC shape")
    limit = (1 << 63) - k * (1 << 30)
    require(np.all((bias >= -limit) & (bias < limit)), "Possible INT64 accumulator overflow")
    delta = wide.exponent(g, src) + np.asarray(g.exponents[weight], dtype=np.int64) - wide.exponent(g, dst)
    require(delta.size in (1, n), "Invalid S16 weight exponents")
    mode = wide.rounding(node.op, target)
    acc = np.zeros((len(rows), n), np.int64)
    for columns, depth, matrix, center in _blocks(w):
        programs = {}
        for tile, spatial in _tiles(len(rows), matrix):
            if spatial not in programs:
                programs[spatial] = _program(matrix, center, spatial, target)
            p = programs[spatial]
            planes = digits._digits(rows[tile, depth]).reshape(p.input_shape)
            raw = run(p, p.image(planes))
            require(len(raw) == p.heads[0]["bytes"], "Truncated S16 digit output")
            acc[tile, columns] += _merge(raw, center, tile.stop - tile.start)
    offset = digits._OFFSET
    acc += offset * (rows.sum(axis=1, keepdims=True, dtype=np.int64) - k * offset)
    acc += offset * w.sum(axis=1, dtype=np.int64)
    y = wide.requantize(acc + bias, delta, np.int16, mode)
    if node.attrs.get("activation") == "Relu":
        y = np.maximum(y, 0)
    return y.reshape(shape)
