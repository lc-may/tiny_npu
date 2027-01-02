"""TinyNPU v2 MOVE, Q22 row Softmax and two-lane 48-bit dot programs.

The staging callback consumes a Program and the exact serialized input bytes.
The host tiles rows, lays out channels, and restores the logical tensor. All
dot products, bias, quantization and optional ReLU run on the device.
"""

from dataclasses import dataclass
from math import prod

import numpy as np

from ...v1 import abi
from ..isa import encode
from . import compiler, wide, wide_mac
from .compiler import require

SOFTMAX = {8: 0x5351, 9: 0x5353, 11: 0x5355}
MOVE = 0x5357
DOT = 0x5359
ROWS = 224
MAX_K = 4095
_MASK48 = (1 << 48) - 1
# Normalization cancels any common scale. Among integer scales 1..2^22,
# this one minimizes both L1 and L2 error of round(s*exp(-i/8))/s on
# i=0..255, independent of the graph or sample.
EXP_SCALE = 4_069_486
_EXP_Q22 = np.rint(np.exp(-np.arange(256, dtype=np.float64) / 8) * EXP_SCALE).astype(np.int64)
_Q22 = _EXP_Q22.astype("<u4").tobytes()


@dataclass(frozen=True)
class Step:
    """A fixed-address extension descriptor, lowered through the normal v2 codec."""

    words: tuple
    op = abi.SOFTMAX

    def pack(self):
        return abi.DESC.pack(*self.words)


def _step(rows, cols, mode, rhs, tail=(0, 0, 0), *, src=abi.A, dst=abi.B, weight=abi.BASE, control=0):
    require(1 <= rows <= ROWS and 4 <= cols <= 1280 and cols % 4 == 0, "Invalid extension geometry")
    hw = 1 | (int(rows) << 16)
    channels = int(cols) * 0x10001
    return Step(
        (
            abi.npu_header(abi.SOFTMAX),
            src,
            rhs,
            dst,
            weight,
            weight,
            hw,
            channels,
            hw,
            0,
            control,
            0,
            *tail,
            mode,
        )
    )


def _move_span(base, offset, inner, outer, rows, width):
    # D13 is the increment after the last word, not the row pitch.
    require(0 <= offset < 1 << 19, "MOVE offset exceeds 19 bits")
    require(-32768 <= inner <= 32767 and -32768 <= outer <= 32767, "MOVE delta exceeds 16 bits")
    scratch = abi.SCRATCH <= base < abi.BASE + abi.SDRAM_SIZE and not base % abi.SCRATCH_BYTES
    require(base in (abi.A, abi.B, abi.C) or scratch, "Invalid MOVE base")
    require(rows * width * 4 <= (abi.SCRATCH_BYTES if scratch else abi.SLOT_BYTES), "MOVE extent")
    span = (width - 1) * inner
    rise = (rows - 1) * (span + outer)
    for i in range(rows):
        first = base + (offset + i * (span + outer)) * 4
        last = first + span * 4
        lo, hi = min(first, last), max(first, last)
        require(
            abi.A <= lo and hi < abi.BASE + abi.SDRAM_SIZE and (hi < abi.LIST or lo >= abi.SCRATCH),
            "MOVE crosses a protected address",
        )
    return base + 4 * (offset + min(0, span) + min(0, rise)), base + 4 * (
        offset + max(0, span) + max(0, rise)
    )


def move_step(
    rows,
    width_words,
    src_outer,
    dst_outer,
    src_inner=1,
    dst_inner=1,
    *,
    src_offset=0,
    dst_offset=0,
    zero=False,
    src=abi.A,
    dst=abi.B,
):
    """Encode a 2-D word transfer. Only the two base addresses are byte addresses."""
    require(1 <= rows <= ROWS and 1 <= width_words <= 320 and src != dst, "Invalid MOVE dimensions or slots")
    start_x, end_x = _move_span(src, src_offset, src_inner, src_outer, rows, width_words)
    start_y, end_y = _move_span(dst, dst_offset, dst_inner, dst_outer, rows, width_words)
    require(zero or end_x < start_y or end_y < start_x, "Overlapping MOVE buffers")
    rhs = (src_offset & 0xFFFF) | ((dst_offset & 0xFFFF) << 16)
    control = ((src_offset >> 16) << 4) | ((dst_offset >> 16) << 8) | (int(bool(zero)) << 1)
    outer = (src_outer & 0xFFFF) | ((dst_outer & 0xFFFF) << 16)
    inner = (src_inner & 0xFFFF) | ((dst_inner & 0xFFFF) << 16)
    return _step(rows, width_words * 4, MOVE, rhs, (0, outer, inner), src=src, dst=dst, control=control)


def softmax_step(rows, cols, bits, target):
    require(target in ("p4", "s3") and bits in SOFTMAX and cols <= 400, "Invalid Q22 Softmax")
    return _step(rows, cols, SOFTMAX[bits], int(target == "p4") << 24)


def dot_step(rows, k, bias, shifts, target, *, relu=False, weight=abi.BASE):
    """Encode two independent signed dot products per row with distinct scales."""
    require(
        target in ("p4", "s3") and 1 <= k <= MAX_K and 4 * k * rows <= abi.SLOT_BYTES,
        "Invalid DOT dimensions or target",
    )
    require(abi.BASE <= weight <= abi.A - 16384 and not weight % 4, "Invalid DOT weight base")
    lo, hi = map(int, bias)
    shift0, shift1 = map(int, shifts)
    require(0 <= shift0 <= 47 and 0 <= shift1 <= 47, "DOT right shift exceeds 47")
    require(min(lo, hi) >= -(1 << 47) and max(lo, hi) < 1 << 47, "DOT bias exceeds signed 48 bits")
    packed = (lo & _MASK48) | ((hi & _MASK48) << 48)
    tail = tuple((packed >> i) & 0xFFFFFFFF for i in (0, 32, 64))
    rhs = int(k) | (shift0 << 12) | (shift1 << 18) | (int(target == "s3") << 24) | (int(bool(relu)) << 25)
    return _step(rows, 4, DOT, rhs, tail, weight=weight)


def _program(step, params, image, output_bytes, target):
    heads = [{"name": "y", "address": abi.B, "bytes": output_bytes}]
    program = compiler.Program(
        encode(step.pack()), params, heads, [step], (1, 1, 1, len(image)), False, target=target
    )
    return program, image


def softmax_program(x, bits, target):
    require(x.dtype == np.int8 and x.ndim == 2, "Expected INT8 Softmax rows")
    step = softmax_step(*x.shape, bits, target)
    return _program(step, _Q22, x.tobytes(), x.nbytes, target)


def dot_program(x, w, bias, shifts, target, *, relu=False):
    """Build a single packet from x[M,K,2] and w[K,2], both signed."""
    require(x.dtype == np.int16 and x.ndim == 3 and x.shape[2] == 2, "Expected two INT16 DOT input lanes")
    m, k, _ = x.shape
    require(w.dtype in (np.int16, np.int8) and w.shape == (k, 2), "Invalid DOT weights")
    step = dot_step(m, k, bias, shifts, target, relu=relu)
    return _program(
        step, w.astype("<i2", copy=False).tobytes(), x.astype("<i2", copy=False).tobytes(), 4 * m, target
    )


def supports_softmax(g, node, quant):
    """Only fuse the quantized, last-axis Softmax boundaries used by the YOLO exports."""
    if (
        node.op != "Softmax"
        or quant.op != "QuantizeLinear"
        or len(node.inputs) != 1
        or len(node.outputs) != 1
        or len(quant.inputs) != 3
        or len(quant.outputs) != 1
        or node.outputs[0] != quant.inputs[0]
    ):
        return False
    src, dst = node.inputs[0], quant.outputs[0]
    shape = g.shapes.get(src, ())
    return (
        len(shape) > 0
        and node.attrs.get("axis", -1) in (-1, len(shape) - 1)
        and g.dtypes.get(src) == g.dtypes.get(dst) == "int8"
        and g.shapes.get(dst) == shape
        and 0 < shape[-1] <= 400
        and shape[-1] % 4 == 0
        and tuple(g.exponents.get(src, ())) == (-3,)
        and len(g.exponents.get(dst, ())) == 1
        and -g.exponents[dst][0] in SOFTMAX
        and quant.inputs[2] in g.constants
        and not np.any(g.constants[quant.inputs[2]])
    )


def softmax_reference(g, node, quant, x, target):
    """Integer oracle for a whole Softmax/Quantize pair, independent of tiling and packet encoding."""
    require(
        target in ("p4", "s3")
        and supports_softmax(g, node, quant)
        and x.dtype == np.int8
        and x.shape == g.shapes[node.inputs[0]],
        "Invalid Q22 Softmax reference input",
    )
    delta = x.max(axis=-1, keepdims=True).astype(np.int16) - x
    weights = _EXP_Q22[delta]
    bits = -wide.exponent(g, quant.outputs[0])
    return wide.requantize(weights, bits, np.int8, target, divisor=weights.sum(axis=-1, keepdims=True))


def softmax(g, node, quant, x, target, run):
    require(
        supports_softmax(g, node, quant) and x.shape == g.shapes[node.inputs[0]], "Unsupported Q22 Softmax"
    )
    bits = -wide.exponent(g, quant.outputs[0])
    cols = x.shape[-1]
    rows = x.reshape(-1, cols)
    result = np.empty(rows.shape, np.int8)
    for i in range(0, len(rows), ROWS):
        tile = rows[i : i + ROWS]
        raw = run(*softmax_program(tile, bits, target))
        require(len(raw) == tile.nbytes, "Truncated Q22 Softmax output")
        result[i : i + ROWS] = np.frombuffer(raw, np.int8).reshape(tile.shape)
    return result.reshape(x.shape)


def supports(g, node):
    if node.op not in ("Conv", "Gemm", "MatMul") or len(node.inputs) not in (2, 3) or len(node.outputs) != 1:
        return False
    src, weight = node.inputs[:2]
    dst = node.outputs[0]
    x_shape = g.shapes.get(src, ())
    y_shape = g.shapes.get(dst, ())
    dtype = {"S16": np.int16, "W8A16": np.int8}.get(node.attrs.get("quant_type"))
    if (
        dtype is None
        or weight not in g.constants
        or g.constants[weight].dtype != dtype
        or not x_shape
        or not y_shape
        or any(g.dtypes.get(t) != "int16" or len(g.exponents.get(t, ())) != 1 for t in (src, dst))
        or len(g.exponents.get(weight, ())) not in (1, y_shape[-1])
        or (len(node.inputs) == 3 and node.inputs[2] and node.inputs[2] not in g.constants)
        or node.attrs.get("activation", "Linear") not in ("Linear", "Relu")
    ):
        return False
    delta = wide.exponent(g, dst) - wide.exponent(g, src)
    if any(not 0 <= delta - int(e) <= 47 for e in g.exponents[weight]):
        return False
    w_shape = g.constants[weight].shape
    k = x_shape[-1]
    if node.op == "MatMul":
        if (
            len(node.inputs) != 2
            or w_shape != (k, y_shape[-1])
            or x_shape[:-1] != y_shape[:-1]
            or node.attrs.get("input1_layout", "packed") not in ("packed", "native_kn")
        ):
            return False
    elif node.op == "Conv":
        group = node.attrs.get("group", 1)
        if len(x_shape) not in (3, 4) or len(w_shape) not in (3, 4) or group not in (1, k):
            return False
        if w_shape[-2:] != (k, y_shape[-1] if group == 1 else 1) or (group > 1 and y_shape[-1] != k):
            return False
        k = prod(w_shape[:-2]) * (k if group == 1 else 1)
    else:
        if node.attrs.get("transA") or node.attrs.get("transB") or w_shape != (1, 1, k, y_shape[-1]):
            return False
    return 0 < k <= MAX_K


def execute(g, node, x, target, run):
    """Map an entire wide graph node to row/column tiles. Never split K."""
    require(supports(g, node), f"Unsupported native DOT node {node.name}")
    src, weight = node.inputs[:2]
    dst = node.outputs[0]
    require(x.shape == g.shapes[src] and x.dtype == np.int16, "Incorrect native DOT input")
    w, bias, kernel = wide_mac._parameters(g, node)
    rows = wide_mac._rows(x, node.attrs, kernel)
    n, k = w.shape
    dw = node.op == "Conv" and node.attrs.get("group", 1) > 1
    shape = g.shapes[dst]
    require(
        rows.shape == (prod(shape[:-1]), k * n if dw else k) and shape[-1] == n, "DOT dimensions mismatch"
    )
    inputs = rows.reshape(len(rows), k, n if dw else 1)
    shifts = wide.exponent(g, dst) - wide.exponent(g, src) - np.asarray(g.exponents[weight], np.int64)
    shifts = np.broadcast_to(shifts, (n,))
    # Preserve the graph's mathematical accumulator. The descriptor itself
    # specifies two's-complement wrap, which must not change any graph result.
    bound = np.abs(w.astype(np.int64)).sum(axis=1) * 32768
    require(
        np.all((bias >= -(1 << 47) + bound) & (bias < (1 << 47) - bound)), "DOT could overflow signed 48 bits"
    )
    relu = node.attrs.get("activation") == "Relu"
    output = np.empty((len(rows), n), np.int16)
    chunk = min(ROWS, abi.SLOT_BYTES // (4 * k))
    for first in range(0, n, 2):
        # Duplicate an odd output channel in the unused upper lane.
        stop = min(first + 2, n)
        lanes = [first, stop - 1]
        coeff = w[lanes].T
        pair_bias = bias[lanes]
        right = shifts[lanes]
        for i in range(0, len(rows), chunk):
            tile = inputs[i : i + chunk]
            if dw:
                pair = tile[:, :, lanes]
            else:
                pair = np.broadcast_to(tile, (len(tile), k, 2))
            raw = run(*dot_program(pair, coeff, pair_bias, right, target, relu=relu))
            require(len(raw) == len(tile) * 4, "Truncated native DOT output")
            values = np.frombuffer(raw, dtype="<i2").reshape(-1, 2)
            output[i : i + chunk, first:stop] = values[:, : stop - first]
    return output.reshape(shape)
