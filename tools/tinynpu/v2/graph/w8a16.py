"""Exact, bounded W8A16 projections on TinyNPU v2 using only INT8 operators.

Input and output are ordinary little-endian two's-complement INT16. Each
pixel is padded to an even number of values. Supply a signed INT8 matrix
[outputs, inputs], accumulator-domain bias and nonnegative right shift per
output. Rounding can be away from zero, up, or even on ties. Saturation
occurs at INT16 limits.

The host only serializes inputs and result bytes. The NPU expands signed
high digits, recenters the low byte, evaluates the dot products, accumulates
translated windows and converts the result back to little-endian INT16.
"""

import numpy as np

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.graph.algebra import Program, _descriptor, _shape
from tools.tinynpu.v2.isa import encode


def _check_width(width):
    if width > 1280:
        raise ValueError(f"Physical channel width {width} exceeds 1280")
    return abi.align4(width)


def _integers(value, n, lo, hi, name):
    a = np.asarray(value)
    if a.shape not in ((), (n,)) or a.dtype.kind not in "iu" or int(a.min()) < lo or int(a.max()) > hi:
        raise ValueError(f"Expected {name} in {lo}..{hi}, scalar or length {n}")
    return np.broadcast_to(a.astype(np.int64), (n,))


def _limit(x, s, half_up):
    if half_up:
        return min(32767, max(-32768, (x + ((1 << s) >> 1)) >> s))
    mag = (abs(x) + ((1 << s) >> 1)) >> s
    return min(32767, max(-32768, -mag if x < 0 else mag))


def _terms(shift, rounding):
    if rounding == "even" and shift:
        # For integer a and D=2**shift:
        # RNE(a/D) = floor((a + 3D/2 - 1)/(2D)) + floor((a + D/2)/(2D)).
        # Recast each floor as half-up with an accumulator-domain bias.
        half = 1 << (shift - 1)
        return ((shift + 1, half - 1, True), (shift + 1, -half, True))
    return ((shift, 0, rounding == "up"),)


def _windows(weights, bias, shifts, rounding):
    """Each shifted signed-byte window contributes 255 additional codes."""
    rows = []
    bounds = []
    for i, (w, b, s) in enumerate(zip(weights, bias, shifts, strict=True)):
        s, b = int(s), int(b)
        pos = int(w.clip(min=0).sum())
        neg = int(w.clip(max=0).sum())
        low = b - 32768 * pos + 32767 * neg
        high = b + 32767 * pos - 32768 * neg
        first = len(rows)
        restore = 0
        for power, adjust, half_up in _terms(s, rounding):
            negative = (max(0, -128 - _limit(low + adjust, power, half_up)) + 254) // 255
            positive = (max(0, _limit(high + adjust, power, half_up) - 127) + 254) // 255
            _check_width(len(rows) + 1 + negative + positive)
            restore += positive * 128 - negative * 127
            for j in range(-negative, positive + 1):
                # To round negative half ties away from zero, subtract one
                # accumulator unit in the negative half-up windows only.
                lower = int(j < 0 and power and not half_up)
                delta = adjust - j * (255 << power) - lower
                offset = b + 128 * (pos + neg) + delta
                if min(offset, low + delta) < -(1 << 31) or max(offset, high + delta) >= 1 << 31:
                    raise ValueError("INT32 overflow in translated bias or dot product")
                mul, shift = (1 << (31 - power), 32) if (half_up or j) and power else (1, power)
                rows.append((i, offset, mul, shift))
        bounds.append((first, len(rows), restore))
    return rows, bounds


def _expand(weights, input_width):
    # x=256*hi+lo+128, with lo=(uint8(low)^128).view(int8).
    # Partition each 256*w into a minimum number of signed-byte terms
    # shared across outputs. Each original high byte is repeated on chip.
    n, k = weights.shape
    repeats = np.maximum((weights.max(axis=0) * 256 + 126) // 127, -2 * weights.min(axis=0))
    width = _check_width(k + int(repeats.sum()))
    expand = np.zeros((width, 2 * input_width), dtype=np.int8)
    expanded = np.zeros((n, width), dtype=np.int8)
    idx = np.arange(k)
    expand[idx, input_width + 2 * idx] = 1
    expanded[:, :k] = weights
    start = k
    for j, count in enumerate(repeats):
        if not count:
            continue
        end = start + int(count)
        expand[start:end, 2 * j + 1] = 1
        quotient, remainder = np.divmod(256 * weights[:, j], count)
        expanded[:, start:end] = quotient[:, None] + (np.arange(count) < remainder[:, None])
        start = end
    return expand, expanded


class _Build:
    def __init__(self, h, w):
        self.h, self.w = h, w
        self.commands = bytearray()
        self.params = bytearray(bytes(i ^ 128 for i in range(256)))

    def emit(self, op, x, rhs, y, ci, co, weight=0, q=0):
        if not (0 < ci <= 1280 and 0 < co <= 1280) or self.h * self.w * max(ci, co) > abi.SLOT_BYTES:
            raise ValueError("Intermediate exceeds channel or tensor slot limit")
        self.commands.extend(
            _descriptor(op, (self.h, self.w, ci), co, (x, rhs, y, weight, q), (0, 0, 0, 0))
        )

    def flip(self, x, y, out, width):
        # Keep raw bytes in the first half and toggled sign bits in the second.
        self.emit(abi.LUT, x, 0, y, width, width, abi.BASE, abi.BASE)
        self.emit(abi.CONCAT, x, y, out, width, 2 * width)

    def pw(self, x, y, matrix, params=None):
        co, ci = matrix.shape
        if params is None:
            params = np.zeros((co, 3), dtype="<i4")
            params[:, 1] = 1
        address = abi.BASE + len(self.params)
        self.params.extend(matrix.reshape(co // 4, 4, ci).transpose(0, 2, 1).tobytes())
        self.params.extend(params.tobytes())
        self.emit(abi.PW, x, 0, y, ci, co, address, address + ci * co)


def compile_w8a16(shape, weights, bias=0, shifts=0, *, rounding="away"):
    """Compile Y=saturate16(round((X @ W.T + bias) / 2**shifts)).

    shape=(H,W,K) with H,W<=224. Use A for input, B for output, BASE
    for parameters. C is scratch. Select rounding="away" or "up" with
    shifts 0..31, or "even" with shifts 0..30. Returns (stream,params).
    Output channels may be tiled. Never split K across commands.
    """
    if rounding not in ("away", "up", "even"):
        raise ValueError("Expected rounding away, up or even")
    h, w, k = _shape(shape)
    a = np.asarray(weights)
    if (
        a.ndim != 2
        or a.shape[1] != k
        or not a.size
        or a.dtype.kind not in "iu"
        or a.min() < -128
        or a.max() > 127
    ):
        raise ValueError("Expected signed INT8 weights [N,K]")
    n = a.shape[0]
    ci, co = _check_width(2 * k), _check_width(2 * n)
    _check_width(2 * max(ci, co))
    a = a.astype(np.int64)
    b = _integers(bias, n, -(1 << 31), (1 << 31) - 1, "bias")
    s = _integers(shifts, n, 0, 30 if rounding == "even" else 31, "shift")
    expand, kernel = _expand(a, ci)
    rows, bounds = _windows(a, b, s, rounding)
    channels = _check_width(len(rows))
    joined = _check_width(channels + co)
    dot = np.zeros((channels, kernel.shape[1]), dtype=np.int8)
    record = np.zeros((channels, 3), dtype="<i4")
    for i, (source, offset, mul, shift) in enumerate(rows):
        dot[i] = kernel[source]
        record[i] = (offset, mul, shift)

    hi = np.zeros((co, channels), dtype=np.int8)
    hi_q = np.zeros((co, 3), dtype="<i4")
    pair = np.zeros((co, joined), dtype=np.int8)
    pair_q = np.zeros((co, 3), dtype="<i4")
    order = np.zeros((co, 2 * co), dtype=np.int8)
    for i, (start, end, correction) in enumerate(bounds):
        lo, upper = 2 * i, 2 * i + 1
        # floor(S/256) = round_half_up((S-128)/256). Duplicate hi for -256.
        hi[lo : upper + 1, start:end] = 1
        hi_q[lo : upper + 1] = correction - 128, 1 << 23, 32
        pair[lo, start:end] = 1
        pair[lo, channels + lo : channels + upper + 1] = -128
        pair_q[lo] = correction - 128, 1, 0
        pair[upper, channels + upper] = 1
        pair_q[upper] = 0, 1, 0
        order[lo, co + lo] = order[upper, upper] = 1

    program = _Build(h, w)
    program.flip(abi.A, abi.B, abi.C, ci)
    program.pw(abi.C, abi.A, expand)
    program.pw(abi.A, abi.B, dot, record)
    program.pw(abi.B, abi.C, hi, hi_q)
    program.emit(abi.CONCAT, abi.B, abi.C, abi.A, channels, joined)
    program.pw(abi.A, abi.B, pair, pair_q)
    program.flip(abi.B, abi.C, abi.A, co)
    program.pw(abi.A, abi.B, order)
    if len(program.params) > abi.A - abi.BASE:
        raise ValueError("Parameter bank capacity exceeded")
    return Program(encode(bytes(program.commands)), bytes(program.params))
