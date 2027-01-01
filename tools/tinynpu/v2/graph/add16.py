"""Compile ADD to Q16 only after checking every pair of signed INT8 codes.

The reference is the LiteRT INT8 common-scale ADD with a 20-bit left
shift and two-stage Q31 requantization. D15[5] enables a signed sum of
two INT32 Q16 operands rounded to nearest, ties away from zero, before
adding the output zero point. No model inputs enter coefficient fitting.
"""

from math import isfinite
from numbers import Integral
from struct import Struct, error as StructError

import numpy as np

from ...v1.abi import ADD, CONVOLUTIONS, DESC_FIELDS, EW, F_ADD, I32_MAX
from ..isa import encode
from .q31 import normalized_multiplier

ADD16 = 1 << 5
_ONE = 1 << 16
_TFLITE_SCALES = Struct("<3f")


def _round(x, divisor):
    return np.sign(x) * ((np.abs(x) + divisor // 2) // divisor)


def _double(x, ratio):
    q, word = normalized_multiplier(ratio)
    return _round((x * q + (1 << 30)) >> 31, 1 << (word & 31))


def _scale(ratio):
    for s in range(31, -1, -1):
        m = round(ratio * (_ONE << s))
        if 0 < m <= I32_MAX:
            return m, s
    raise ValueError("Q16 operand scale outside the supported range")


def _operand(x, m, s):
    return np.clip(_round(x * m, 1 << s), -I32_MAX - 1, I32_MAX)


def _fit(x, m, s, other, target, zy):
    """Intersect multiplier intervals, keeping the other operand fixed."""
    # Invert the final signed rounding and output clamp. A half is
    # included at the lower endpoint for positive targets only.
    low = (target - zy) * _ONE - _ONE // 2 + (target <= zy) - other
    high = (target - zy) * _ONE + _ONE // 2 - 1 + (target < zy) - other
    low = np.where(target == -128, -I32_MAX - 1, low)
    high = np.where(target == 127, I32_MAX, high)
    if np.any((x == 0) & ((low > 0) | (high < 0))):
        return None
    # For negative centered inputs the magnitude reverses the interval.
    low, high = np.where(x < 0, -high, low), np.where(x < 0, -low, high)
    cap = np.where(x < 0, I32_MAX + 1, I32_MAX)
    if np.any((high < 0) | (low > cap)):
        return None
    # Invert floor((abs(x)*m + half) / 2^s), with INT32 saturation.
    k = np.maximum(1, np.abs(x))
    half = (1 << s) // 2
    lower = ((np.maximum(0, low) << s) - half + k - 1) // k
    upper = (((np.minimum(cap, high) + 1) << s) - half - 1) // k
    first = max(1, int(lower.max()))
    last = int(np.where((x == 0) | (high >= cap), I32_MAX, upper).min())
    return min(last, max(first, m)) if first <= last else None


def add16_scales(sx, sr, sy, zm, zr, zy):
    """Find verified (lm, ls, rm, rs) for the given scales and zero points.

    Tensor scales are stored as binary32 in TFLite. Convert them once
    before computing the ratios in binary64, even for decimal literals.
    Try nearest coefficients, then solve for each multiplier separately.
    A failed search raises ValueError rather than emitting an approximation.
    """
    if any(not isinstance(z, Integral) or not -128 <= z <= 127 for z in (zm, zr, zy)):
        raise ValueError("Expected signed INT8 zero points")
    try:
        sx, sr, sy = _TFLITE_SCALES.unpack(_TFLITE_SCALES.pack(sx, sr, sy))
    except (OverflowError, StructError) as exc:
        raise ValueError("Expected positive finite binary32 scales") from exc
    if any(not isfinite(s) or s <= 0 for s in (sx, sr, sy)):
        raise ValueError("Expected positive finite binary32 scales")
    zm, zr, zy = map(int, (zm, zr, zy))
    codes = np.arange(-128, 128, dtype=np.int64)
    x, r = codes[:, None] - zm, codes[None, :] - zr
    common = 2 * max(sx, sr)
    left = _double(x << 20, sx / common)
    right = _double(r << 20, sr / common)
    target = np.clip(_double(left + right, common / ((1 << 20) * sy)) + zy, -128, 127)
    lm, ls = _scale(sx / sy)
    rm, rs = _scale(sr / sy)
    a, b = _operand(x, lm, ls), _operand(r, rm, rs)

    def exact(u, v):
        return np.array_equal(np.clip(_round(u + v, _ONE) + zy, -128, 127), target)

    if exact(a, b):
        return lm, ls, rm, rs | ADD16
    alt = _fit(r, rm, rs, a, target, zy)
    if alt is not None and exact(a, _operand(r, alt, rs)):
        return lm, ls, alt, rs | ADD16
    alt = _fit(x, lm, ls, b, target, zy)
    if alt is not None and exact(_operand(x, alt, ls), b):
        return alt, ls, rm, rs | ADD16
    raise ValueError("No verified ADD16 coefficients found for this quantization domain")


def compile_add16(descriptors, domains):
    """Return a v2 stream. Map launch indices to (lhs, rhs, output) scales.

    For a fused residual, the LHS is the saturated convolution result and
    the RHS is the shortcut. Each selected command must be an ADD, EW ADD
    or a convolution with F_ADD. All other descriptor fields are preserved.
    """
    commands = bytearray(descriptors)
    if len(commands) % DESC_FIELDS.size:
        raise ValueError("Expected whole descriptors")
    for i, scales in domains.items():
        if not isinstance(i, Integral) or not 0 <= i < len(commands) // DESC_FIELDS.size:
            raise ValueError("Invalid launch index")
        pos = int(i) * DESC_FIELDS.size
        d = DESC_FIELDS.unpack_from(commands, pos)
        op = d[0] & 255
        if not (op == ADD or (op == EW and d[12] & 7 == 0) or (op in CONVOLUTIONS and d[0] & F_ADD)):
            raise ValueError(f"Expected ADD at command {i}")
        sx, sr, sy = scales
        result = add16_scales(sx, sr, sy, *d[17:20])
        DESC_FIELDS.pack_into(commands, pos, *d[:23], *result)
    return encode(bytes(commands))
