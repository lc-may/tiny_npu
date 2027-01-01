"""Compile fixed-shape INT8 algebra to TinyNPU v2 command streams.

Each function returns (stream, params). Load parameters at BASE, the input
at A and the second SquaredDifference operand at C. Read the output from B.
Every physical row has its final dimension padded to a multiple of four.
Domains are (scale, signed zero point).

    stream, params = compile_batch_matmul(
        (2, 8, 3), [[1, -1], [5, 3], [-8, 2]], (1/16, 0), (1/32, 5),
        weight_scales=[1/8, 1/4],
    )

This maps two batches of eight rows with three valid input channels and
two valid output channels to two [2,8,4] physical tensors.
"""

from fractions import Fraction
from numbers import Integral, Real
import struct
from typing import NamedTuple

from ...v1.abi import (
    A,
    B,
    BASE,
    C,
    DESC_FIELDS,
    EW,
    EW_MODES,
    I32_MAX,
    LUT,
    PW,
    SCRATCH,
    SCRATCH_BYTES,
    SLOT_BYTES,
    align4,
    npu_header,
)
from ...v1.quantization import fixed_ratio
from ..isa import encode
from .activations import _domain


class Program(NamedTuple):
    stream: bytes
    params: bytes


def _shape(shape):
    h, w, c = shape
    if any(not isinstance(n, Integral) for n in (h, w, c)):
        raise ValueError("Expected integer dimensions")
    h, w, c = int(h), int(w), int(c)
    if not (1 <= h <= 224 and 1 <= w <= 224 and 1 <= c <= 1280):
        raise ValueError("Expected H,W in 1..224 and C in 1..1280")
    if h * w * align4(c) > SLOT_BYTES:
        raise ValueError("Tensor exceeds the main slot")
    return h, w, c


def _descriptor(op, shape, co, addresses, zeros, *, mode=0, scales=(0, 0, 0, 0)):
    h, w, ci = shape
    dims = h, w, ci, co, h, w
    return DESC_FIELDS.pack(npu_header(op), *addresses, *dims, mode, 0, 0, 0, *zeros, -128, 127, 0, *scales)


def compile_batch_matmul(shape, rhs, input_domain, output_domain, *, weight_scales=1.0, bias=None):
    """Lower [M,K] or [batch,M,K] times a shared constant [K,N] to PW.

    batch and M occupy H and W (1..224). K and N are 1..1280. Supply signed
    INT8 weights with zero point 0, a scalar or N positive weight scales,
    and optionally N INT32 biases in accumulator units. Each channel uses
    TinyNPU fixed_ratio(sx * sw[n] / sy). Input padding is ignored. Output
    lanes beyond N hold the output zero point. No dynamic or transposed RHS.
    """
    shape = tuple(shape)
    h, w, k = _shape((1, *shape) if len(shape) == 2 else shape)
    try:
        matrix = tuple(tuple(row) for row in rhs)
    except TypeError as exc:
        raise ValueError("Expected one shared K by N matrix") from exc
    if len(matrix) != k:
        raise ValueError("Expected one shared K by N matrix")
    n = len(matrix[0])
    _shape((h, w, n))
    if any(len(row) != n for row in matrix):
        raise ValueError("Inconsistent matrix row sizes")
    if any(not isinstance(v, Integral) or not -128 <= v <= 127 for row in matrix for v in row):
        raise ValueError("Expected signed INT8 weights")
    sx, zx = _domain(input_domain)
    sy, zy = _domain(output_domain)
    scales = [weight_scales] * n if isinstance(weight_scales, Real) else tuple(weight_scales)
    biases = [0] * n if bias is None else tuple(bias)
    if len(scales) != n or len(biases) != n:
        raise ValueError("Expected one weight scale and bias per output channel")

    ci, co = align4(k), align4(n)
    weights = bytearray(ci * co)
    records = bytearray(12 * co)
    max_x = max(128 + zx, 127 - zx)
    for j, (sw, b) in enumerate(zip(scales, biases)):
        sw, _ = _domain((sw, 0))
        if not isinstance(b, Integral):
            raise ValueError("Expected integer biases")
        # Physical weights are [N/4, K, lane]. The untouched tail is zero.
        start = (j // 4) * ci * 4 + j % 4
        column = [int(row[j]) for row in matrix]
        weights[start : start + k * 4 : 4] = bytes(v & 255 for v in column)
        bound = abs(int(b)) + max_x * sum(map(abs, column))
        if bound > I32_MAX:
            raise ValueError("Possible INT32 bias addition overflow")
        mul, shift = fixed_ratio(sx * sw / sy, bound)
        struct.pack_into("<iII", records, 12 * j, int(b), mul, shift)
    addresses = A, 0, B, BASE, BASE + ci * co
    desc = _descriptor(PW, (h, w, ci), co, addresses, (zx, zy, 0, zy))
    return Program(encode(desc), bytes(weights + records))


def compile_reduce_sum(shape, input_domain, output_domain):
    """Sum the logical channels of each [H,W,C] pixel into lane 0 of [H,W,4].

    The other three bytes are the output zero point. Spatial axes are retained.
    """
    h, w, c = _shape(shape)
    return compile_batch_matmul((h, w, c), [(1,)] * c, input_domain, output_domain)


def compile_squared_difference(shape, input_domain, rhs_domain, output_domain):
    """Lower equal-shape and equal-domain INT8 operands to EW SUB and LUT.

    HWC inputs need aligned C and at most 64 KiB for the intermediate.
    Accept only domains where clipping any difference to [-128,127] leaves
    the final quantized square unchanged.
    """
    h, w, c = dims = _shape(shape)
    if c % 4 or h * w * c > SCRATCH_BYTES:
        raise ValueError("Expected aligned HWC fitting one scratch slot")
    sx, zx = _domain(input_domain)
    if (sx, zx) != _domain(rhs_domain):
        raise ValueError("SquaredDifference requires identical input scales and zero points")
    sy, zy = _domain(output_domain)
    factor = Fraction(sx) ** 2 / Fraction(sy)

    def square(d):
        q = (2 * d * d * factor.numerator + factor.denominator) // (2 * factor.denominator)
        return min(127, q + zy)

    # Every clipped magnitude is >=127. Prove saturation at the smaller
    # endpoint using the exact ratio of the supplied binary floating scales.
    if square(127) != 127:
        raise ValueError("An intermediate INT8 difference could alter the quantized square")
    params = bytes(square(i if i < 128 else i - 256) & 255 for i in range(256))
    sub = _descriptor(
        EW, dims, c, (A, C, SCRATCH, 0, 0), (zx, zx, zx, 0), mode=EW_MODES["Sub"], scales=(1, 0, 1, 0)
    )
    lut = _descriptor(LUT, dims, c, (SCRATCH, 0, B, BASE, BASE), (0, zy, 0, zy))
    return Program(encode(sub + lut), params)
