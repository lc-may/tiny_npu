"""Static spatial reductions on signed INT8 HWC tensors in physical NHWC4 order.

    stream, params = compile_reduction("REDUCE_MIN", (23, 19, 8), axes=(0, 1))

Load the input at A and params (when nonempty) at BASE. The result at B
keeps reduced axes of length one. Multi-pass operations also use slot C.
"""

from numbers import Integral
from struct import pack
from typing import NamedTuple

from ...v1.abi import (
    A,
    B,
    BASE,
    C,
    DESC_FIELDS,
    DW,
    F_WINDOW,
    GAP,
    I32_MAX,
    LUT,
    MAXPOOL,
    PW,
    SCRATCH,
    SCRATCH_BYTES,
    SDRAM_SIZE,
    SLOT_BYTES,
    npu_header,
)
from ..isa import encode


class Reduction(NamedTuple):
    stream: bytes
    params: bytes


def _integer(n):
    return isinstance(n, Integral) and not isinstance(n, bool)


def _axes(axes):
    values = (axes,) if _integer(axes) else axes
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError("Expected H, W or both spatial axes")
    if any(not _integer(i) or i not in (-3, -2, 0, 1) for i in values):
        raise ValueError("Only HWC spatial axes 0 and 1 are supported")
    normalized = {int(i) % 3 for i in values}
    if len(normalized) != len(values):
        raise ValueError("Repeated reduction axis")
    return normalized


def _windows(h, w, oh, ow):
    """Every input contributes. Overlap at odd lengths is safe for extrema."""
    # Both axes share a stride. Use stride one to preserve a non-unit axis.
    stride = 2 if oh == ow == 1 else 1

    def kernel(n, target):
        if n == target:
            return 1
        if stride == 1 or n <= 5:
            return min(n, 5)
        return 2 + n % 2

    while True:
        kh, kw = kernel(h, oh), kernel(w, ow)
        nh, nw = (h - kh) // stride + 1, (w - kw) // stride + 1
        yield h, w, nh, nw, stride, (kh << 8) | kw
        h, w = nh, nw
        if (h, w) == (oh, ow):
            break


def _extrema(kind, shape, target, zero, x, y, base):
    h, w, c = shape
    oh, ow = target
    # ~q == -1-q reverses signed order bijectively, including -128 and 127.
    minimum = kind == "REDUCE_MIN"
    params = bytes(range(255, -1, -1)) if minimum else b""
    z = ~zero if minimum else zero
    steps = [
        (MAXPOOL, hi, wi, ho, wo, stride, kernel, z, z)
        for hi, wi, ho, wo, stride, kernel in _windows(h, w, oh, ow)
    ]
    if minimum:
        steps.insert(0, (LUT, h, w, h, w, 1, 0, zero, z))
        steps.append((LUT, oh, ow, oh, ow, 1, 0, z, zero))
    scratch = next(slot for slot in (A, B, C) if slot not in (x, y))
    desc = bytearray()
    for index, (op, hi, wi, ho, wo, stride, kernel, zx, zy) in enumerate(steps):
        dst = y if (len(steps) - index) % 2 else scratch
        table = base if op == LUT else 0
        desc.extend(
            DESC_FIELDS.pack(
                npu_header(op, stride),
                x,
                0,
                dst,
                table,
                table,
                hi,
                wi,
                c,
                c,
                ho,
                wo,
                0,
                0,
                0,
                0,
                zx,
                zy,
                0,
                zy,
                -128,
                127,
                0,
                kernel,
                0,
                0,
                0,
            )
        )
        x = dst
    return bytes(desc), params


def _sum(shape, target, zx, zy, mul, shift, x, y, base):
    h, w, c = shape
    oh, ow = target
    kh, kw = h // oh, w // ow
    if kh <= 8 and kw <= 8:
        # One VALID depthwise kernel. Never round or clamp partial sums.
        header = npu_header(DW, flags=F_WINDOW)
        window = ((kh - 1) << 4) | (kw - 1)
        ci = co = c
        weights = bytes([1]) * (kh * kw * c)
    else:
        # A row (W), all rows (H), or the entire image (HW) can be read
        # as one PW input vector. For H the output vector spans W*C lanes.
        # In each case source lane k contributes only to output k mod co.
        ci, co = kh * w * c, ow * c
        if ci > 1280:
            raise ValueError("SUM requires a window up to 8x8 or a packed axis of at most 1280 bytes")
        header, window = npu_header(PW), 0
        h = oh
        w = ow = 1
        weights = bytearray(ci * co)
        for k in range(ci):
            lane = k % co
            weights[(lane // 4) * ci * 4 + 4 * k + lane % 4] = 1
    qparams = pack("<iII", 0, mul, shift) * co
    desc = DESC_FIELDS.pack(
        header,
        x,
        0,
        y,
        base,
        base + len(weights),
        h,
        w,
        ci,
        co,
        oh,
        ow,
        0,
        0,
        0,
        0,
        zx,
        zy,
        0,
        zy,
        -128,
        127,
        window,
        0,
        0,
        0,
        0,
    )
    return desc, bytes(weights) + qparams


def compile_reduction(
    kind, shape, axes=(0, 1), *, zero=0, output_zero=None, multiplier=1, shift=0, x=A, y=B, base=BASE
):
    """Compile REDUCE_MAX, REDUCE_MIN, SUM or full-window INT8 AVERAGE_POOL_2D.

    Physical C must be a multiple of four. Average pooling requires identical
    input/output quantization, no padding and no fused activation. Round the
    mean of signed codes, preserving the external scale and zero point. A
    centered MEAN has different tie behavior and must not use this lowering.

    Extrema preserve quantization. SUM returns clip_i8(output_zero +
    round_away_from_zero_at_ties(sum(q - zero) * multiplier / 2**shift)).
    The default output zero point is the input zero point. SUM requires one
    exact dot product per result and rejects larger windows. All three main
    slots must be available for a multi-launch graph. Input x stays intact.
    """
    axes = _axes(axes)
    if not isinstance(shape, (tuple, list)) or len(shape) != 3 or not all(map(_integer, shape)):
        raise ValueError("Expected static integer HWC dimensions")
    h, w, c = map(int, shape)
    if not (1 <= h <= 224 and 1 <= w <= 224 and 4 <= c <= 1280 and c % 4 == 0 and h * w * c <= SLOT_BYTES):
        raise ValueError("Expected H,W in 1..224 and aligned C in 4..1280 fitting one slot")
    if output_zero is None:
        output_zero = zero
    if not all(map(_integer, (zero, output_zero, multiplier, shift, x, y, base))):
        raise ValueError("Expected integer quantization fields and byte addresses")
    if not (
        -128 <= zero <= 127 and -128 <= output_zero <= 127 and 0 <= multiplier <= I32_MAX and 0 <= shift <= 31
    ):
        raise ValueError("Invalid INT8 domain or requantization parameters")

    def available(addr, length):
        # The single-launch GAP needs no temporary tensors. P7 can place
        # its input in one of the extended 64 KiB slots after the list.
        return addr in (A, B, C) or (
            kind == "AVERAGE_POOL_2D"
            and length <= SCRATCH_BYTES
            and SCRATCH <= addr < BASE + SDRAM_SIZE
            and (addr - SCRATCH) % SCRATCH_BYTES == 0
        )

    if x == y or not available(x, h * w * c) or not available(y, c) or base % 4 or not BASE <= base < A:
        raise ValueError("Expected distinct tensor slots and an aligned address in parameter bank one")
    target = (1 if 0 in axes else h, 1 if 1 in axes else w)
    if kind == "AVERAGE_POOL_2D":
        if axes != {0, 1} or output_zero != zero or multiplier != 1 or shift:
            raise ValueError("Global INT8 average pooling requires HW and the same quantization domain")
        # GAP rounds mean(q - zx) before adding zy. Both hardware offsets
        # must be zero here, even when the tensor zero point is nonzero.
        desc = DESC_FIELDS.pack(
            npu_header(GAP), x, 0, y, 0, 0, h, w, c, c, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, -128, 127, 0, 0, 0, 0, 0
        )
        params = b""
    elif kind in ("REDUCE_MAX", "REDUCE_MIN"):
        if output_zero != zero or multiplier != 1 or shift:
            raise ValueError("Extrema require identical input and output quantization")
        desc, params = _extrema(kind, (h, w, c), target, int(zero), x, y, base)
    elif kind == "SUM":
        desc, params = _sum((h, w, c), target, zero, output_zero, multiplier, shift, x, y, base)
    else:
        raise ValueError(f"Unsupported reduction {kind!r}")
    if base + len(params) > A:
        raise ValueError("Reduction parameters exceed bank one")
    return Reduction(encode(desc), params)
