"""Compile stable channel ArgMax over one signed INT8 HWC input.

    stream, params = compile_argmax((4, 8, 13))

Load params at BASE and the input at A with C padded to a multiple of
four. Padding bytes are ignored. Read H*W OC4 words at B. Each word is
[index, 0, 0, 0], with index an unsigned code in 0..127. This is an INT8
graph mapping, without a native LiteRT INT32 output tensor.
"""

from numbers import Integral
from struct import pack

from ...v1.abi import (
    A,
    B,
    BASE,
    C,
    DESC_FIELDS,
    EW,
    EW_MODES,
    F_RELU,
    PW,
    SCRATCH,
    SCRATCH_BYTES,
    align4,
    npu_header,
)
from ..isa import encode
from .algebra import Program


def compile_argmax(shape):
    """Return (stream, params) for the first maximum on the last axis.

    The channels share a positive scale and one zero point, so comparison
    uses raw signed codes. H and W are 1..224, logical C is 1..128.
    The largest pairwise maximum needs H*W*align4(ceil(C/2)) bytes in
    the first 64 KiB scratch slot for C > 1. A is preserved. B and C
    (the two remaining main slots) hold intermediate values.
    """
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 3
        or any(not isinstance(n, Integral) or isinstance(n, bool) for n in shape)
    ):
        raise ValueError("ArgMax requires a static integer HWC shape")
    h, w, channels = map(int, shape)
    if not (1 <= h <= 224 and 1 <= w <= 224 and 1 <= channels <= 128):
        raise ValueError("ArgMax requires H,W in 1..224 and C in 1..128")
    if channels > 1 and h * w * align4((channels + 1) // 2) > SCRATCH_BYTES:
        raise ValueError("The first pairwise maximum exceeds a 64 KiB scratch slot")

    desc, params = bytearray(), bytearray()

    def pw(x, y, ci, co, weight, *, complement=False):
        # Physical weight order is [output group, input channel, OC4 lane].
        addr = BASE + len(params)
        params.extend(
            weight(i, group + lane) & 255 for group in range(0, co, 4) for i in range(ci) for lane in range(4)
        )
        qaddr = BASE + len(params)
        params.extend(pack("<iII", int(complement), 1, 0) * co)
        flags = F_RELU if complement else 0
        desc.extend(
            DESC_FIELDS.pack(
                npu_header(PW, flags=flags),
                x,
                0,
                y,
                addr,
                qaddr,
                h,
                w,
                ci,
                co,
                h,
                w,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                0,
            )
        )

    def ew(x, rhs, y, c, *, equal=False):
        # SUB broadcasts the low byte of each pixel, adds one before
        # saturation and clips to [0,1]. MAX compares signed codes directly.
        mode = EW_MODES["Sub"] | (1 << 5) if equal else EW_MODES["Max"]
        flags = F_RELU if equal else 0
        desc.extend(
            DESC_FIELDS.pack(
                npu_header(EW, flags=flags),
                x,
                rhs,
                y,
                0,
                0,
                h,
                w,
                c,
                c,
                h,
                w,
                mode,
                0,
                0,
                0,
                0,
                0,
                0,
                int(equal),
                0,
                1,
                0,
                1,
                0,
                int(equal),
                0,
            )
        )

    if channels == 1:
        pw(A, B, 4, 4, lambda i, j: 0)
        return Program(encode(desc), bytes(params))

    # Duplicate the final valid channel for an odd pair. No padding
    # byte may become a candidate, even if all real inputs equal -128.
    src, valid = A, channels
    while valid > 1:
        pairs = (valid + 1) // 2
        ci, co = align4(valid), align4(pairs)
        for side, slot in enumerate((B, C)):
            pw(src, slot, ci, co, lambda i, j: i == min(2 * j + side, valid - 1))
        # Both projections have finished reading the previous maximum.
        ew(B, C, SCRATCH, co)
        src, valid = SCRATCH, pairs

    ci = align4(channels)
    ew(A, SCRATCH, B, ci, equal=True)
    # For valid i, e[i] = clip(x[i] - max + 1, 0, 1) is exactly the
    # equality indicator. Prefix output j is 1 until the first match,
    # then remains 0. The number of leading ones is the stable index.
    pw(B, C, ci, ci, lambda i, j: -int(i <= j and i < channels), complement=True)
    pw(C, B, ci, 4, lambda i, j: int(j == 0 and i < channels - 1))
    return Program(encode(desc), bytes(params))
