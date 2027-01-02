"""Device-side layout and I/O operations for the existing A+B command set."""

from math import prod

import numpy as np

from ...v1 import abi
from ...v1.validation import require


def check_copies(copies, src_bytes, dst_bytes):
    """A relocatable MOVE group may never access a neighbouring saved tensor."""
    require(bool(copies), "Empty MOVE plan")
    for spec in copies:
        rows, width = spec["rows"], spec["width_words"]
        require(0 < rows <= 224 and 0 < width <= 320, "Invalid MOVE dimensions")
        for side, size in (("src", src_bytes), ("dst", dst_bytes)):
            start = spec.get(side + "_offset", 0)
            span = (width - 1) * spec.get(side + "_inner", 1)
            rise = (rows - 1) * (span + spec[side + "_outer"])
            require(
                start + min(0, span) + min(0, rise) >= 0 and start + max(0, span) + max(0, rise) < size // 4,
                "MOVE crosses a logical tensor boundary",
            )


def move_descriptors(copies, src, dst):
    from ..espdl.native import move_step

    for args in copies:
        yield move_step(**args, src=src, dst=dst).pack()


def transpose_hw(h, w, channels):
    """Exchange H/W for a single NHWC4 channel word per pixel."""
    require(1 <= channels <= 4 and max(h, w) <= 224, "Unsupported transpose tile")
    return transpose_words(h, w)


def transpose_words(height, width):
    """Transpose a matrix of 32-bit words, breaking large signed back-strides."""
    require(1 <= width <= 32767 and height > 0, "Invalid MOVE transpose pitch")
    # Read a source column vertically. The outer delta starts at its last word.
    block = min(320, 1 + 32768 // width)
    for_column = []
    for col in range(0, width, 224):
        for row in range(0, height, block):
            n = min(block, height - row)
            for_column.append(
                dict(
                    rows=min(224, width - col),
                    width_words=n,
                    src_inner=width,
                    src_outer=1 - (n - 1) * width,
                    dst_outer=height - n + 1,
                    src_offset=row * width + col,
                    dst_offset=col * height + row,
                )
            )
    return for_column


def vector_grid(groups):
    for width in range(min(groups, 224), 0, -1):
        if groups % width == 0 and groups // width <= 224:
            return groups // width, width
    raise ValueError("No legal rectangular grid for this vector count")


def dequantize(emit, temp, copy, x, y, dims, scale, zero, flags):
    """Expand four INT8 codes to four little-endian IEEE binary32 results.

    PW repeats each lane four times using exact unit coefficients. LUT16
    supplies the four bytes of each result in the output's own affine domain.
    """
    pixels, channels = prod(dims[:-1]), dims[-1]
    pitch = abi.align4(channels)
    require(pixels * pitch * 4 <= abi.SLOT_BYTES, "Dequantized output exceeds one slot")
    h, w = vector_grid(pixels * pitch // 4)
    lanes = np.repeat(np.eye(4, dtype="i1"), 4, axis=0)
    weight = lanes.reshape(4, 4, 4).transpose(0, 2, 1).tobytes()
    params = np.tile(np.array([0, 1, 0], "<i4"), (16, 1)).tobytes()
    codes = np.arange(256, dtype="u1").view("i1").astype("<f4")
    values = ((codes - zero) * np.float32(scale)).astype("<f4")
    require(np.isfinite(values).all(), "Non-finite output in dequantization table")
    table = np.tile(values.view("u1").reshape(256, 4).T, (4, 1)).tobytes()
    vec = temp()
    wide = (h, w, 16)
    emit(abi.PW, x, vec, (h, w, 4), wide, 0, 0, record=(weight, params))
    # A vector tail can simply be excluded from the output byte count.
    compact = channels != pitch and pixels > 1
    raw = temp() if compact else y
    emit(abi.LUT, vec, raw, wide, wide, 0, 0, record=(table, b""), scales=(16, 0, 0, 0))
    if compact:
        # One word per float. Remove the padding on the device, per pixel.
        copies = []
        for row in range(0, pixels, 224):
            for offset in range(0, channels, 320):
                n = min(320, channels - offset)
                copies.append(
                    dict(
                        rows=min(pixels - row, 224),
                        width_words=n,
                        src_outer=pitch - n + 1,
                        dst_outer=channels - n + 1,
                        src_offset=row * pitch + offset,
                        dst_offset=row * channels + offset,
                    )
                )
        copy(raw, y, wide, (1, pixels, channels * 4), copies)
    flags["dequantize_lut"] += 1
