"""Exact half-pixel INT8 bilinear resize by 2 using UP2, MOVE and DW."""

import numpy as np
from ethosu.vela.tflite.MirrorPadMode import MirrorPadMode

from ...v1 import abi as a
from ...v1.validation import require
from .layout import mirror_moves


def lower_half_pixel(emit, copy, temp, source, y, h, w, ci, flags):
    """Assumes the caller checked 2x, equal domains and disabled align_corners.

    After nearest-neighbor duplication, [1, 2, 1]/4 at an even index
    interpolates the previous and current sample with weights 1:3. At
    an odd index it interpolates the current and next sample with 3:1.
    Form the outer product so there is only one rounding, after both axes.
    One symmetric pixel on each side is exactly the clamped edge value.
    """
    require(ci % 4 == 0, "Half-pixel resize requires a packed channel count")
    doubled, padded = (2 * h, 2 * w, ci), (2 * h + 2, 2 * w + 2, ci)
    moves = mirror_moves(*doubled, (1, 1, 1, 1), MirrorPadMode.SYMMETRIC)
    up = temp()
    emit(a.UP2, source, up, (h, w, ci), doubled, 0, 0)
    halo = temp()
    copy(up, halo, doubled, padded, moves)
    taps = np.array([1, 2, 1], dtype="i1")
    weight = np.tile(np.outer(taps, taps).reshape(9, 1), (ci // 4, 4))
    # LiteRT divides the raw signed sum by 16, ties away from zero.
    # Centering around the tensor zero point changes negative half ties.
    # The plain shift avoids the two rounding stages of Q31.
    table = np.tile(np.array([0, 1, 4], "<i4"), (ci, 1))
    emit(
        a.DW,
        halo,
        y,
        padded,
        doubled,
        0,
        0,
        record=(weight.tobytes(), table.tobytes()),
        window=dict(kh=3, kw=3, sx=1, dy=1, dx=1),
    )
    flags["half_pixel_dw"] += 1
