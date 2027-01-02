"""Search both ADD16 coefficients when fitting only one leaves rounding errors."""

from functools import lru_cache

import numpy as np

from ...v1.abi import I32_MAX
from ..graph.add16 import ADD16, _ONE, _fit, _operand, _round, _scale
from .elementwise import _table


@lru_cache(maxsize=256)
def joint_scales(sx, sr, sy, zx, zr, zy):
    """Accept only candidates matching all 65536 LiteRT INT8 ADD pairs."""
    target = _table("ADD", (sx, zx), (sy, zy), (sr, zr)).astype("i8")
    codes = np.arange(256, dtype="u1").view("i1").astype("i8")
    x, r = codes[:, None] - zx, codes[None, :] - zr
    lm, ls = _scale(sx / sy)
    rm, rs = _scale(sr / sy)
    # Use the most constrained pairs to propose candidates cheaply. The
    # final comparison includes every pair, including both saturated ends.
    initial = _operand(x, lm, ls) + _operand(r, rm, rs)
    distance = np.abs(initial - (target - zy) * _ONE)
    ix, ir = np.where((distance >= _ONE // 2 - 128) & (distance <= _ONE // 2 + 128))
    if len(ix):
        for delta in range(32, 8193, 32):
            for left in (lm - delta, lm + delta):
                if not 0 < left <= I32_MAX:
                    continue
                lhs = _operand(x, left, ls)
                right = _fit(r[0, ir], rm, rs, lhs[ix, 0], target[ix, ir], zy)
                if right is None:
                    continue
                actual = np.clip(_round(lhs + _operand(r, right, rs), _ONE) + zy, -128, 127)
                if np.array_equal(actual, target):
                    return left, ls, right, rs | ADD16
    raise ValueError("No verified joint ADD16 coefficients found for this quantization domain")
