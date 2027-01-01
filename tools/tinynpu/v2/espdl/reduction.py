"""Exact signed INT8 spatial reductions on the v2 GAP divider."""

from math import gcd

from ...v1 import abi

MARKER = 0x00524544  # D15


def config(count, d, half_up=False):
    """Encode round(sum(x) * 2**(-d) / count), or return None if it won't fit."""
    if count <= 0:
        raise ValueError("Expected a positive divisor")
    numerator, divisor = 1 << max(-d, 0), count << max(d, 0)
    common = gcd(numerator, divisor)
    numerator //= common
    divisor //= common
    if divisor == 1 and numerator > 128:
        # Every nonzero result already clips to an INT8 limit.
        numerator = 128
    if numerator > 128 or divisor > 65535:
        return None
    return divisor | ((numerator.bit_length() - 1) << 16) | (int(half_up) << 19)


def lower(compiler, x, y, d, *, mean=True):
    """Emit a single GAP for an H,W reduction, returning False for fallback."""
    h, w, c = compiler.shapes[x]
    if (
        compiler.g.shapes[y] != (1, 1, 1, compiler.g.shapes[y][-1])
        or abi.align4(compiler.g.shapes[y][-1]) != c
    ):
        raise ValueError("Expected H,W reduction keeping spatial dimensions")
    if mean and d == 0 and compiler.target != "s3":
        compiler.emit(abi.GAP, x, y)
        return True
    code = config(h * w if mean else 1, d, compiler.target == "s3")
    if code is None:
        return False
    compiler.emit(abi.GAP, x, y, scales=(code, 0, 0, MARKER))
    return True
