"""Opt in to v2 per-channel double rounding on an existing INT8 graph.

Pass the original (uncompressed) 64-byte descriptors and immutable parameter
banks, plus a mapping from zero-based launch indices to effective scales
sx * sw[channel] / sm. For fused residuals sm is the intermediate scale
before ADD. Keep synthetic sampling, FC and JOIN scales unchanged.
"""

from math import floor, frexp, isfinite
from numbers import Integral, Real
from struct import Struct
from typing import NamedTuple

from ...v1.abi import A, BASE, CONVOLUTIONS, DESC_FIELDS, GAP, LIST, PARAM2, WEIGHTED, align4
from ..isa import encode

Q31 = 1 << 5
_RECORD = Struct("<iII")


class Program(NamedTuple):
    stream: bytes
    params: bytes
    params2: bytes


def normalized_multiplier(scale):
    """Return a positive Q31 mantissa and a shift word with bit 5 set.

    A scale requiring an exponent outside [-31, 0] after rounding cannot
    use this mode. No left shift, clipping or underflow substitution.
    """
    if not isinstance(scale, Real) or not isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive finite scale")
    fraction, exponent = frexp(scale)
    multiplier = floor(fraction * (1 << 31) + 0.5)
    if multiplier == 1 << 31:
        multiplier >>= 1
        exponent += 1
    if not -31 <= exponent <= 0:
        raise ValueError("Normalized Q31 requires a right shift in 0..31")
    return multiplier, Q31 | -exponent


def compile_q31(descriptors, params, ratios, *, params2=b"", raw_gap=()):
    """Return (v2 stream, bank at BASE, bank at PARAM2) without changing inputs.

    The source graph must already be valid with dedicated channel records.
    Supply one scale or a sequence of Cout scales per selected convolution.
    Optional raw_gap is a set of GAP indices implementing same-domain INT8
    AVERAGE_POOL_2D. The caller checks that both tensor scales agree. Zeroing
    both local offsets makes half ties round away from the signed code zero
    while the following operation still uses the real tensor zero point.
    """
    commands = bytearray(descriptors)
    if len(commands) % DESC_FIELDS.size or len(params) > A - BASE or len(params2) > LIST - PARAM2:
        raise ValueError("Invalid descriptor or constant bank size")
    banks = {BASE: bytearray(params), PARAM2: bytearray(params2)}
    rows = list(DESC_FIELDS.iter_unpack(commands))
    raw_gap = set(raw_gap)
    selected = set(ratios) | raw_gap
    if any(not isinstance(i, Integral) or not 0 <= i < len(rows) for i in selected):
        raise ValueError("Invalid command index")
    occupied = set()
    for i, d in enumerate(rows):
        op, addr, co = d[0] & 255, d[5], d[9]
        if i in raw_gap:
            if op != GAP or d[16] != d[19]:
                raise ValueError("Expected a same-domain GAP")
            DESC_FIELDS.pack_into(commands, i * DESC_FIELDS.size, *d[:16], 0, 0, d[18], 0, *d[20:])
        if i in ratios and op not in CONVOLUTIONS:
            raise ValueError(f"Expected convolution at command {i}")
        if op not in WEIGHTED:
            continue
        base = PARAM2 if addr >= PARAM2 else BASE
        off = addr - base
        end = off + align4(co) * _RECORD.size
        if not co or off < 0 or off % 4 or end > len(banks[base]):
            raise ValueError(f"Invalid channel table at command {i}")
        words = range(addr, base + end, 4)
        if not occupied.isdisjoint(words):
            raise ValueError("Shared channel tables require separate copies before conversion")
        occupied.update(words)
        if i not in ratios:
            continue
        scales = ratios[i]
        scales = [scales] * co if isinstance(scales, Real) else tuple(scales)
        if len(scales) != co:
            raise ValueError(f"Expected {co} effective scales at command {i}")
        for c, scale in enumerate(scales):
            pos = off + c * _RECORD.size
            bias, _, _ = _RECORD.unpack_from(banks[base], pos)
            _RECORD.pack_into(banks[base], pos, bias, *normalized_multiplier(scale))
    return Program(encode(bytes(commands)), bytes(banks[BASE]), bytes(banks[PARAM2]))
