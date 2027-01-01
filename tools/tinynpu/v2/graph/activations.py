"""Compile fixed-domain INT8 unary functions into a single v2 LUT launch.

    stream, params = compile_activation("ELU", (8, 8, 16), (1/16, 0), (1/32, -10))

Shapes are physical HWC with four-channel alignment. Each domain is
(scale, signed zero point). QUANTIZE requantizes INT8 to INT8. These tables
implement mathematical functions with TinyNPU rounding, independent of any
particular framework's approximations.
"""

import math
from numbers import Integral, Real
from typing import NamedTuple

from ...v1.abi import A, B, BASE, C, DESC_FIELDS, LUT, SLOT_BYTES, npu_header
from ..isa import encode

KINDS = ("ELU", "EXP", "GELU", "LOG", "PRELU", "QUANTIZE", "RSQRT")


class Activation(NamedTuple):
    stream: bytes
    params: bytes


def _domain(domain):
    scale, zero = domain
    if not isinstance(scale, Real) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite positive quantization scale")
    if not isinstance(zero, Integral) or not -128 <= zero <= 127:
        raise ValueError("Expected a signed INT8 zero point")
    return float(scale), int(zero)


def _value(kind, x, alpha):
    if kind == "PRELU":
        return alpha * x if x < 0 else x
    if kind == "ELU":
        return alpha * math.expm1(x) if x < 0 else x
    if kind == "EXP":
        try:
            return math.exp(x)
        except OverflowError:
            return math.inf
    if kind == "GELU":
        return 0.5 * x * math.erfc(-x / math.sqrt(2))
    if kind == "LOG":
        return math.log(x) if x else -math.inf
    if kind == "RSQRT":
        return 1 / math.sqrt(x) if x else math.inf
    return x  # QUANTIZE


def activation_lut(kind, input_domain, output_domain, *, alpha=None) -> bytes:
    """Return the 256-byte table or 16 consecutive channel tables.

    PRELU needs a constant scalar slope or 16 slopes. ELU defaults to alpha=1.
    GELU uses the Gaussian CDF. LOG and RSQRT require nonnegative inputs
    (zero point -128), mapping zero to -128 and +127 respectively.
    """
    if not isinstance(kind, str) or kind.upper() not in KINDS:
        raise ValueError(f"Unknown activation {kind}")
    kind = kind.upper()
    sx, zx = _domain(input_domain)
    sy, zy = _domain(output_domain)
    if kind in ("LOG", "RSQRT") and zx != -128:
        raise ValueError(f"{kind} requires nonnegative inputs")
    if kind == "ELU" and alpha is None:
        alpha = 1.0
    if kind in ("ELU", "PRELU"):
        if alpha is None:
            raise ValueError("PRELU needs a constant slope")
        slopes = (alpha,) if isinstance(alpha, Real) else tuple(alpha)
        if len(slopes) != 1 and not (kind == "PRELU" and len(slopes) == 16):
            raise ValueError("Expected one slope or 16 PRELU slopes")
        if any(not isinstance(v, Real) or not math.isfinite(v) for v in slopes):
            raise ValueError("Expected finite slopes")
    elif alpha is not None:
        raise ValueError(f"{kind} has no alpha parameter")
    else:
        slopes = (1.0,)

    table = bytearray()
    for slope in slopes:
        # The hardware indexes by the raw two's-complement byte.
        for byte in range(256):
            x = ((byte if byte < 128 else byte - 256) - zx) * sx
            if not math.isfinite(x):
                raise ValueError("Input scale overflows the decoded INT8 range")
            ratio = _value(kind, x, float(slope)) / sy
            # Bound before rounding to handle saturation and the endpoints at zero.
            ratio = max(-128 - zy, min(127 - zy, ratio))
            mag = math.floor(abs(ratio) + 0.5)
            table.append((zy + (-mag if ratio < 0 else mag)) & 255)
    return bytes(table)


def _mode(params, channels):
    if len(params) == 256:
        return 0
    if channels != 16:
        raise ValueError("Per-channel PRELU requires exactly 16 channels")
    return 16


def emit_activation(ctx, kind, x, y, *, alpha=None, domain=None):
    """Add a LUT to a LoweringContext before compile_ir and v2 ISA encoding.

    The graph supplies the input domain and shape. The output uses the
    calibrated domain of y unless an explicit domain is provided.
    """
    shape = ctx.shape(x)
    if ctx.shape(y) != shape:
        raise ValueError("An activation must preserve the input shape")
    domain = ctx.calibration(y) if domain is None else domain
    params = activation_lut(kind, ctx.domain(x), domain, alpha=alpha)
    mode = _mode(params, ctx.dims(x)[2])
    ctx.emit(LUT, x, y, shape, domain=domain, table=params, scales=(mode, 0, 0, 0))


def compile_activation(kind, shape, input_domain, output_domain, *, alpha=None, x=A, y=B, table=BASE):
    """Return (stream, params). Load params at table and the input at x.

    For a longer graph assign distinct A/B/C slots to x and y and reserve
    space in the first constant bank. Combine the decoded launches with the
    rest of the graph before encoding the final stream.
    """
    h, w, channels = shape
    if any(not isinstance(n, Integral) for n in (h, w, channels)):
        raise ValueError("Expected integer HWC dimensions")
    h, w, channels = int(h), int(w), int(channels)
    if not (1 <= h <= 224 and 1 <= w <= 224 and 4 <= channels <= 1280 and channels % 4 == 0):
        raise ValueError("Expected H,W in 1..224 and a multiple of four channels in 4..1280")
    if any(not isinstance(n, Integral) for n in (x, y, table)):
        raise ValueError("Expected integer byte addresses")
    if x == y or x not in (A, B, C) or y not in (A, B, C) or h * w * channels > SLOT_BYTES:
        raise ValueError("Expected two distinct main slots large enough for the tensor")
    input_domain, output_domain = tuple(input_domain), tuple(output_domain)
    params = activation_lut(kind, input_domain, output_domain, alpha=alpha)
    if table % 4 or not BASE <= table <= A - len(params):
        raise ValueError("LUT must fit the first parameter bank and be word-aligned")
    mode = _mode(params, channels)
    dims = h, w, channels, channels, h, w
    zeros = input_domain[1], output_domain[1], 0, output_domain[1]
    desc = DESC_FIELDS.pack(
        npu_header(LUT), x, 0, y, table, table, *dims, 0, 0, 0, 0, *zeros, -128, 127, 0, mode, 0, 0, 0
    )
    return Activation(encode(desc), params)
