"""INT8 activation domains, per-output-channel weights and RTL fixed-point scales."""

import math

import numpy as np

from .abi import I32_MAX


def round_away(value):
    """Round half away from zero, consistently with tn_quant."""
    value = np.asarray(value, dtype=np.float64)
    return np.copysign(np.floor(np.abs(value) + 0.5), value)


def affine_range(low, high):
    """Per-tensor asymmetric signed INT8 activation quantizer."""
    low, high = float(low), float(high)
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        raise ValueError(f"Invalid calibration range [{low}, {high}]")
    low, high = min(low, 0.0), max(high, 0.0)
    if high == low:
        return 1.0, 0
    scale = (high - low) / 255.0
    zero = int(np.clip(-128 - round_away(low / scale), -128, 127))
    return scale, zero


def quantize_activation(values, scale, zero):
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite activation")
    return np.clip(round_away(values / scale) + zero, -128, 127).astype(np.int8)


def fixed_ratio(value, bound):
    """Fit a positive scale to the RTL's unsigned 31-bit multiplier, shift 0..31."""
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid fixed-point scale {value}")
    if value == 0 or bound == 0:
        return 0, 0
    for shift in range(31, -1, -1):
        scaled = value * (1 << shift)
        if not math.isfinite(scaled) or scaled >= I32_MAX + 0.5:
            continue
        mul = int(math.floor(scaled + 0.5))
        error = abs(value - mul / (1 << shift)) * bound
        # Bound the coefficient approximation before activation saturation.
        if error > 0.5 + 1e-7:
            raise ValueError(f"Scale {value:.9g} exceeds half-LSB coefficient error budget ({error:.4g})")
        return mul, shift
    raise ValueError(f"Scale {value:.9g} is outside TinyNPU multiplier range")


def quantize_weights(weights, bias, sx, sy, zx):
    """Symmetric signed INT8 per OC, INT32 bias, hardware requantization."""
    weights = np.asarray(weights, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64).reshape(-1)
    if weights.ndim != 2 or len(bias) != weights.shape[0]:
        raise ValueError("Invalid OC-major weights or bias")
    if not np.isfinite(weights).all() or not np.isfinite(bias).all():
        raise ValueError("Non-finite weights or bias")
    maximum = np.max(np.abs(weights), axis=1)
    # An all-zero kernel still has a bias. Use a scale derived from the
    # output quantizer so the bias retains precision without arbitrary SW=1.
    sw = np.where(maximum == 0, sy / (128.0 * sx), maximum / 127.0)
    w = np.clip(round_away(weights / sw[:, None]), -127, 127).astype(np.int8)
    b = round_away(bias / (sx * sw))
    if np.any(~np.isfinite(b)) or np.any(b < -I32_MAX) or np.any(b > I32_MAX):
        raise ValueError("INT32 bias overflow")
    b = b.astype(np.int64)
    max_x = max(abs(-128 - zx), abs(127 - zx))
    bounds = np.abs(b) + np.abs(w.astype(np.int64)).sum(axis=1) * max_x
    if np.any(bounds > I32_MAX):
        raise ValueError("Conservative INT32 convolution accumulator bound exceeded")
    rows = []
    for bi, weight_scale, bound in zip(b, sw, bounds):
        mul, shift = fixed_ratio(sx * float(weight_scale) / sy, int(bound))
        if (int(bound) * mul + (1 << shift) // 2) // (1 << shift) > I32_MAX - 128:
            raise ValueError("INT32 requantization bound exceeded")
        rows.append((int(bi), mul, shift))
    return w, np.asarray(rows, dtype=np.int64), sw


def clip_codes(limits, domain):
    """Map floating-point Clip bounds, including infinities, to signed INT8."""
    scale, zero = domain
    return tuple(
        int(np.clip(round_away(bound / scale) + zero, -128, 127))
        if math.isfinite(bound)
        else (-128 if bound < 0 else 127)
        for bound in limits
    )
