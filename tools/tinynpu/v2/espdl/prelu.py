"""Single-launch PReLU using a sign-selected 1x1 depthwise scale."""

import numpy as np

from ...v1 import abi
from . import weights


MARKER = 0x0050524C  # D15, valid only for an unmodified unit-stride 1x1 DW window.


def lower(compiler, n, x, y, d):
    """Return False without emitting anything if the exact scales do not fit."""
    slopes = weights.prelu(compiler.g, n).astype(np.int64)
    alpha = compiler.exp(n.inputs[1])
    shape = compiler.shapes[x]
    if compiler.g.shapes[n.inputs[0]] != compiler.g.shapes[y] or abi.align4(len(slopes)) != shape[-1]:
        raise ValueError(f"{n.name}: PReLU must preserve the input shape")

    # With W=2**k the MAC sign is the sign of x. Both branches share
    # one shift. The positive scale is 2**(-d), the negative scale is
    # slope * 2**(alpha-d). S3 uses the Q31 high product with no second
    # shift to round exact ties up. P4 uses the ordinary ties-away path.
    s3 = compiler.target == "s3"
    for k in range(6, -1, -1):
        shift = 31 if s3 else max(0, k + d, k + d - alpha)
        pos = shift - k - d
        neg = pos + alpha
        if shift > 31 or min(pos, neg) < 0 or max(pos, neg) > 30:
            continue
        multipliers = slopes << neg
        if multipliers.min() >= -(1 << 30) and multipliers.max() < (1 << 30):
            break
    else:
        return False

    # D12 is unsigned. Negative-branch multipliers use signed 31-bit
    # two's complement so that the existing qparam bit 31 guard stays live.
    channels = shape[-1]
    kernel = np.zeros(channels, dtype=np.int8)
    kernel[: len(slopes)] = 1 << k
    params = np.zeros((channels, 3), dtype="<u4")
    params[: len(slopes), 1] = multipliers & abi.I32_MAX
    params[: len(slopes), 2] = 32 if s3 else shift
    address = abi.BASE + len(compiler.params)
    compiler.params.extend(kernel.tobytes())
    compiler.params.extend(params.tobytes())
    compiler.emit(
        abi.DW,
        x,
        y,
        shape,
        flags=abi.F_WINDOW,
        w=address,
        q=address + channels,
        scales=(1 << pos, 0, 0, MARKER),
    )
    return True
