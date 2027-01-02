"""Decompose multi-input channel joins and large max pools into v2 operators."""

import numpy as np

from ...v1 import abi
from ...v1.validation import require


def concatenate(emit, temp, inputs, y, h, w, z, flags):
    """Concatenate physical words, then compact only if there are interior tails."""
    require(len(inputs) >= 2, "Expected at least two concatenation inputs")
    physical = sum(abi.align4(n) for _, n in inputs)
    logical = sum(n for _, n in inputs)
    require(physical <= 1280, "Padded join exceeds the v2 channel limit")
    compact = any(n % 4 for _, n in inputs[:-1])
    prior, n = inputs[0]
    width = abi.align4(n)
    for i, (rhs, n) in enumerate(inputs[1:], 1):
        new_width = width + abi.align4(n)
        dst = y if i == len(inputs) - 1 and not compact else temp()
        emit(abi.CONCAT, prior, dst, (h, w, width), (h, w, new_width), z, z, rhs=rhs, zr=z)
        width, prior = new_width, dst
    if len(inputs) > 2:
        flags["multi_concat"] += 1
    if not compact:
        return
    # Interior NHWC4 padding may contain arbitrary values. Select the logical
    # lanes using a sparse PW whose unit coefficients preserve raw signed codes.
    co = abi.align4(logical)
    weights = np.zeros((co, physical), dtype="i1")
    src = dst = 0
    for _, n in inputs:
        lanes = np.arange(n)
        weights[dst + lanes, src + lanes] = 1
        src += abi.align4(n)
        dst += n
    record = (
        weights.reshape(-1, 4, physical).transpose(0, 2, 1).tobytes(),
        np.tile(np.asarray([0, 1, 0], "<i4"), (co, 1)).tobytes(),
    )
    emit(abi.PW, prior, y, (h, w, physical), (h, w, co), 0, 0, record=record)
    flags["compact_concat"] += 1


def pyramid_pool(emit, temp, source, y, dims, z, kernel, cache, aliases, flags):
    """A chain of centered stride-one 5x5 max pools adds two pixels of radius per stage."""
    require(kernel % 4 == 1 and kernel >= 5, "Unsupported pooling pyramid")
    # Once the radius spans both spatial dimensions, further stages are idempotent.
    kernel = min(kernel, 1 + 4 * max(1, max(dims[:2]) // 2))
    prior = source
    for size in range(5, kernel + 1, 4):
        key = (source, dims, z, size)
        if key not in cache:
            target = y if size == kernel else temp()
            emit(abi.MAXPOOL, prior, target, dims, dims, z, z, pad=(2, 2, 2, 2), scales=(0x0505, 0, 0, 0))
            cache[key] = target
        prior = cache[key]
    if prior != y:
        aliases[y] = prior
    if kernel > 5:
        flags["large_maxpool"] += 1
