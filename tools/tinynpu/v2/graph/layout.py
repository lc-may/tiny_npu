"""Exact byte rearrangement for small static INT8 tensors on the v2.0 ABI.

The input is C-contiguous in the caller's axis order. A suffix becomes the
physical channel dimension. The unchanged prefix shares one gather matrix.
Use a direct CAT or SLICE where possible and otherwise one-hot PW weights.
This is useful for small feature maps. Check parameter cost before selecting
this path for large permutations.
"""

from itertools import product
from math import prod
from operator import index
from struct import pack
from typing import NamedTuple

from ...v1.abi import A, B, BASE, C, CONCAT, DESC_FIELDS, PW, SLICE, SLOT_BYTES, npu_header
from ..isa import encode


class Layout(NamedTuple):
    stream: bytes
    params: bytes
    inputs: tuple
    outputs: tuple
    output_shape: tuple


def _axis(i, rank):
    i = index(i)
    if not -rank <= i < rank:
        raise ValueError("Axis outside tensor rank")
    return i % rank


def _geometry(source, target, first):
    for i in range(min(first, len(source) - 1, len(target) - 1), -1, -1):
        ci, co = prod(source[i:]), prod(target[i:])
        if ci % 4 or co % 4 or max(ci, co) > 1280:
            continue
        outer = prod(source[:i])
        if outer * max(ci, co) > SLOT_BYTES:
            continue
        for h in range(1, 225):
            if outer % h == 0 and outer // h <= 224:
                return i, h, outer // h, ci, co
    raise ValueError("No aligned suffix fits 1280 channels and one tensor slot")


def compile_layout(kind, shape, *, axis=None, perm=None, multiples=None, pads=None, value=0, mode=None):
    """Compile a static permutation, padding, tile or two-tensor stack/unstack.

    Use A for input 0 and C for input 1 (PACK only). Load params at BASE.
    Each UNPACK output has the same shape. PADV2 accepts an INT8 constant
    code in the input domain. No arithmetic rescaling is applied.
    """
    shape = tuple(map(index, shape))
    if not 1 <= len(shape) <= 6 or min(shape) <= 0 or prod(shape) > SLOT_BYTES:
        raise ValueError("Expected a static shape with rank 1..6 in one slot")
    rank = len(shape)
    if kind == "TRANSPOSE":
        perm = tuple(map(index, perm))
        if sorted(perm) != list(range(rank)):
            raise ValueError("Invalid permutation")
        target = tuple(shape[i] for i in perm)
        first = next((i for i, p in enumerate(perm) if i != p), rank - 1)
    elif kind == "REVERSE_V2":
        axes = [_axis(i, rank) for i in (axis if isinstance(axis, (list, tuple)) else [axis])]
        if not axes or len(set(axes)) != len(axes):
            raise ValueError("Expected distinct axes")
        first, target = min(axes), shape
    elif kind == "TILE":
        multiples = tuple(map(index, multiples))
        if len(multiples) != rank or min(multiples) <= 0:
            raise ValueError("Invalid repeat counts")
        first = next((i for i, m in enumerate(multiples) if m != 1), rank - 1)
        target = tuple(n * m for n, m in zip(shape, multiples))
    elif kind in ("PADV2", "MIRROR_PAD"):
        pads = tuple((index(left), index(right)) for left, right in pads)
        if len(pads) != rank or any(min(p) < 0 for p in pads):
            raise ValueError("Expected nonnegative padding on each axis")
        if kind == "MIRROR_PAD":
            if mode not in ("REFLECT", "SYMMETRIC") or any(
                max(p) > n - (mode == "REFLECT") for n, p in zip(shape, pads)
            ):
                raise ValueError("Invalid mirror mode or padding extent")
        elif not -128 <= index(value) <= 127:
            raise ValueError("Padding code must be INT8")
        first = next((i for i, p in enumerate(pads) if any(p)), rank - 1)
        target = tuple(n + left + right for n, (left, right) in zip(shape, pads))
    elif kind == "PACK":
        first = _axis(axis, rank + 1)
        target = shape[:first] + (2,) + shape[first:]
    elif kind == "UNPACK":
        first = _axis(axis, rank)
        if shape[first] != 2 or rank < 2:
            raise ValueError("UNPACK needs a two-element axis and rank >= 2")
        target = shape[:first] + shape[first + 1 :]
    else:
        raise ValueError(f"Unknown layout operation {kind}")
    cut, h, w, ci, co = _geometry(shape, target, first)

    def source_index(coords, head):
        pos = list(coords)
        base = 0
        if kind == "TRANSPOSE":
            pos = [coords[perm.index(j) - cut] for j in range(cut, rank)]
        elif kind == "REVERSE_V2":
            for j in axes:
                pos[j - cut] = shape[j] - 1 - pos[j - cut]
        elif kind == "TILE":
            pos = [v % n for v, n in zip(pos, shape[cut:])]
        elif kind in ("PADV2", "MIRROR_PAD"):
            for j, (n, (left, _)) in enumerate(zip(shape[cut:], pads[cut:])):
                x = pos[j] - left
                if not 0 <= x < n:
                    if kind == "PADV2":
                        return None
                    edge = int(mode == "SYMMETRIC")
                    x = -x - edge if x < 0 else 2 * n - 2 + edge - x
                pos[j] = x
        elif kind == "PACK":
            base = pos.pop(first - cut) * ci
        else:
            pos.insert(first - cut, head)
        offset = 0
        for v, n in zip(pos, shape[cut:]):
            offset = offset * n + v
        return base + offset

    stream, params = bytearray(), bytearray()
    inputs, outputs = (A,), (B,)
    src = A

    def emit(op, x, y, rhs=0, weights=0, qparams=0, start=0, width=ci):
        stream.extend(
            DESC_FIELDS.pack(
                npu_header(op),
                x,
                rhs,
                y,
                weights,
                qparams,
                h,
                w,
                width,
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
                -128,
                127,
                0,
                start,
                0,
                0,
                0,
            )
        )

    if kind == "PACK":
        # The SRAM test firmware accepts a second input only in slot C.
        emit(CONCAT, A, B, rhs=C)
        inputs = (A, C)
        if first == cut:
            return Layout(encode(stream), bytes(params), inputs, (B,), target)
        src, outputs = B, (A,)
    elif kind == "UNPACK":
        outputs = (B, C)
    for head, dst in enumerate(outputs):
        if kind == "UNPACK" and first == cut:
            emit(SLICE, A, dst, start=head * co)
            continue
        width = 2 * ci if kind == "PACK" else ci
        start = BASE + len(params)
        weights, q = bytearray(width * co), bytearray()
        for j, pos in enumerate(product(*(range(n) for n in target[cut:]))):
            k = source_index(pos, head)
            if k is not None:
                weights[(j // 4 * width + k) * 4 + j % 4] = 1
            q.extend(pack("<iII", value if k is None else 0, 1, 0))
        params.extend(weights)
        params.extend(q)
        if BASE + len(params) > A:
            raise ValueError("Gather weights exceed constant bank 0")
        emit(PW, src, dst, weights=start, qparams=start + len(weights), width=width)
    return Layout(encode(stream), bytes(params), inputs, outputs, target)
