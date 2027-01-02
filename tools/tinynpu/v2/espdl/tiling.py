"""Run a complete INT8 MAC layer in one or more independent TinyNPU v2 packets.

The host changes layouts and stitches output pixels. Each reduction, bias and
requantization is done exactly once by the accelerator, even across tile seams.
"""

from math import ceil, prod

import numpy as np

from ...v1 import abi
from ..isa import encode
from . import compiler, weights
from .compiler import require
from .reader import Graph
from .wide import exponent

_SIDE = 224
_CHANNELS = 1280


def supports(g, node):
    """Recognize the signed-byte Conv and normalized Gemm stage interface."""
    if node.op not in ("Conv", "Gemm") or node.attrs.get("quant_type") != "S8":
        return False
    src, weight = node.inputs[:2]
    dst = node.outputs[0]
    return (
        node.attrs.get("activation", "Linear") in ("Linear", "Relu")
        and weight in g.constants
        and all(g.dtypes.get(t) == "int8" for t in (src, dst))
        and g.constants[weight].dtype == np.int8
        and g.shapes[dst][-1] <= _CHANNELS
        and g.shapes[src][-1] <= (_CHANNELS * 9 if node.op == "Gemm" else _CHANNELS)
    )


def _pw_tiles(x, out, kernel, submit):
    """Pack independent rows as pixels. Minimize tail padding, including prime row counts."""
    src = x.reshape(-1, x.shape[-1])
    dst = out.reshape(-1, out.shape[-1])
    if src.shape[1] > _CHANNELS:
        # A 3136-feature face embedding fits one native SAME DENSE3 at
        # the center pixel. Pad only the tail of K, never partial sums.
        depth = abi.align4(ceil(src.shape[1] / 9))
        extra = 9 * depth - src.shape[1]
        spatial = np.pad(kernel[:, 0, 0], ((0, 0), (0, extra))).reshape(len(kernel), 3, 3, depth)
        for row, result in zip(src, dst):
            tile = np.pad(row, (0, extra)).reshape(3, 3, depth)
            result[:] = submit(tile, (3, 3), spatial, pads=(1, 1, 1, 1))[1, 1]
        return
    limit = min(_SIDE**2, abi.SLOT_BYTES // abi.align4(max(src.shape[1], dst.shape[1])))
    capacity = max(min(_SIDE, limit // w) * w for w in range(1, _SIDE + 1))
    pos = 0
    while pos < len(src):
        count = min(capacity, len(src) - pos)
        size, width = min((ceil(count / w) * w, w) for w in range(ceil(count / _SIDE), _SIDE + 1))
        pixels = src[pos : pos + count]
        if count < size:
            pixels = np.pad(pixels, ((0, size - count), (0, 0)))
        shape = (size // width, width)
        result = submit(pixels.reshape(*shape, -1), shape, kernel)
        dst[pos : pos + count] = result.reshape(size, -1)[:count]
        pos += count


def _tdnn(x, out, kernel, dilation, pads, submit):
    """Turn a dilated 1D window into ordinary horizontal rows, one per phase.

    For phase p the inputs p, p+d, p+2d, ... are contiguous. Split a phase
    longer than a hardware row by repeating only the kw-1 context samples.
    """
    kw = kernel.shape[2]
    left, right = pads
    length, channels = out.shape
    require(1 <= kw <= 16 and dilation > 0, "invalid TDNN window")
    require(len(x) + left + right - (kw - 1) * dilation == length, "TDNN output length")
    x = np.pad(x, ((left, right), (0, 0)))
    chunks = ceil(length / (dilation * (_SIDE - kw + 1)))
    width = ceil(length / (dilation * chunks))
    rows = chunks * dilation
    cols = width + kw - 1
    height = min(
        _SIDE,
        abi.SLOT_BYTES // (cols * abi.align4(x.shape[1])),
        abi.SLOT_BYTES // (width * abi.align4(channels)),
    )
    for first in range(0, rows, height):
        r = np.arange(first, min(first + height, rows))[:, None]
        ix = (r // dilation * width + np.arange(cols)) * dilation + r % dilation
        tile = x[np.minimum(ix, len(x) - 1)]
        values = submit(tile, (len(r), width), kernel)
        positions = ix[:, :width]
        keep = positions < length
        out[positions[keep]] = values[keep]


def _fold_rgb(x, kernel):
    """Fold stride-two RGB into 12 physical channels, avoiding a fourth byte per pixel."""
    h, w, _ = x.shape
    x = x.reshape(h // 2, 2, w // 2, 2, 3).transpose(0, 2, 1, 3, 4).reshape(h // 2, w // 2, 12)
    k = np.pad(kernel, ((0, 0), (1, 0), (1, 0), (0, 0)))
    k = k.reshape(-1, 2, 2, 2, 2, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 2, 2, 12)
    return x, k


def _spatial(x, out, kernel, strides, dilation, pads, submit):
    h, w, ci = x.shape
    oh, ow, co = out.shape
    if (
        kernel.shape[1:] == (3, 3, 3)
        and strides == (2, 2)
        and dilation == (1, 1)
        and pads == (1, 1, 1, 1)
        and max(h, w) > _SIDE
        and h % 2 == w % 2 == 0
    ):
        x, kernel = _fold_rgb(x, kernel)
        h, w, ci = x.shape
        strides, pads = (1, 1), (1, 1, 0, 0)
    sy, sx = strides
    dy, dx = dilation
    top, left, bottom, right = pads
    kh, kw = kernel.shape[1:3]
    eh, ew = (kh - 1) * dy + 1, (kw - 1) * dx + 1
    require(
        min(pads) >= 0 and (oh, ow) == ((h + top + bottom - eh) // sy + 1, (w + left + right - ew) // sx + 1),
        "invalid Conv output geometry",
    )
    cin, cout = abi.align4(ci), abi.align4(co)
    # Preserve the normal, faster SAME and RGB instructions when the whole
    # layer fits. An explicit window has stricter limits on reduction depth.
    if max(h, w, oh, ow) <= _SIDE and max(h * w * cin, oh * ow * cout) <= abi.SLOT_BYTES:
        out[:] = submit(x, (oh, ow), kernel, strides=strides, dilation=dilation, pads=pads)
        return

    # Calculate the smallest input interval containing every sampled pixel
    # for each disjoint output rectangle, including at asymmetric edges.
    if any(pads):
        x = np.pad(x, ((top, bottom), (left, right), (0, 0)))
    tw = min(ow, (_SIDE - ew) // sx + 1)
    iw = (tw - 1) * sx + ew
    max_h = min(_SIDE, abi.SLOT_BYTES // (cin * iw))
    th = min(oh, (max_h - eh) // sy + 1, abi.SLOT_BYTES // (cout * tw))
    require(min(tw, th) > 0, "window exceeds activation slot")
    for i in range(0, oh, th):
        for j in range(0, ow, tw):
            a, b = min(i + th, oh), min(j + tw, ow)
            tile = x[i * sy : (a - 1) * sy + eh, j * sx : (b - 1) * sx + ew]
            out[i:a, j:b] = submit(tile, (a - i, b - j), kernel, strides=strides, dilation=dilation)


def execute(g, node, x, target, run):
    """Return the logical tensor. run(program, image) must return the sole physical head."""
    require(supports(g, node), f"{node.name}: expected S8 Conv/Gemm")
    src, weight = node.inputs[:2]
    dst = node.outputs[0]
    require(x.dtype == np.int8 and x.shape == g.shapes[src], "invalid tiled input")
    require(target in ("s3", "p4", "s31"), "unknown target")
    out = np.empty(g.shapes[dst], dtype=np.int8)
    attrs = node.attrs
    shifts = exponent(g, dst) - exponent(g, src) - np.asarray(g.exponents[weight], np.int64)
    group = 1
    if node.op == "Gemm":
        matrix, bias = weights.gemm(g, node)
        kernel = matrix[:, None, None, :]
    else:
        kernel, bias, group = weights.conv(g, node)

    def submit(tile, spatial, k, **options):
        shape = (1, *tile.shape)
        c = compiler.Compiler(Graph(inputs=[src], outputs=[dst], shapes={src: shape}), target)
        physical = (*spatial, abi.align4(len(k)))
        require(prod(c.shapes[src]) <= abi.SLOT_BYTES and max(tile.shape[:2]) <= _SIDE, "invalid tile")
        c.mac(
            src,
            dst,
            k,
            bias,
            shifts,
            shape=physical,
            dw=group > 1,
            relu=attrs.get("activation") == "Relu",
            **options,
        )
        addresses = c.allocate()
        primary, secondary = c.banks(addresses)
        cmd = encode(c.steps[0].pack(addresses, c.shapes))
        heads = [{"name": dst, "address": addresses[dst], "bytes": prod(physical)}]
        program = compiler.Program(cmd, primary, heads, c.steps, shape, False, secondary, target)
        raw = run(program, program.image(tile[None]))
        require(len(raw) == prod(physical), "truncated tiled result")
        return np.frombuffer(raw, dtype=np.int8).reshape(physical)[..., : len(k)]

    if node.op == "Gemm":
        require(out.shape[:-1] == x.shape[:-1], "invalid Gemm rows")
        _pw_tiles(x, out, kernel, submit)
        return out

    rank = x.ndim - 2
    require(rank in (1, 2) and x.shape[0] == out.shape[0], "invalid Conv rank or batch")
    require(attrs.get("auto_pad", "NOTSET") == "NOTSET", "expected explicit pads")
    strides = tuple(attrs.get("strides", (1,) * rank))
    dilation = tuple(attrs.get("dilations", (1,) * rank))
    pads = tuple(attrs.get("pads", (0,) * (2 * rank)))
    require(min(*strides, *dilation) > 0 and min(pads) >= 0, "invalid Conv attributes")
    if kernel.shape[1:3] == (1, 1) and max(strides) == 1 and not any(pads):
        require(out.shape[:-1] == x.shape[:-1], "invalid pointwise rows")
        _pw_tiles(x, out, kernel, submit)
    elif rank == 1:
        require(strides == (1,), "expected a unit-stride TDNN")
        for image, result in zip(x, out):
            _tdnn(image, result, kernel, dilation[0], pads, submit)
    else:
        for image, result in zip(x, out):
            _spatial(image, result, kernel, strides, dilation, pads, submit)
    return out
