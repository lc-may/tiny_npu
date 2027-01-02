"""Spatially tile oversized inputs through one or three convolutions.

A holds the original NHWC4 image and assembled output in disjoint ranges.
Local convolutions alternate between B and C. Only the first 128 KiB of C
are available if later layers use the second weight bank.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ...v1 import abi as a
from ...v1.encoding import pack_descriptor
from ...v1.validation import require
from ..espdl.native import move_step
from . import compiler as c


@dataclass(frozen=True)
class _Span:
    offset: int
    length: int
    start: int
    count: int
    before: int
    after: int


@dataclass(frozen=True)
class _Axis:
    size: int
    out: int
    stride: int
    effective: int
    before: int

    def span(self, offset, length):
        start = offset * self.stride - self.before
        stop = start + (length - 1) * self.stride + self.effective
        lo, hi = max(start, 0), min(stop, self.size)
        return _Span(offset, length, lo, hi - lo, lo - start, stop - hi)


def _axis(size, out, stride, kernel, dilation, same):
    before, after = c._pad_pair(size, kernel, stride, dilation, same)
    effective = (kernel - 1) * dilation + 1
    require(max(before, after) <= 7, "Tiled convolution padding exceeds the window field")
    require(
        (size + before + after - effective) // stride + 1 == out,
        "Incorrect convolution shape",
    )
    return _Axis(size, out, stride, effective, before)


def _tiles(axes, limit):
    """Work backwards so padding is applied only at true image boundaries.

    A tile for the last layer needs all its input pixels, including its halo.
    That clipped interval is the output requested from the preceding layer.
    """
    out = axes[-1].out
    for offset in range(0, out, limit):
        start, count = offset, min(limit, out - offset)
        spans = []
        for axis in reversed(axes):
            span = axis.span(start, count)
            spans.append(span)
            start, count = span.start, span.count
        yield spans[::-1]


@dataclass(frozen=True)
class _Layer:
    rows: _Axis
    cols: _Axis
    step: dict
    params: tuple


def _layer(m, t, op, dw, params):
    x, y = op.Inputs(0), op.Outputs(0)
    h, w, cin = c.hwc(t(x))
    oh, ow, cout = c.hwc(t(y))
    ci, co = a.align4(cin), a.align4(cout)
    weights_shape = c.shape(t(op.Inputs(1)))
    if len(weights_shape) != 4 or max(ci, co) > 1280:
        return None
    oc, kh, kw, ic = weights_shape
    cfg = c.options(op, c.DepthwiseConv2DOptions if dw else c.Conv2DOptions)
    sh, sw = cfg.StrideH(), cfg.StrideW()
    dy, dx = cfg.DilationHFactor(), cfg.DilationWFactor()
    act = c.ACTS.get(cfg.FusedActivationFunction())
    if (
        not 1 <= min(kh, kw) <= max(kh, kw) <= 16
        or any(k not in (1, 2) for k in (sh, sw, dy, dx))
        or cfg.Padding() not in (c.Padding.SAME, c.Padding.VALID)
        or act not in ("NONE", "RELU", "RELU6")
    ):
        return None
    if dw:
        if (oc, ic) != (1, cin) or cout != cin or cfg.DepthMultiplier() != 1 or max(kh, kw) > 8:
            return None
    elif (oc, ic) != (cout, cin) or kh * kw * ci > 2044:
        return None
    same = cfg.Padding() == c.Padding.SAME
    rows = _axis(h, oh, sh, kh, dy, same)
    cols = _axis(w, ow, sw, kw, dx, same)
    sx, zx = c.q(t(x))
    sy, zy = c.q(t(y))
    weights, table = c._pack_weights(m, t, op, ci, co, dw, sx, sy, Counter())
    wp = a.BASE + len(params)
    params.extend(weights)
    params.extend(table)
    require(a.BASE + len(params) <= a.A, "Tiled prefix exceeds parameter bank 1")
    clip = (-128, 127) if act == "NONE" else (zy, 127)
    if act == "RELU6" and sy >= 6 / 255:
        clip = (zy, min(127, zy + int(float(np.float32(6) / np.float32(sy)) + 0.5)))
    step = {
        "code": a.DW if dw else a.DENSE3,
        "cin": ci,
        "cout": co,
        "stride": sh,
        "flags": a.F_WINDOW | (a.F_RELU if act != "NONE" else 0),
        "zx": zx,
        "zm": zy,
        "zy": zy,
        "zr": 0,
        "clip": clip,
        "scales": (0, 0, 0, 0),
        "window": {"kh": kh, "kw": kw, "sx": sw, "dx": dx, "dy": dy},
    }
    return _Layer(rows, cols, step, (wp, wp + len(weights)))


def _fits(layers, rows, cols):
    # Every combination of row and column tiles occurs. Check the largest
    # input of each stage, which also covers the preceding stage's output.
    for j, layer in enumerate(layers):
        h = max(spans[j].count for spans in rows)
        w = max(spans[j].count for spans in cols)
        capacity = a.SLOT_BYTES if j % 2 else a.PARAM2 - a.C
        if max(h, w) > 224 or h * w * layer.step["cin"] > capacity:
            return False
        if layer.step["code"] == a.DW and layer.rows.effective > 8 and w > 114:
            return False
    return True


def lower_prefix(m, g, nodes):
    """Return (end, image, descriptors, params, steps) or None for an ordinary graph.

    The next node is nodes[end]. Its input tensor image starts at A just as
    in an independently compiled suffix. Only a prefix with one live result
    may overwrite the original input this way.
    """
    if not nodes or g.InputsLength() != 1:
        return None
    t, source = g.Tensors, g.Inputs(0)
    dims = c.shape(t(source))
    if len(dims) != 4 or max(dims[1:3]) <= 224 or c.TYPES[t(source).Type()] not in ("INT8", "UINT8"):
        return None
    h, w, cin = c.hwc(t(source))
    if cin > 4 or h * w * 4 >= a.SLOT_BYTES or t(source).IsVariable():
        return None

    first = int(nodes[0][0] == "QUANTIZE")
    if first >= len(nodes) or nodes[first][0] != "CONV_2D" or nodes[first][1].OutputsLength() != 1:
        return None
    params = bytearray()
    x = source
    if first:
        quant = nodes[0][1]
        if (
            quant.InputsLength() != 1
            or quant.Inputs(0) != source
            or quant.OutputsLength() != 1
            or c.TYPES[t(source).Type()] != "UINT8"
        ):
            return None
        x = quant.Outputs(0)
        if c.shape(t(x)) != dims or c.TYPES[t(x).Type()] != "INT8":
            return None
        sx, zx = c.q(t(x))
        if c._affine(t(source), True) != (sx, zx + 128):
            return None
        params.extend((np.arange(256, dtype="u1") ^ 128).tobytes())

    # Preserve the short prefix whenever one convolution already gets under
    # the geometry limit. Otherwise consume the next dense and DW pair too.
    first_shape = c.shape(t(nodes[first][1].Outputs(0)))
    if len(first_shape) != 4:
        return None
    kinds = ["CONV_2D"]
    if max(first_shape[1:3]) > 224:
        kinds += ["CONV_2D", "DEPTHWISE_CONV_2D"]
    end = first + len(kinds)
    if [k for k, _ in nodes[first:end]] != kinds:
        return None
    dead = {source, x}
    layers = []
    for kind, op in nodes[first:end]:
        if (
            op.InputsLength() not in (2, 3)
            or op.Inputs(0) != x
            or op.Inputs(1) < 0
            or op.OutputsLength() != 1
            or c.TYPES[t(x).Type()] != "INT8"
            or t(x).IsVariable()
        ):
            return None
        y = op.Outputs(0)
        if y in dead or len(c.shape(t(y))) != 4 or c.TYPES[t(y).Type()] != "INT8" or t(y).IsVariable():
            return None
        layer = _layer(m, t, op, kind == "DEPTHWISE_CONV_2D", params)
        if layer is None:
            return None
        layers.append(layer)
        dead.add(y)
        x = y
    dead.remove(y)
    if any(g.Outputs(j) in dead for j in range(g.OutputsLength())) or any(
        other.Inputs(j) in dead for _, other in nodes[end:] for j in range(other.InputsLength())
    ):
        return None
    oh, ow, cout = c.hwc(t(y))
    co = a.align4(cout)
    full, pitch = h * w, ow * (co // 4)
    if max(oh, ow) > 224 or (full + oh * pitch) * 4 > a.SLOT_BYTES:
        return None
    for limit in (64,) if len(layers) == 1 else (40, 32, 24, 16):
        rows = list(_tiles([layer.rows for layer in layers], limit))
        cols = list(_tiles([layer.cols for layer in layers], limit))
        if _fits(layers, rows, cols):
            break
    else:
        return None

    descriptors, steps = bytearray(), []

    def emit(node, data):
        require(len(steps) < a.MAX_COMMANDS, "Too many tiled input commands")
        descriptors.extend(data)
        steps.append({"node": node, "kind": nodes[node][0]})

    def move(src, dst, height, width, src_pitch, dst_pitch, start=0, dest=0, node=end - 1):
        for col in range(0, width, 320):
            count = min(320, width - col)
            step = move_step(
                height,
                count,
                src_pitch - count + 1,
                dst_pitch - count + 1,
                src=src,
                dst=dst,
                src_offset=start + col,
                dst_offset=dest + col,
            )
            emit(node, step.pack())

    for row in rows:
        for col in cols:
            nh, nw = row[0].count, col[0].count
            start = row[0].start * w + col[0].start
            move(a.A, a.B if first else a.C, nh, nw, w, nw, start, node=0)
            if first:
                step = {
                    "code": a.LUT,
                    "cin": 4,
                    "cout": 4,
                    "hin": nh,
                    "win": nw,
                    "hout": nh,
                    "wout": nw,
                    "stride": 1,
                    "flags": 0,
                    "pads": (0, 0, 0, 0),
                    "zx": 0,
                    "zy": 0,
                    "zm": 0,
                    "zr": 0,
                    "clip": (-128, 127),
                    "scales": (0, 0, 0, 0),
                }
                emit(0, pack_descriptor(step, (a.B, 0, a.C), (a.BASE, a.BASE)))
            src, dst = a.C, a.B
            for j, (layer, r, s) in enumerate(zip(layers, row, col, strict=True)):
                step = dict(
                    layer.step,
                    hin=r.count,
                    win=s.count,
                    hout=r.length,
                    wout=s.length,
                    pads=(r.before, r.after, s.before, s.after),
                )
                emit(first + j, pack_descriptor(step, (src, 0, dst), layer.params))
                src, dst = dst, src
            width = col[-1].length * (co // 4)
            dest = full + row[-1].offset * pitch + col[-1].offset * (co // 4)
            move(src, a.A, row[-1].length, width, width, pitch, dest=dest)
    # A still contains live source pixels until the last tile. After that the
    # assembled image can safely replace them, even if the two spans overlap.
    move(a.A, a.B, oh, pitch, pitch, pitch, start=full)
    move(a.B, a.A, oh, pitch, pitch, pitch)
    return end, y, bytes(descriptors), bytes(params), steps
