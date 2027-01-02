"""Keep closed channel-first regions in NHWC4 and reflect spatial edges with MOVE."""

import numpy as np
from ethosu.vela.tflite.BuiltinOptions import BuiltinOptions
from ethosu.vela.tflite.MirrorPadMode import MirrorPadMode
from ethosu.vela.tflite.MirrorPadOptions import MirrorPadOptions

from ...v1 import abi
from ...v1.validation import require
from . import compiler as c


_TO_NCHW = (0, 3, 1, 2)
_TO_NHWC = (0, 2, 3, 1)


class _Tensor:
    """An NHWC view of a tensor whose original consumers use NCHW."""

    def __init__(self, tensor):
        self.tensor = tensor

    def __getattr__(self, name):
        return getattr(self.tensor, name)

    def ShapeAsNumpy(self):
        return self.tensor.ShapeAsNumpy()[list(_TO_NHWC)]

    def Shape(self, i):
        return self.tensor.Shape(_TO_NHWC[i])


class _Graph:
    def __init__(self, graph, folded):
        self.graph = graph
        self.folded = folded

    def __getattr__(self, name):
        return getattr(self.graph, name)

    def Tensors(self, key):
        tensor = self.graph.Tensors(key)
        return _Tensor(tensor) if key in self.folded else tensor


def normalize_layout(m, g, nodes):
    """Check every consumer before treating either transpose as an alias.

    Equal-shape ADD commutes with any shared permutation. MIRROR_PAD
    commutes when its padding matrix is permuted along with the image.
    No graph output or other operator may observe the internal layout.
    """
    if sum(kind == "TRANSPOSE" for kind, _ in nodes) < 2:
        return g
    outputs = {g.Outputs(i) for i in range(g.OutputsLength())}
    folded, consumed = set(), set()
    defined = {g.Inputs(i) for i in range(g.InputsLength())}
    t = g.Tensors
    for kind, op in nodes:
        for i in range(op.OutputsLength()):
            key = op.Outputs(i)
            require(key not in defined, "Invalid layout tensor reuse")
            defined.add(key)
        inputs = tuple(op.Inputs(i) for i in range(op.InputsLength()))
        used = folded.intersection(inputs)
        if not used and kind != "TRANSPOSE":
            continue
        require(inputs and inputs[0] >= 0 and op.OutputsLength() == 1, "Invalid layout operation")
        x, y = inputs[0], op.Outputs(0)
        require(y not in inputs, "Invalid layout tensor reuse")
        consumed.update(used)
        if kind == "TRANSPOSE":
            require(len(inputs) == 2 and inputs[1] >= 0, "Invalid transpose")
            require(inputs[1] not in defined, "Layout folding requires a constant permutation")
            perm = c._constant(m, t(inputs[1]), "<i4", "INT32")
            if not used and not np.array_equal(perm, _TO_NCHW):
                continue
            order = _TO_NHWC if used else _TO_NCHW
            dims = c.shape(t(x))
            require(
                np.array_equal(perm, order)
                and len(dims) == 4
                and dims[0] == 1
                and tuple(dims[i] for i in order) == c.shape(t(y))
                and c.q(t(x)) == c.q(t(y)),
                "Unsafe layout transpose",
            )
            if used:
                continue
        elif kind == "ADD":
            require(
                len(inputs) == 2
                and set(inputs) == used
                and c.shape(t(x)) == c.shape(t(inputs[1])) == c.shape(t(y)),
                "Layout ADD requires two identically shaped channel-first inputs",
            )
        else:
            require(
                kind == "MIRROR_PAD" and len(inputs) == 2 and x in used and inputs[1] not in used,
                f"Unsupported channel-first consumer {kind}",
            )
        require(y not in outputs and len(c.shape(t(y))) == 4, "Cannot expose a folded tensor")
        folded.add(y)
    require(folded == consumed, "Unclosed channel-first region")
    return _Graph(g, folded) if folded else g


def _bands(length, before, after, symmetric):
    """Yield destination start, source start, extent and direction on one axis."""
    require(
        min(before, after) >= 0 and max(before, after) <= length - 1 + symmetric,
        "Invalid reflection padding",
    )
    if before:
        yield 0, before - symmetric, before, -1
    yield before, 0, length, 1
    if after:
        yield before + length, length - 2 + symmetric, after, -1


def mirror_moves(h, w, channels, pads, mode):
    """Tile up to nine rectangles, mirroring whole NHWC4 pixels."""
    require(mode in (MirrorPadMode.REFLECT, MirrorPadMode.SYMMETRIC), "Invalid MIRROR_PAD mode")
    top, bottom, left, right = pads
    oh, ow = h + top + bottom, w + left + right
    pitch = abi.align4(channels) // 4
    require(min(h, w, channels) > 0 and max(oh, ow) <= 224 and pitch <= 320, "Invalid MIRROR_PAD geometry")
    require(oh * ow * pitch * 4 <= abi.SLOT_BYTES, "MIRROR_PAD output exceeds one slot")
    symmetric = int(mode == MirrorPadMode.SYMMETRIC)
    src_row, dst_row = w * pitch, ow * pitch
    moves = []
    for dy, sy, rows, vertical in _bands(h, top, bottom, symmetric):
        for dx, sx, count, horizontal in _bands(w, left, right, symmetric):
            # A reversed multiword pixel must retain channel order. In
            # that case use a separate vertical strip per reflected pixel.
            inner = horizontal if pitch == 1 else 1
            step = pitch if pitch > 1 and horizontal < 0 else 320
            for offset in range(0, count * pitch, step):
                width = min(step, count * pitch - offset)
                src_outer = vertical * src_row - (width - 1) * inner
                dst_outer = dst_row - width + 1
                # Signed MOVE increments are 16-bit words. A very wide
                # multi-channel row may instead need one launch per row.
                tile = rows if -32768 <= src_outer <= 32767 and dst_outer <= 32767 else 1
                for row in range(0, rows, tile):
                    moves.append(
                        dict(
                            rows=tile,
                            width_words=width,
                            src_offset=(sy + vertical * row) * src_row + sx * pitch + horizontal * offset,
                            dst_offset=(dy + row) * dst_row + dx * pitch + offset,
                            src_inner=inner,
                            src_outer=src_outer if tile > 1 else 1,
                            dst_outer=dst_outer if tile > 1 else 1,
                        )
                    )
    return moves


def lower_layout(g, kind, op, alias, aliases, const, copy, flags):
    """Lower validated transpose aliases and standalone or folded reflection."""
    if kind not in ("TRANSPOSE", "MIRROR_PAD"):
        return False
    x, y = op.Inputs(0), op.Outputs(0)
    folded = g.folded if isinstance(g, _Graph) else set()
    if kind == "TRANSPOSE":
        if x not in folded and y not in folded:
            return False
        if y in (g.Outputs(i) for i in range(g.OutputsLength())):
            # The package's wire shape comes from the original graph.
            # Materialize a terminal view under its public NHWC tensor ID.
            h, w, channels = c.hwc(g.Tensors(y))
            dims = (h, w, abi.align4(channels))
            moves = mirror_moves(h, w, channels, (0, 0, 0, 0), MirrorPadMode.REFLECT)
            copy(alias(x), y, dims, dims, moves)
        else:
            aliases[y] = alias(x)
        flags["transpose_folded"] += 1
        return True

    tx, ty = g.Tensors(x), g.Tensors(y)
    require(op.InputsLength() == 2 and op.Inputs(1) >= 0, "Missing MIRROR_PAD matrix")
    spec = const(op.Inputs(1))
    require(spec.shape == (4, 2), "Invalid MIRROR_PAD matrix")
    if x in folded:
        spec = spec[list(_TO_NHWC)]
    require(
        len(c.shape(tx)) == len(c.shape(ty)) == 4
        and c.q(tx) == c.q(ty)
        and not spec[[0, 3]].any()
        and tuple(np.array(c.shape(tx)) + spec.sum(axis=1)) == c.shape(ty),
        "MIRROR_PAD requires spatial padding and unchanged quantization",
    )
    h, w, channels = c.hwc(tx)
    oh, ow, _ = c.hwc(ty)
    pitch = abi.align4(channels)
    pads = tuple(map(int, spec[1:3].ravel()))
    require(op.BuiltinOptionsType() == BuiltinOptions.MirrorPadOptions, "Invalid MIRROR_PAD options")
    mode = c.options(op, MirrorPadOptions).Mode()
    moves = mirror_moves(h, w, channels, pads, mode)
    copy(alias(x), y, (h, w, pitch), (oh, ow, pitch), moves)
    flags["mirror_pad"] += 1
    return True
