"""Lower small INT8 functions and spatial pooling to existing v2 commands.

LiteRT is used only at compile time. Evaluate one operator on every code
or code pair, independent of samples, so a table preserves intermediate
rounding, activation clamps and saturation exactly. For live multipliers
we also check the hardware coefficients against all 65,536 input pairs.
"""

from functools import lru_cache
from importlib import import_module
from math import isfinite

import flatbuffers
import numpy as np
from ethosu.vela.tflite.BuiltinOperator import BuiltinOperator
from ethosu.vela.tflite.BuiltinOptions import BuiltinOptions
from ethosu.vela.tflite.LeakyReluOptions import LeakyReluOptions
from ethosu.vela.tflite.MulOptions import MulOptions
from ethosu.vela.tflite.TensorType import TensorType

from ...v1 import abi as a
from ...v1.validation import require
from . import compiler as c


# ROM addresses are the unsigned bytes of the input codes.
_CODES = np.arange(256, dtype="u1").view("i1")


class _Model:
    """Small FlatBuffer writer for reference kernels and offline fixtures."""

    def __init__(self):
        self.b = flatbuffers.Builder(1024)
        self.codes, self.ops, self.tensors = [], [], []
        self.buffers = [self.make("Buffer")]

    def make(self, cls, **fields):
        schema = import_module("ethosu.vela.tflite." + cls)
        schema.Start(self.b)
        for key, value in fields.items():
            getattr(schema, "Add" + key)(self.b, value)
        return schema.End(self.b)

    def offsets(self, items):
        self.b.StartVector(4, len(items), 4)
        for item in reversed(items):
            self.b.PrependUOffsetTRelative(item)
        return self.b.EndVector()

    def array(self, items, dtype="<i4"):
        return self.b.CreateNumpyVector(np.asarray(items, dtype=dtype))

    def tensor(self, shape, domain, data=None):
        buf = quant = 0
        if data is not None:
            buf = len(self.buffers)
            self.buffers.append(self.make("Buffer", Data=self.b.CreateByteVector(data.tobytes())))
        if domain is not None:
            s, z = domain
            quant = self.make(
                "QuantizationParameters", Scale=self.array([s], "<f4"), ZeroPoint=self.array([z], "<i8")
            )
        index = len(self.tensors)
        self.tensors.append(
            self.make(
                "Tensor",
                Name=self.b.CreateString(str(index)),
                Shape=self.array(shape),
                Type=TensorType.INT8 if domain is not None else TensorType.INT32,
                Buffer=buf,
                Quantization=quant,
            )
        )
        return index

    def op(self, kind, inputs, output, opts=None, *, version=2, **fields):
        code = getattr(BuiltinOperator, kind)
        self.codes.append(
            self.make("OperatorCode", BuiltinCode=code, DeprecatedBuiltinCode=code, Version=version)
        )
        self.ops.append(
            self.make(
                "Operator",
                OpcodeIndex=len(self.ops),
                Inputs=self.array(inputs),
                Outputs=self.array([output]),
                BuiltinOptionsType=getattr(BuiltinOptions, opts) if opts else 0,
                BuiltinOptions=self.make(opts, **fields) if opts else 0,
            )
        )

    def finish(self, inputs, output):
        subgraph = self.make(
            "SubGraph",
            Name=self.b.CreateString("int8"),
            Tensors=self.offsets(self.tensors),
            Inputs=self.array(inputs),
            Outputs=self.array([output]),
            Operators=self.offsets(self.ops),
        )
        model = self.make(
            "Model",
            Version=3,
            OperatorCodes=self.offsets(self.codes),
            Buffers=self.offsets(self.buffers),
            Subgraphs=self.offsets([subgraph]),
        )
        self.b.Finish(model, file_identifier=b"TFL3")
        return bytes(self.b.Output())


@lru_cache(maxsize=64)
def _table(kind, qx, qy, qr=None, option=0, *, version=2):
    """INT8 codes in raw-byte order. Binary results are indexed [x, rhs]."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    b = _Model()
    shape = (256,) if qr is None else (256, 256)
    inputs = [b.tensor(shape, qx)]
    if qr is not None:
        inputs.append(b.tensor(shape, qr))
    output = b.tensor(shape, qy)
    if kind == "LEAKY_RELU":
        require(isfinite(option), "Invalid LeakyReLU slope")
        b.op(kind, inputs, output, "LeakyReluOptions", Alpha=option)
    elif kind in ("MUL", "ADD"):
        b.op(kind, inputs, output, kind.title() + "Options", FusedActivationFunction=option)
    elif kind in ("QUANTIZE", "RELU", "RELU6"):
        b.op(kind, inputs, output, version=version)
    else:
        require(kind == "LOGISTIC" and qy == (1 / 256, -128), "Invalid INT8 sigmoid output")
        b.op(kind, inputs, output, version=version)
    try:
        net = Interpreter(
            model_content=b.finish(inputs, output),
            num_threads=1,
            experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
        )
        net.allocate_tensors()
        for axis, index in enumerate(inputs):
            vals = _CODES if qr is None else np.broadcast_to(_CODES, shape)
            net.set_tensor(index, np.ascontiguousarray(vals.T if axis == 0 else vals))
        net.invoke()
        table = net.get_tensor(output)
    except RuntimeError as exc:
        raise ValueError(f"LiteRT rejected INT8 {kind} domain") from exc
    table.setflags(write=False)
    return table


def _act(kind, op):
    opts = MulOptions if kind == "MUL" else c.AddOptions
    act = c.options(op, opts).FusedActivationFunction() if op.BuiltinOptions() else 0
    require(c.ACTS[act] in ("NONE", "RELU", "RELU6"), "Unsupported elementwise activation")
    return act


def _next(g, nodes, i, y, expected):
    """Fuse only a private edge of this region. Respect every branch and head."""
    if i + 1 >= len(nodes) or nodes[i + 1][0] != expected:
        return None
    if any(y == g.Outputs(k) for k in range(g.OutputsLength())):
        return None
    op = nodes[i + 1][1]
    if op.InputsLength() != 2 or op.OutputsLength() != 1 or min(op.InputsAsNumpy()) < 0:
        return None
    if list(op.InputsAsNumpy()).count(y) != 1:
        return None
    if any(y in later.InputsAsNumpy() for _, later in nodes[i + 2 :]):
        return None
    return op


def _constant(m, tensor):
    return tensor.Buffer() < m.BuffersLength() and m.Buffers(tensor.Buffer()).DataLength() > 0


def _channels(m, tensor, dims):
    shape = c.shape(tensor)
    require(
        len(shape) <= len(dims)
        and all(n == 1 for n in shape[:-1])
        and (not shape or shape[-1] in (1, dims[-1])),
        "Expected a scalar or channel-wise constant",
    )
    return c._constant(m, tensor, "i1", "INT8").reshape(-1).view("u1")


def _lut(emit, temp, x, y, dims, zx, zy, rows):
    """Emit one shared ROM or a sequence of 16-channel ROMs and joins."""
    h, w, ci = dims
    if rows.ndim == 1 or np.all(rows == rows[0]):
        emit(a.LUT, x, y, dims, dims, zx, zy, record=(rows.reshape(-1, 256)[0].tobytes(), b""))
        return
    # For a short final block, read an overlapping 16-channel slice and
    # discard its prefix after lookup. Tiny tensors need one zero extension.
    src, width = x, ci
    if ci < 16:
        src, width = temp(), 16
        weight = np.eye(16, ci, dtype="i1").reshape(4, 4, ci).transpose(0, 2, 1)
        params = np.tile(np.array([0, 1, 0], "<i4"), (16, 1))
        emit(a.PW, x, src, dims, (h, w, 16), zx, zx, record=(weight.tobytes(), params.tobytes()))
    rows = np.pad(rows, ((0, width - len(rows)), (0, 0)), constant_values=zy)
    prior = None
    for offset in range(0, ci, 16):
        start, count = min(offset, width - 16), min(16, ci - offset)
        part = src
        if width > 16:
            part = temp()
            emit(a.SLICE, src, part, dims, (h, w, 16), zx, zx, scales=(start, 0, 0, 0))
        out = y if ci == 16 else temp()
        emit(
            a.LUT,
            part,
            out,
            (h, w, 16),
            (h, w, 16),
            zx,
            zy,
            record=(rows[start : start + 16].tobytes(), b""),
            scales=(16, 0, 0, 0),
        )
        if count != 16:
            tail = y if ci < 16 else temp()
            emit(a.SLICE, out, tail, (h, w, 16), (h, w, count), zy, zy, scales=(offset - start, 0, 0, 0))
            out = tail
        if prior is not None:
            merged = y if offset + count == ci else temp()
            emit(a.CONCAT, prior, merged, (h, w, offset), (h, w, offset + count), zy, zy, rhs=out, zr=zy)
            out = merged
        prior = out


@lru_cache(maxsize=256)
def _mul_scale(qx, qr, qy, act):
    """Intersect multiplier intervals after signed rounding and activation."""
    sx, zx = qx
    sr, zr = qr
    sy, zy = qy
    codes = _CODES.astype("i8")
    product = (codes[:, None] - zx) * (codes[None, :] - zr)
    target = _table("MUL", qx, qy, qr, act).astype("i8")
    lo = -128 if not act else zy
    hi = 127 if c.ACTS[act] != "RELU6" else min(127, zy + int(float(np.float32(6) / np.float32(sy)) + 0.5))
    # For positive products lower ties are included. For negative products
    # the magnitude grows towards the lower activation limit instead.
    p = np.abs(product)
    mag = np.abs(target - zy)
    saturated = np.where(product < 0, target == lo, target == hi)
    ratio = sx * sr / sy
    for shift in range(31, -1, -1):
        ideal = round(ratio * (1 << shift))
        if ideal > a.I32_MAX:
            continue
        half = (1 << shift) // 2
        denom = np.maximum(p, 1)
        lower = max(1, int((((mag << shift) - half + denom - 1) // denom).max()))
        upper = int(
            np.where(saturated | (p == 0), a.I32_MAX, (((mag + 1) << shift) - half - 1) // denom).min()
        )
        mul = max(lower, min(ideal, upper))
        if lower <= upper and mul <= a.I32_MAX:
            actual = np.sign(product) * ((p * mul + half) >> shift)
            if np.array_equal(target, np.clip(actual + zy, lo, hi)):
                return mul, shift
        # Smaller shifts have a strict subset of these ratios.
        if lower <= a.I32_MAX:
            break
    return None


def _binary(m, g, kind, op, alias, emit, temp, flags, nodes, i, skip):
    t = g.Tensors
    require(op.InputsLength() == 2 and op.Inputs(1) >= 0, "Missing binary input")
    x, r, y = op.Inputs(0), op.Inputs(1), op.Outputs(0)
    require(not t(r).IsVariable(), "Variable binary input")
    if _constant(m, t(x)) or (c.shape(t(x)) != c.shape(t(y)) and not _constant(m, t(r))):
        x, r = r, x
    const = _constant(m, t(r))
    if not const and kind == "ADD":
        return False
    shape = c.shape(t(x))
    require(shape == c.shape(t(y)) and not _constant(m, t(x)), "Expected one full-sized live input")
    h, w, ch = c.hwc(t(x))
    dims = (h, w, a.align4(ch))
    qx, qr, qy = map(c.q, (t(x), t(r), t(y)))
    act = _act(kind, op)
    if const:
        rhs = _channels(m, t(r), shape)
        rows = _table(kind, qx, qy, qr, act)[:, rhs].T
        nxt = _next(g, nodes, i, y, "ADD") if kind == "MUL" else None
        if nxt is not None:
            z = nxt.Outputs(0)
            bias = t(nxt.Inputs(int(nxt.Inputs(0) == y)))
            if _constant(m, bias):
                require(c.shape(t(z)) == shape and not t(z).IsVariable(), "Invalid affine output")
                indices = _channels(m, bias, shape)
                add = _table("ADD", qy, c.q(t(z)), c.q(bias), _act("ADD", nxt))
                rows = add[rows.view("u1"), indices[:, None]]
                skip.add(i + 1)
                y, qy = z, c.q(t(z))
                flags["affine_fused"] += 1
        _lut(emit, temp, alias(x), y, dims, qx[1], qy[1], rows)
        flags["constant_lut"] += 1
    elif x == r:
        rows = np.diag(_table(kind, qx, qy, qr, act))
        _lut(emit, temp, alias(x), y, dims, qx[1], qy[1], rows)
        flags["square_lut"] += 1
    else:
        right = c.hwc(t(r))
        require(
            len(c.shape(t(r))) <= len(shape) and all(v in (1, u) for u, v in zip((h, w, ch), right)),
            "Incompatible MUL broadcast",
        )
        coeff = _mul_scale(qx, qr, qy, act)
        require(coeff is not None, "No exact v2 MUL scale for all INT8 pairs")
        code, mode, mask = a.MUL, 0, 0
        if right == (1, 1, 1):
            mode = 2
        elif right == (1, 1, ch):
            mode = 1
        elif right != (h, w, ch):
            code = a.EW
            mask = a.EW_MODES["Mul"] | sum(bit for bit, n in zip((8, 16, 32), right) if n == 1)
        emit(
            code,
            alias(x),
            y,
            dims,
            dims,
            qx[1],
            qy[1],
            rhs=alias(r),
            zr=qr[1],
            act=c.ACTS[act],
            sy=qy[0],
            pad=(mask, 0, 0, 0),
            scales=(*coeff, mode, 0),
        )
        flags["verified_mul"] += 1
    return True


def _pool(g, kind, op, alias, emit, temp, flags, pads):
    t = g.Tensors
    x, y = op.Inputs(0), op.Outputs(0)
    avg = kind == "AVERAGE_POOL_2D"
    if not avg and x not in pads:
        return False
    cfg = c.options(op, c.Pool2DOptions)
    h, w, ch = c.hwc(t(x))
    oh, ow, out_ch = c.hwc(t(y))
    kh, kw = cfg.FilterHeight(), cfg.FilterWidth()
    if avg and x not in pads and (h, w) == (kh, kw) and (oh, ow) == (1, 1):
        return False  # Existing GAP path also handles windows above 5x5.
    stride = cfg.StrideH()
    require(
        op.InputsLength() == 1
        and len(c.shape(t(x))) == len(c.shape(t(y))) == 4
        and ch == out_ch
        and stride == cfg.StrideW()
        and stride in (1, 2)
        and 1 <= min(kh, kw)
        and max(kh, kw) <= 5
        and c.q(t(x)) == c.q(t(y))
        and cfg.Padding() in (c.Padding.VALID, c.Padding.SAME)
        and c.ACTS[cfg.FusedActivationFunction()] == "NONE",
        "Unsupported local pooling geometry, activation or quantization",
    )
    ci, z, src = a.align4(ch), c.q(t(x))[1], alias(x)
    same = cfg.Padding() == c.Padding.SAME
    pad = c._pad_pair(h, kh, stride, 1, same) + c._pad_pair(w, kw, stride, 1, same)
    if x in pads:
        top, bottom, left, right = pads[x]
        ih, iw = h - top - bottom, w - left - right
        combined = tuple(u + v for u, v in zip(pad, pads[x]))
        if not avg and z == -128 and max(combined) <= 2 and max(combined[:2]) < kh and max(combined[2:]) < kw:
            # Only the minimum INT8 code can never beat a valid max tap.
            pad, h, w = combined, ih, iw
            flags["maxpool_pad_fused"] += 1
        else:
            # Explicit PAD is a real zero. A shifted unit depthwise kernel
            # creates that border, including samples counted by AVGPOOL.
            dh, dw = top + bottom, left + right
            require(max(dh, dw) <= 7, "Explicit pooling border exceeds DW window")
            weight = np.zeros((ci // 4, dh + 1, dw + 1, 4), dtype="i1")
            weight[:, bottom, right, :] = 1
            params = np.tile(np.array([0, 1, 0], "<i4"), (ci, 1))
            expanded = temp()
            emit(
                a.DW,
                src,
                expanded,
                (ih, iw, ci),
                (h, w, ci),
                z,
                z,
                record=(weight.tobytes(), params.tobytes()),
                pad=(dh, dh, dw, dw),
                window=dict(kh=dh + 1, kw=dw + 1, sx=1, dy=1, dx=1),
            )
            src = expanded
            flags["pool_pad_dw"] += 1
    require(
        max(pad) <= 2
        and max(pad[:2]) < kh
        and max(pad[2:]) < kw
        and (oh, ow) == ((h + sum(pad[:2]) - kh) // stride + 1, (w + sum(pad[2:]) - kw) // stride + 1),
        "Invalid pooling dimensions",
    )
    emit(
        a.AVGPOOL if avg else a.MAXPOOL,
        src,
        y,
        (h, w, ci),
        (oh, ow, ci),
        z,
        z,
        pad=pad,
        stride=stride,
        scales=((kh << 8) | kw, 0, 0, 0),
    )
    if avg:
        flags["local_avgpool"] += 1
    return True


def lower_elementwise(m, g, kind, op, alias, emit, temp, flags, pads, nodes, i, skip):
    """Return True if this node was emitted, recording any consumed successor."""
    if kind in ("AVERAGE_POOL_2D", "MAX_POOL_2D"):
        return _pool(g, kind, op, alias, emit, temp, flags, pads)
    x, y = op.Inputs(0), op.Outputs(0)
    if x in pads:
        return False
    if kind in ("ADD", "MUL"):
        return _binary(m, g, kind, op, alias, emit, temp, flags, nodes, i, skip)
    if kind not in ("LOGISTIC", "LEAKY_RELU"):
        return False
    t = g.Tensors
    if kind == "LOGISTIC":
        nxt = _next(g, nodes, i, y, "MUL")
        if nxt is None or x not in nxt.InputsAsNumpy():
            return False
    require(op.InputsLength() == 1 and c.shape(t(x)) == c.shape(t(y)), "Unexpected unary geometry")
    h, w, ch = c.hwc(t(x))
    qx, qy = c.q(t(x)), c.q(t(y))
    if kind == "LOGISTIC":
        z = nxt.Outputs(0)
        require(c.shape(t(z)) == c.shape(t(x)) and not t(z).IsVariable(), "Unexpected Swish output")
        sigmoid = _table(kind, qx, qy)
        product = _table("MUL", qx, c.q(t(z)), qy, _act("MUL", nxt))
        row = product[np.arange(256), sigmoid.view("u1")]
        skip.add(i + 1)
        flags["swish_lut"] += 1
        y, qy = z, c.q(t(z))
    else:
        row = _table(kind, qx, qy, option=c.options(op, LeakyReluOptions).Alpha())
        flags["leaky_lut"] += 1
    _lut(emit, temp, alias(x), y, (h, w, a.align4(ch)), qx[1], qy[1], row)
    return True
