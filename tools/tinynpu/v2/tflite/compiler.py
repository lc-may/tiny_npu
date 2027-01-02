"""Lower a batch-one TFLite graph or a connected region to one v2 stream.

The default path preserves device I/O, including terminal binary32 LUTs.
With device_io=False, boundary conversions can be kept in a host recipe.
"""

from collections import Counter
from functools import lru_cache
from math import frexp, isfinite, prod
from struct import error as StructError
from types import SimpleNamespace

import numpy as np
from ethosu.vela.tflite.ActivationFunctionType import ActivationFunctionType
from ethosu.vela.tflite.AddOptions import AddOptions
from ethosu.vela.tflite.BuiltinOperator import BuiltinOperator
from ethosu.vela.tflite.ConcatenationOptions import ConcatenationOptions
from ethosu.vela.tflite.Conv2DOptions import Conv2DOptions
from ethosu.vela.tflite.DepthwiseConv2DOptions import DepthwiseConv2DOptions
from ethosu.vela.tflite.FullyConnectedOptions import FullyConnectedOptions
from ethosu.vela.tflite.Model import Model
from ethosu.vela.tflite.PackOptions import PackOptions
from ethosu.vela.tflite.Padding import Padding
from ethosu.vela.tflite.Pool2DOptions import Pool2DOptions
from ethosu.vela.tflite.ReshapeOptions import ReshapeOptions
from ethosu.vela.tflite.ResizeNearestNeighborOptions import ResizeNearestNeighborOptions
from ethosu.vela.tflite.ResizeBilinearOptions import ResizeBilinearOptions
from ethosu.vela.tflite.SoftmaxOptions import SoftmaxOptions
from ethosu.vela.tflite.StridedSliceOptions import StridedSliceOptions
from ethosu.vela.tflite.TensorType import TensorType

from ...v1 import abi as a
from ...v1.encoding import pack_descriptor
from ...v1.memory import allocate, place_constants
from ...v1.validation import require
from ..graph.add16 import add16_scales as _fit_add16
from ..graph.q31 import normalized_multiplier
from ..isa import encode, decode
from . import device_io as device_io_ops


def _names(cls):
    return {v: k for k, v in vars(cls).items() if isinstance(v, int)}


# A region search often revisits the same ADD. Cache only small scale tuples,
# never graphs, FlatBuffer payloads, or the temporary 65536-pair arrays.
add16_scales = lru_cache(maxsize=256)(_fit_add16)

OPS = _names(BuiltinOperator)
TYPES = _names(TensorType)
ACTS = _names(ActivationFunctionType)
OPTIONS = {
    "CONV_2D": Conv2DOptions,
    "DEPTHWISE_CONV_2D": DepthwiseConv2DOptions,
    "FULLY_CONNECTED": FullyConnectedOptions,
}


def shape(t):
    return tuple(map(int, t.ShapeAsNumpy())) if t.ShapeLength() else ()


def graph(data):
    """Decode a TFL3 flatbuffer using Vela's generated schema only."""
    require(len(data) >= 12 and data[4:8] == b"TFL3", "Expected a TFL3 flatbuffer")
    m = Model.GetRootAs(data, 0)
    require(m.Version() == 3 and m.SubgraphsLength() == 1, "Expected one TFLite v3 subgraph")
    g = m.Subgraphs(0)
    nodes = []
    for k in range(g.OperatorsLength()):
        op = g.Operators(k)
        require(op.OpcodeIndex() < m.OperatorCodesLength(), "Invalid opcode index")
        code = m.OperatorCodes(op.OpcodeIndex())
        kind = OPS.get(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()), "UNKNOWN")
        if kind == "CUSTOM":
            kind = "CUSTOM:" + (code.CustomCode() or b"").decode(errors="replace")
        for j in range(op.InputsLength()):
            require(-1 <= op.Inputs(j) < g.TensorsLength(), f"Invalid input index at node {k}")
        for j in range(op.OutputsLength()):
            require(0 <= op.Outputs(j) < g.TensorsLength(), f"Invalid output index at node {k}")
        nodes.append((kind, op))
    require(nodes and g.InputsLength() and g.OutputsLength(), "Empty graph")
    for idx in (*g.InputsAsNumpy(), *g.OutputsAsNumpy()):
        require(0 <= idx < g.TensorsLength(), "Invalid graph I/O index")
    return m, g, nodes


def _affine(t, unsigned=False):
    quant = t.Quantization()
    dtype = "UINT8" if unsigned else "INT8"
    require(
        TYPES[t.Type()] == dtype
        and quant is not None
        and quant.ScaleLength() == quant.ZeroPointLength() == 1,
        f"Expected one {dtype} activation scale and zero point",
    )
    s, z = quant.Scale(0), quant.ZeroPoint(0)
    lo = 0 if unsigned else -128
    require(isfinite(s) and s > 0 and lo <= z <= lo + 255, "Invalid affine domain")
    return s, z


def q(t):
    return _affine(t)


def _mean_multiplier(ratio, area):
    """Fold the spatial divisor into a Q31 mantissa after quantizing the ratio.

    For non-power-of-two shapes, normalizing the combined ratio a second
    time changes the first right shift and therefore some rounding ties.
    """
    mantissa, exponent = frexp(ratio)
    multiplier = int(mantissa * (1 << 31) + 0.5)
    if multiplier == 1 << 31:
        multiplier >>= 1
        exponent += 1
    shift = min(area.bit_length() - 1, 31 + exponent)
    require(shift >= 0 and 0 <= shift - exponent <= 31, "MEAN scale requires an unsupported shift")
    multiplier = (multiplier << shift) // area
    require(0 < multiplier < 1 << 31, "Invalid MEAN multiplier")
    return multiplier, 32 | (shift - exponent)


def _ratio(value):
    for shift in range(31, -1, -1):
        mul = round(value * (1 << shift))
        if 0 < mul < 1 << 31:
            return mul, shift
    raise ValueError(f"Unrepresentable multiplier {value}")


def _softmax_table(op, x, y):
    beta = options(op, SoftmaxOptions).Beta()
    sx, _ = q(x)
    require(q(y) == (1 / 256, -128) and isfinite(beta) and beta > 0, "Invalid Softmax domain or beta")
    return np.rint((1 << 20) * np.exp(-np.arange(256) * sx * beta)).astype("<u4").tobytes()


def _pad_pair(n, k, stride, dilation, same):
    total = max(((n - 1) // stride) * stride + (k - 1) * dilation + 1 - n, 0) if same else 0
    return total // 2, total - total // 2


def _constant(m, t, dtype, kind):
    require(
        TYPES[t.Type()] == kind and not t.IsVariable() and not t.Sparsity(), f"Expected dense {kind} constant"
    )
    require(t.Buffer() < m.BuffersLength(), "Missing static buffer")
    raw = m.Buffers(t.Buffer())
    require(
        raw.DataLength() > 0 and raw.DataLength() == prod(shape(t)) * np.dtype(dtype).itemsize,
        f"Missing or malformed {kind} constant",
    )
    return np.frombuffer(raw.DataAsNumpy(), dtype).reshape(shape(t))


def _metadata(kind, op, t, read):
    """Evaluate shape-only expressions, never values from activation tensors."""
    if kind == "SHAPE":
        return np.array(shape(t(op.Inputs(0))), dtype="<i4")
    if kind == "STRIDED_SLICE":
        cfg = options(op, StridedSliceOptions)
        require(
            not (cfg.NewAxisMask() or cfg.EllipsisMask() or cfg.BeginMask() or cfg.EndMask())
            and cfg.ShrinkAxisMask() == 1,
            "Only static shape vector index is supported",
        )
        data, start, end, strides = (read(op.Inputs(j)) for j in range(4))
        require(
            data.ndim == 1
            and start.shape == end.shape == strides.shape == (1,)
            and strides[0] == 1
            and -len(data) <= start[0] < len(data),
            "Invalid static shape slice",
        )
        return np.asarray(data[start[0]])
    cfg = options(op, PackOptions)
    require(cfg.Axis() in (0, -1) and cfg.ValuesCount() == op.InputsLength(), "Expected scalar shape pack")
    values = [read(i) for i in op.InputsAsNumpy()]
    require(all(v.ndim == 0 for v in values), "Expected shape scalars")
    return np.asarray(values, dtype="<i4")


def _reshape(op, tx, ty, read):
    if op.InputsLength() == 2:
        dims = read(op.Inputs(1))
        require(dims.ndim == 1, "Expected a static reshape vector")
    else:
        cfg = options(op, ReshapeOptions)
        dims = cfg.NewShapeAsNumpy()
    seq = tuple(map(int, dims))
    target = shape(ty)
    require(
        len(seq) == len(target)
        and seq.count(-1) <= 1
        and all(d in (-1, v) for d, v in zip(seq, target))
        and prod(shape(tx)) == prod(target)
        and q(tx) == q(ty),
        "Invalid reshape or quantization change",
    )


def options(op, cls):
    opt = op.BuiltinOptions()
    require(opt is not None, f"Expected {cls.__name__}")
    cfg = cls()
    cfg.Init(opt.Bytes, opt.Pos)
    return cfg


def hwc(tensor):
    dims = shape(tensor)
    require(len(dims) in (2, 3, 4) and dims[0] == 1 and min(dims) > 0, f"未映射维数 {dims}")
    return (1,) * (4 - len(dims)) + dims[1:]


def inspect(m, g, nodes):
    """Report physical lower bounds for direct mapping. This is not a placement test."""
    t = g.Tensors

    def describe(i):
        return TYPES[t(i).Type()] + "[" + ",".join(map(str, shape(t(i)))) + "]"

    weights = 0
    peak = 0
    blockers = []
    largest_c = largest_hw = 0
    mac_ops = []
    types = Counter()
    for kind, op in nodes:
        if kind in OPTIONS:
            wt = t(op.Inputs(1))
            types[TYPES[wt.Type()]] += 1
            weights += m.Buffers(wt.Buffer()).DataLength()
            mac_ops.append(kind)
            if kind == "FULLY_CONNECTED":
                largest_c = max(largest_c, *shape(wt))
        if kind in {"PAD", "SHAPE", "STRIDED_SLICE", "RESHAPE", "PACK", "QUANTIZE", "DEQUANTIZE"}:
            continue
        for idx in op.OutputsAsNumpy():
            dims = shape(t(idx))
            if len(dims) in (2, 4):
                peak = max(peak, prod(dims[:-1]) * a.align4(dims[-1]))
                if len(dims) == 4:
                    largest_hw = max(largest_hw, *dims[1:3])
                    largest_c = max(largest_c, dims[-1])
    if g.InputsLength() == 1:
        sh = shape(t(g.Inputs(0)))
        if len(sh) == 4:
            peak = max(peak, prod(sh[:-1]) * a.align4(sh[-1]))
            if nodes[0][0] != "QUANTIZE" or any(k == "CONV_2D" for k in mac_ops):
                largest_hw = max(largest_hw, *sh[1:3])
    if largest_hw > 224:
        blockers.append(f"H/W 最大 {largest_hw} > 224")
    if largest_c > 1280:
        blockers.append(f"通道或 FC 维度 {largest_c} > 1280")
    if weights > (a.A - a.BASE + a.LIST - a.PARAM2):
        blockers.append(f"原始核权重 {weights} B > 4915200 B")
    if peak > a.SLOT_BYTES:
        blockers.append(f"单槽估算 {peak} B > 1310720 B")
    return dict(
        inputs=[describe(i) for i in g.InputsAsNumpy()],
        outputs=[describe(i) for i in g.OutputsAsNumpy()],
        nodes=len(nodes),
        ops=dict(Counter(k for k, _ in nodes)),
        weight_bytes=weights,
        weight_types=dict(types),
        peak_bytes=peak,
        blockers=blockers,
        status="pending",
        cpu=[],
    )


def _pack_weights(m, t, op, ci, co, dw, sx, sy, flags):
    wt = t(op.Inputs(1))
    raw = _constant(m, wt, "i1", "INT8")
    cout = raw.shape[-1] if dw else raw.shape[0]
    qq = wt.Quantization()
    require(
        qq is not None
        and qq.ScaleLength() in (1, cout)
        and qq.ZeroPointLength() in (1, qq.ScaleLength())
        and not np.any(qq.ZeroPointAsNumpy())
        and (qq.ScaleLength() == 1 or qq.QuantizedDimension() == (3 if dw else 0)),
        "Expected symmetric INT8 weights, per-tensor or per-output-channel",
    )
    sw = np.broadcast_to(qq.ScaleAsNumpy().astype("f8"), (cout,))
    require(np.isfinite(sw).all() and np.all(sw > 0), "Invalid weight scales")
    if dw:
        vals = raw.reshape(-1, cout).T
    else:
        vals = np.pad(raw, [(0, 0)] * (raw.ndim - 1) + [(0, ci - raw.shape[-1])]).reshape(cout, -1)
    b = np.zeros(cout, dtype=np.int32)
    if op.InputsLength() > 2 and op.Inputs(2) >= 0:
        bias = t(op.Inputs(2))
        b = _constant(m, bias, "<i4", "INT32")
        bq = bias.Quantization()
        require(
            b.shape == (cout,)
            and bq is not None
            and bq.ScaleLength() in (1, cout)
            and (bq.ScaleLength() == 1 or bq.QuantizedDimension() == 0)
            and not np.any(bq.ZeroPointAsNumpy())
            and np.allclose(bq.ScaleAsNumpy(), sw * sx, rtol=2e-5, atol=0),
            "Bias shape, scale or zero point disagrees with kernel",
        )
    scales = sw * sx / sy
    require(
        np.all(np.abs(b.astype(np.int64)) + np.abs(vals.astype(np.int64)).sum(axis=1) * 255 < 2**31),
        "INT32 累积边界",
    )
    count = a.align4(co)
    block = np.zeros((count, vals.shape[1]), dtype="i1")
    block[:cout] = vals
    table = np.zeros((count, 3), "<i4")
    table[:cout, 0] = b
    # A two-dimensional kernel is FULLY_CONNECTED, even when independent
    # rows use PW commands. LiteRT 2.1.2 BUILTIN_REF rounds FC once, with
    # half ties away from zero. Its INT8 spatial convolutions use two shifts.
    fc = raw.ndim == 2
    if fc:
        flags["fc_single"] += 1
    for i, s in enumerate(scales):
        if s < 2**-32 and (abs(int(b[i])) + np.abs(vals[i].astype("i8")).sum() * 255) * s < 0.5:
            table[i, 1:] = 0, 31
        elif fc:
            table[i, 1:] = _ratio(s)
        else:
            try:
                table[i, 1:] = normalized_multiplier(s)
            except ValueError:
                table[i, 1:] = _ratio(s)
                flags["single_round_channels"] += 1
    return block.reshape(-1, 4, vals.shape[1]).transpose(0, 2, 1).tobytes(), table.tobytes()


class NodeError(ValueError):
    """Record the first failed graph node for prefix selection."""

    def __init__(self, index, kind, detail):
        self.index = index
        super().__init__(f"TFLite #{index} {kind}: {detail}")


def lower(m, g, nodes, row, *, device_io=True):
    """Lower a full graph or an explicit one-input, one-output region.

    g supplies Tensors(), Inputs(), Outputs() and their lengths. IDs refer
    to the original model, including in the returned pre/post recipe. A
    negative ID identifies NPU-only scratch storage.
    """
    from .layout import normalize_layout, lower_layout
    from .routing import concatenate, pyramid_pool

    g = normalize_layout(m, g, nodes)
    t = g.Tensors
    require(g.InputsLength() == 1 and g.OutputsLength() >= 1, "Expected one input and at least one output")
    outputs = [int(g.Outputs(k)) for k in range(g.OutputsLength())]
    require(device_io or len(outputs) == 1, "Host I/O slicing requires one output")
    aliases, pads, steps, tensors, records = {}, {}, [], {}, []
    image, head = g.Inputs(0), g.Outputs(0)
    initial = image
    cpu = []
    pre = []
    post = []
    flags = Counter()
    metadata = {}
    from .elementwise import lower_elementwise
    from .tiling import lower_prefix
    from .wide_fc import lower_wide_fc
    from .temporal import lower_temporal

    skip = set()
    folded = set()
    pools = {}
    pool_tensor = {}
    prefix = lower_prefix(m, g, nodes)
    first, prefix_cmd, prefix_params, prefix_steps = 0, b"", b"", []
    if prefix:
        first, image, prefix_cmd, prefix_params, prefix_steps = prefix
        flags["tiled_prefix"] += 1
    allocated = len(prefix_params)
    constant_owner = {}
    reused = {}

    def const(i):
        return metadata[i] if i in metadata else _constant(m, t(i), "<i4", "INT32")

    def temp():
        return -1 - len(steps)

    def alias(i):
        return aliases.get(i, i)

    def shape_set(key, dims):
        h, w, c = dims
        tensors[key] = {"shape": (1, c, h, w)}

    if prefix:
        # A valid region can consist solely of the tiled convolution.
        shape_set(image, hwc(t(image)))

    def emit(
        code,
        x,
        y,
        ins,
        outs,
        zx,
        zy,
        *,
        rhs=None,
        zr=0,
        record=(b"", b""),
        act="NONE",
        sy=None,
        stride=1,
        pad=(0, 0, 0, 0),
        window=None,
        scales=(0, 0, 0, 0),
    ):
        nonlocal allocated
        h, w, ci = ins
        oh, ow, co = outs
        if record[0]:
            # Reuse only complete byte-identical records, including bias and
            # per-channel multipliers. LUTs must always remain in bank 1.
            key = (code in a.WEIGHTED, record)
            owner = constant_owner.setdefault(key, len(steps))
            size = len(record[0]) + len(record[1])
            if owner == len(steps):
                allocated += size
            else:
                flags["shared_constant_bytes"] += size
                reused[len(steps)] = owner
                record = (b"", b"")
        require(
            allocated <= a.A - a.BASE + a.LIST - a.PARAM2,
            f"Constants exceed 4915200 bytes ({allocated} bytes)",
        )
        require(
            min(h, w, oh, ow, ci, co) > 0 and max(h, w, oh, ow) <= 224 and max(ci, co) <= 1280,
            f"形状 {ins} → {outs} 超出单条指令",
        )
        require(
            max(h * w * a.align4(ci), oh * ow * a.align4(co)) <= a.SLOT_BYTES,
            "Feature tensor exceeds 1.25 MiB",
        )
        require(len(steps) < a.MAX_COMMANDS, "Too many NPU launches")
        require(act in ("NONE", "RELU", "RELU6"), "融合 " + act)
        clip = (-128, 127) if act == "NONE" else (zy, 127)
        if act == "RELU6" and sy >= 6 / 255:
            # LiteRT divides in float32 and rounds a positive half upward.
            # At scale float32(6 / 127.5), double division lands just below the tie.
            clip = (zy, min(127, zy + int(float(np.float32(6) / np.float32(sy)) + 0.5)))
        step = dict(
            node=i,
            kind=kind,
            code=code,
            x=x,
            y=y,
            rhs=rhs,
            hin=h,
            win=w,
            cin=ci,
            cout=co,
            hout=oh,
            wout=ow,
            zx=zx,
            zm=zx if code == a.ADD else zy,
            zr=zr,
            zy=zy,
            clip=clip,
            stride=stride,
            pads=pad,
            scales=scales,
            flags=(a.F_RELU if act != "NONE" else 0),
        )
        if window:
            step.update(flags=step["flags"] | a.F_WINDOW, window=window)
        if x not in tensors:
            shape_set(x, ins)
        shape_set(y, outs)
        steps.append(step)
        records.append(record)

    def copy(x, y, ins, outs, copies):
        # Represent the whole transfer as one SSA edge. Resolve base addresses
        # only after allocation, expanding to individual MOVE descriptors then.
        require(copies and max(prod(ins), prod(outs)) <= a.SLOT_BYTES, "Invalid MOVE tensor size")
        if x not in tensors:
            shape_set(x, ins)
        shape_set(y, outs)
        device_io_ops.check_copies(copies, a.tensor_bytes(tensors[x]), a.tensor_bytes(tensors[y]))
        steps.append(dict(node=i, kind=kind, code=a.SOFTMAX, x=x, y=y, rhs=None, copies=copies))
        records.append((b"", b""))

    def lower_node(i, kind, op):
        nonlocal image, head
        require(
            op.InputsLength() >= 1 and op.Inputs(0) >= 0 and op.OutputsLength() == 1,
            "Expected a data input and a single output",
        )
        x, y = op.Inputs(0), op.Outputs(0)
        tx, ty = t(x), t(y)
        require(
            not tx.IsVariable() and not ty.IsVariable() and all(d > 0 for d in shape(tx) + shape(ty)),
            "Variable or non-positive shape",
        )
        require(all(j not in pads for j in op.InputsAsNumpy()[1:]), "PAD may only feed convolution data")
        if lower_temporal(m, g, nodes, i, image, emit, aliases, const, folded, flags):
            return
        if lower_elementwise(m, g, kind, op, alias, emit, temp, flags, pads, nodes, i, skip):
            return
        if x in pads:
            require(kind in ("CONV_2D", "DEPTHWISE_CONV_2D"), "PAD must feed a convolution")
        if lower_layout(g, kind, op, alias, aliases, const, copy, flags):
            return
        if kind == "QUANTIZE" or kind == "DEQUANTIZE":
            require(shape(tx) == shape(ty), "Quantization changed shape")
        if kind == "QUANTIZE" and "UINT8" in (TYPES[tx.Type()], TYPES[ty.Type()]):
            # The ROM is indexed by the low unsigned byte. Flipping bit 7 converts
            # between matching UINT8 and INT8 domains, including RGBx tensors.
            u8 = TYPES[tx.Type()] == "UINT8"
            sx, zx = _affine(tx, u8)
            sy, zy = _affine(ty, not u8)
            # Near-identical exported scales sometimes differ by one ULP.
            # Bound the discrepancy for *all* byte codes well below half a step.
            require(abs(sx / sy - 1) * 255 < 0.25 and zx - zy == (128 if u8 else -128), "UINT8 非偏移量化")
            h, w, c = hwc(tx)
            dims = (h, w, a.align4(c))
            emit(
                a.LUT,
                alias(x),
                y,
                dims,
                dims,
                0,
                0,
                record=((np.arange(256, dtype="u1") ^ 128).tobytes(), b""),
            )
            flags["uint8_lut"] += 1
            return
        if kind == "QUANTIZE" and x == image and TYPES[tx.Type()] == "FLOAT32":
            require(not steps and not device_io, "Host operations required: FLOAT32 input quantization")
            q(ty)
            cpu.append("QUANTIZE FLOAT32→INT8")
            pre.append(("quant", x, y))
            image = y
            return
        if kind == "TRANSPOSE" and x == image:
            perm = const(op.Inputs(1))
            require(
                not steps
                and q(tx) == q(ty)
                and perm.ndim == 1
                and sorted(perm) == list(range(len(shape(tx))))
                and tuple(shape(tx)[k] for k in perm) == shape(ty),
                "Invalid input transpose",
            )
            if device_io:
                require(tuple(perm) == (0, 2, 1, 3), "Only an H/W transpose is available on device")
                h, w, c = hwc(tx)
                copy(x, y, (h, w, a.align4(c)), (w, h, a.align4(c)), device_io_ops.transpose_hw(h, w, c))
                flags["transpose_move"] += 1
                return
            cpu.append("TRANSPOSE")
            pre.append(("transpose", x, y, perm))
            image = y
            return
        if kind == "DEQUANTIZE" and y in outputs:
            if device_io:
                require(TYPES[ty.Type()] == "FLOAT32", "Expected a terminal FLOAT32 tensor")
                device_io_ops.dequantize(emit, temp, copy, alias(x), y, shape(tx), *q(tx), flags)
                return
            require(
                TYPES[ty.Type()] == "FLOAT32" and i == len(nodes) - 1, "Expected final FLOAT32 dequantization"
            )
            q(tx)
            cpu.append("DEQUANTIZE INT8→FLOAT32")
            post.append((kind, x, y))
            head = x
            return
        if kind in ("SHAPE", "STRIDED_SLICE", "PACK") and TYPES[ty.Type()] == "INT32":
            metadata[y] = _metadata(kind, op, t, const)
            require(metadata[y].shape == shape(ty), "Shape metadata mismatch")
            return
        if kind == "RESHAPE":
            _reshape(op, tx, ty, const)
            if lower_wide_fc(m, g, nodes, i, alias, emit, copy, temp, flags, skip, tensors):
                return
            if x == image and not steps:
                pre.append(("reshape", x, y))
                image = y
                return
            require(prod(shape(tx)[:-1]) == prod(shape(ty)[:-1]) == 1, "RESHAPE 需重新排列数据")
            aliases[y] = alias(x)
            return
        if kind == "PAD":
            spec = const(op.Inputs(1))
            require(
                y not in outputs
                and spec.shape == (4, 2)
                and not spec[[0, 3]].any()
                and np.all((spec >= 0) & (spec <= 7))
                and tuple(np.array(shape(tx)) + spec.sum(axis=1)) == shape(ty),
                "PAD 未满足卷积融合条件",
            )
            require(q(tx) == q(ty), "PAD 改变量化域")
            pads[y] = tuple(map(int, spec[1:3].ravel()))
            aliases[y] = alias(x)
            return
        require(TYPES[tx.Type()] == TYPES[ty.Type()] == "INT8", "运行张量非 INT8")
        (sx, zx), (sy, zy) = q(tx), q(ty)
        source = alias(x)
        h, w, nic = hwc(t(pool_tensor.get(source, source)))
        oh, ow, noc = hwc(ty)
        ci, co = a.align4(nic), a.align4(noc)
        if kind in OPTIONS:
            require(op.InputsLength() in (2, 3) and op.Inputs(1) >= 0, "Missing kernel")
            cfg = options(op, OPTIONS[kind]) if op.BuiltinOptions() or kind != "FULLY_CONNECTED" else None
            act = ACTS[cfg.FusedActivationFunction()] if op.BuiltinOptions() else "NONE"
            dw, fc = kind == "DEPTHWISE_CONV_2D", kind == "FULLY_CONNECTED"
            pad = (0, 0, 0, 0)
            window = None
            sh = sw = 1
            if fc:
                require(
                    (h, w) == (oh, ow)
                    and shape(t(op.Inputs(1))) == (noc, nic)
                    and (not op.BuiltinOptions() or cfg.WeightsFormat() == 0),
                    "Unsupported FC shape or format",
                )
                code = a.FC if h * w == 1 else a.PW
                co = noc if code == a.FC else co
            else:
                outer, kh, kw, inner = shape(t(op.Inputs(1)))
                require(
                    (outer, inner) == ((1, nic) if dw else (noc, nic)) and (not dw or nic == noc),
                    "Grouped or mismatched convolution",
                )
                sh, sw = cfg.StrideH(), cfg.StrideW()
                dy, dx = cfg.DilationHFactor(), cfg.DilationWFactor()
                require(
                    min(sh, sw, dy, dx) > 0
                    and max(sh, sw, dy, dx) <= 2
                    and min(kh, kw) > 0
                    and max(kh, kw) <= 16
                    and cfg.Padding() in (Padding.VALID, Padding.SAME),
                    "Invalid window, stride, dilation or padding",
                )
                require(not dw or cfg.DepthMultiplier() == 1, "DW 通道倍率非 1")
                same = cfg.Padding() == Padding.SAME
                require(x not in pads or not same, "双重填充")
                pad = pads.get(x, _pad_pair(h, kh, sh, dy, same) + _pad_pair(w, kw, sw, dx, same))
                eh, ew = (kh - 1) * dy + 1, (kw - 1) * dx + 1
                require(
                    max(pad) <= 7
                    and max(pad[:2]) < eh
                    and max(pad[2:]) < ew
                    and (oh, ow) == ((h + sum(pad[:2]) - eh) // sh + 1, (w + sum(pad[2:]) - ew) // sw + 1),
                    "Unsupported convolution padding or result shape",
                )
                if not dw and (kh, kw, sh, sw) == (1, 1, 1, 1):
                    code = a.PW
                elif not dw and nic == 3 and kh == kw == 3 and sh == sw and dy == dx == 1 and same:
                    code = a.CONV3
                    ci = 3
                elif (
                    not dw
                    and kh == kw == 3
                    and dy == dx == 1
                    and sh == sw
                    and 9 * ci > 2044
                    and pad == _pad_pair(h, 3, sh, 1, True) + _pad_pair(w, 3, sw, 1, True)
                ):
                    # The fixed 3x3 path streams one tap at a time for wide
                    # channels. Only explicit F_WINDOW uses the 2044-term cap.
                    code = a.DENSE3
                    flags["wide_dense"] += 1
                else:
                    code = a.DW if dw else a.DENSE3
                    require(
                        (dw and max(kh, kw) <= 8 and (eh <= 8 or w <= 114))
                        or (not dw and kh * kw * ci <= 2044),
                        f"窗口 {kh}×{kw}×{ci} 超限",
                    )
                    window = dict(kh=kh, kw=kw, sx=sw, dy=dy, dx=dx)
            require(
                max(h, w, oh, ow) <= 224 and max(ci, co) <= 1280,
                f"Geometry {(h, w, ci)} → {(oh, ow, co)} exceeds H/W/C limits",
            )
            rec = _pack_weights(m, t, op, ci, co, dw, sx, sy, flags)
            emit(
                code,
                source,
                y,
                (h, w, ci),
                (oh, ow, co),
                zx,
                zy,
                record=rec,
                act=act,
                sy=sy,
                stride=sh,
                pad=pad,
                window=window,
            )
        elif kind == "ADD":
            r = op.Inputs(1)
            require(shape(tx) == shape(t(r)) == shape(ty), "ADD 需要广播")
            sr, zr = q(t(r))
            try:
                scales = add16_scales(sx, sr, sy, zx, zr, zy)
            except ValueError:
                from .add_fallback import joint_scales

                scales = joint_scales(sx, sr, sy, zx, zr, zy)
                flags["joint_add16"] += 1
            act = ACTS[options(op, AddOptions).FusedActivationFunction()] if op.BuiltinOptions() else "NONE"
            emit(
                a.ADD,
                source,
                y,
                (h, w, ci),
                (oh, ow, co),
                zx,
                zy,
                rhs=alias(r),
                zr=zr,
                act=act,
                sy=sy,
                scales=scales,
            )
        elif kind == "MAX_POOL_2D":
            cfg = options(op, Pool2DOptions)
            kh, kw = cfg.FilterHeight(), cfg.FilterWidth()
            sh, sw = cfg.StrideH(), cfg.StrideW()
            if (
                kh == kw
                and kh >= 5
                and sh == sw == 1
                and cfg.Padding() == Padding.SAME
                and (h, w, nic) == (oh, ow, noc)
                and q(tx) == q(ty)
                and ACTS[cfg.FusedActivationFunction()] == "NONE"
            ):
                pyramid_pool(emit, temp, source, y, (h, w, ci), zx, kh, pools, aliases, flags)
                # A larger pool may have materialized this radius in scratch
                # before its corresponding TFLite tensor was seen.
                if alias(y) < 0:
                    pool_tensor[alias(y)] = y
                return
            require(
                sh == sw
                and sh in (1, 2)
                and 1 <= min(kh, kw)
                and max(kh, kw) <= 5
                and q(tx) == q(ty)
                and ACTS[cfg.FusedActivationFunction()] == "NONE",
                "池化窗口、步长或量化域",
            )
            same = cfg.Padding() == Padding.SAME
            pad = _pad_pair(h, kh, sh, 1, same) + _pad_pair(w, kw, sw, 1, same)
            require(
                max(pad) <= 2
                and (oh, ow, noc)
                == ((h + sum(pad[:2]) - kh) // sh + 1, (w + sum(pad[2:]) - kw) // sw + 1, nic),
                "Invalid pooling dimensions",
            )
            emit(
                a.MAXPOOL,
                source,
                y,
                (h, w, ci),
                (oh, ow, co),
                zx,
                zy,
                pad=pad,
                stride=sh,
                scales=((kh << 8) | kw, 0, 0, 0),
            )
        elif kind == "CONCATENATION":
            cfg = options(op, ConcatenationOptions)
            keys = list(map(int, op.InputsAsNumpy()))
            require(
                cfg.Axis() in (-1, len(shape(tx)) - 1)
                and ACTS[cfg.FusedActivationFunction()] == "NONE"
                and all(k >= 0 and shape(t(k))[:-1] == shape(ty)[:-1] and q(t(k)) == q(ty) for k in keys)
                and sum(shape(t(k))[-1] for k in keys) == noc,
                "Invalid channel concatenation shape or domain",
            )
            concatenate(emit, temp, [(alias(k), shape(t(k))[-1]) for k in keys], y, h, w, zy, flags)
        elif kind in ("AVERAGE_POOL_2D", "MEAN"):
            if kind == "MEAN":
                require(set(const(op.Inputs(1)).ravel()) == {1, 2}, "非 H/W 平均")
            else:
                cfg = options(op, Pool2DOptions)
                require(
                    (cfg.FilterHeight(), cfg.FilterWidth()) == (h, w)
                    and ACTS[cfg.FusedActivationFunction()] == "NONE",
                    "局部平均池",
                )
            require((oh, ow, noc) == (1, 1, nic), "非全图均值")
            if kind == "MEAN" and max(h, w) <= 8:
                # Keep the sum in the MAC accumulator, then requantize only once.
                mul, shift = _mean_multiplier(sx / sy, h * w)
                record = (
                    bytes([1]) * (h * w * ci),
                    np.tile(np.array([0, mul, shift], "<i4"), (ci, 1)).tobytes(),
                )
                emit(
                    a.DW,
                    source,
                    y,
                    (h, w, ci),
                    (1, 1, ci),
                    zx,
                    zy,
                    record=record,
                    window=dict(kh=h, kw=w, sx=1, dy=1, dx=1),
                )
                flags["mean_dw"] += 1
                return
            if kind == "MEAN" and h * w * 4 <= 1280:
                # Transpose the [pixel, C/4] word matrix. Every output position
                # of the PW now reduces the same four lanes over all pixels.
                # Keep partial sums in the MAC until the final Q31 rounding.
                mul, shift = _mean_multiplier(sx / sy, h * w)
                weight = np.tile(np.eye(4, dtype="i1"), (h * w, 1)).tobytes()
                table = np.tile(np.array([0, mul, shift], "<i4"), (4, 1)).tobytes()
                if ci > 4:
                    try:
                        gh, gw = device_io_ops.vector_grid(ci // 4)
                    except ValueError:
                        pass  # e.g. a prime number of OC4 groups above 224
                    else:
                        src = (h, w, ci)
                        packed = (gh, gw, h * w * 4)
                        buf = temp()
                        copy(source, buf, src, packed, device_io_ops.transpose_words(h * w, ci // 4))
                        emit(a.PW, buf, y, packed, (gh, gw, 4), zx, zy, record=(weight, table))
                        shape_set(y, (1, 1, ci))
                        flags["mean_move_pw"] += 1
                        return
                prior = None
                for offset in range(0, ci, 4):
                    group = temp()
                    emit(a.SLICE, source, group, (h, w, ci), (h, w, 4), zx, zx, scales=(offset, 0, 0, 0))
                    part = y if ci == 4 else temp()
                    emit(a.PW, group, part, (1, 1, h * w * 4), (1, 1, 4), zx, zy, record=(weight, table))
                    if prior is None:
                        prior = part
                    else:
                        merged = y if offset + 4 == ci else temp()
                        emit(
                            a.CONCAT,
                            prior,
                            merged,
                            (1, 1, offset),
                            (1, 1, offset + 4),
                            zy,
                            zy,
                            rhs=part,
                            zr=zy,
                        )
                        prior = merged
                flags["mean_pw"] += 1
                return
            gap = y if q(tx) == q(ty) else temp()
            z = 0 if kind == "AVERAGE_POOL_2D" else zx
            emit(a.GAP, source, gap, (h, w, ci), (1, 1, ci), z, z)
            if gap != y:
                flags["gap_rescale"] += 1
                emit(
                    a.ADD,
                    gap,
                    y,
                    (1, 1, ci),
                    (1, 1, ci),
                    zx,
                    zy,
                    rhs=gap,
                    zr=zx,
                    scales=(*_ratio(sx / sy), 0, 0),
                )
        elif kind == "SOFTMAX":
            require((h, w, nic) == (oh, ow, noc), "SOFTMAX 形状")
            rec = (_softmax_table(op, tx, ty), b"")
            require(h * w * ci <= 1280, "Softmax vector bundle exceeds 1280 channels")
            if h * w == 1:
                emit(a.SOFTMAX, source, y, (1, 1, nic), (1, 1, noc), zx, zy, record=rec)
            else:
                prior = None
                for offset in range(0, h * w * ci, ci):
                    vector = temp()
                    emit(
                        a.SLICE,
                        source,
                        vector,
                        (1, 1, h * w * ci),
                        (1, 1, ci),
                        zx,
                        zx,
                        scales=(offset, 0, 0, 0),
                    )
                    part = temp()
                    emit(a.SOFTMAX, vector, part, (1, 1, nic), (1, 1, noc), zx, zy, record=rec)
                    if prior is None:
                        prior = part
                    else:
                        merged = y if offset + ci == h * w * ci else temp()
                        emit(
                            a.CONCAT,
                            prior,
                            merged,
                            (1, 1, offset),
                            (1, 1, offset + ci),
                            zy,
                            zy,
                            rhs=part,
                            zr=zy,
                        )
                        prior = merged
        elif kind in ("RESIZE_NEAREST_NEIGHBOR", "RESIZE_BILINEAR"):
            linear = kind == "RESIZE_BILINEAR"
            cfg = options(op, ResizeBilinearOptions if linear else ResizeNearestNeighborOptions)
            require(
                q(tx) == q(ty)
                and (oh, ow, noc) == (2 * h, 2 * w, nic)
                and not cfg.AlignCorners()
                and tuple(const(op.Inputs(1))) == (oh, ow),
                "Only exact 2x resize supported",
            )
            if linear and cfg.HalfPixelCenters():
                from .resize import lower_half_pixel

                lower_half_pixel(emit, copy, temp, source, y, h, w, ci, flags)
                return
            require(not linear or w * ci // 4 <= 2047, "BILINEAR2 row exceeds 2047 words")
            emit(a.BILINEAR2 if linear else a.UP2, source, y, (h, w, ci), (oh, ow, co), zx, zy)
        elif kind in ("MINIMUM", "MAXIMUM"):
            r = t(op.Inputs(1))
            require(
                q(tx) == q(r) == q(ty) and shape(tx) == shape(ty) and shape(r) == (nic,),
                "Expected constant channel-wise extremum with identical quantization",
            )
            # Materialize per-channel constants from a tiny GAP vector. A zero
            # depthwise kernel plus integer bias makes this input-independent.
            anchor = temp()
            emit(a.GAP, source, anchor, (h, w, ci), (1, 1, ci), zx, zx)
            vector = temp()
            table = np.zeros((ci, 3), "<i4")
            table[:nic, 0] = _constant(m, r, "i1", "INT8").astype("i4") - zx
            table[:, 1] = 1
            emit(
                a.DW,
                anchor,
                vector,
                (1, 1, ci),
                (1, 1, ci),
                zx,
                zx,
                window=dict(kh=1, kw=1, sx=1, dy=1, dx=1),
                record=(bytes(ci), table.tobytes()),
            )
            mode = 3 if kind == "MINIMUM" else 4
            emit(
                a.EW,
                source,
                y,
                (h, w, ci),
                (h, w, ci),
                zx,
                zx,
                rhs=vector,
                zr=zx,
                pad=(mode | 24, 0, 0, 0),
                scales=(1, 0, 0, 0),
            )
        elif kind in ("LOGISTIC", "QUANTIZE", "RELU", "RELU6"):
            from .elementwise import _table

            require(shape(tx) == shape(ty), "Unexpected LUT output geometry")
            lut = _table(kind, (sx, zx), (sy, zy), version=m.OperatorCodes(op.OpcodeIndex()).Version())
            emit(a.LUT, source, y, (h, w, ci), (oh, ow, co), zx, zy, record=(lut.tobytes(), b""))
        else:
            raise ValueError("整图未映射该算子")

    for i, (kind, op) in enumerate(nodes):
        if i < first or i in skip:
            continue
        try:
            lower_node(i, kind, op)
        except (ValueError, IndexError, KeyError, OverflowError, StructError) as exc:
            raise NodeError(i, kind, exc) from exc
    require(steps or prefix_cmd, "No NPU commands")
    require(image in tensors, "NPU graph does not consume its declared input")
    heads = [alias(k) for k in (outputs if device_io else [head])]
    require(all(k in tensors for k in heads), "An output was not materialized")
    # A tiled prologue references constants relative to BASE. Reserve that
    # prefix in bank 1 before the ordinary two-bank placement pass.
    if prefix_params:
        params, params2, pointers = place_constants(
            [{"code": a.LUT}, *steps], [(prefix_params, b""), *records]
        )
        pointers = pointers[1:]
    else:
        params, params2, pointers = place_constants(steps, records)
    for index, owner in reused.items():
        pointers[index] = pointers[owner]
    moves = {}
    try:
        try:
            addresses, outs = allocate(steps, tensors, image, heads, bool(params2))
        except ValueError as original:
            if "no free slot" not in str(original):
                raise
            from .placement import schedule

            try:
                addresses, outs, moves = schedule(steps, tensors, image, heads, bool(params2))
            except ValueError:
                raise original from None
            flags["spill_moves"] = sum(len(v) for v in moves.values())
    except ValueError as exc:
        # The common allocator identifies a failed command by its launch index.
        message = str(exc)
        if message.startswith("Command "):
            index = message.split()[1].rstrip(":")
            if index.isdecimal() and int(index) < len(steps):
                failed = steps[int(index)]
                raise NodeError(failed["node"], failed["kind"], message) from exc
        raise
    binary = bytearray(prefix_cmd)
    emitted = list(prefix_steps)
    for index, (step, addr, ptr) in enumerate(zip(steps, addresses, pointers, strict=True)):
        for buf in moves.get(index, ()):
            binary.extend(buf)
            emitted.append(dict(node=step["node"], kind="MOVE"))
        if "copies" in step:
            for buf in device_io_ops.move_descriptors(step["copies"], addr[0], addr[2]):
                binary.extend(buf)
                emitted.append(dict(node=step["node"], kind=step["kind"]))
                flags["layout_moves"] += 1
        else:
            binary.extend(pack_descriptor(step, addr, ptr))
            emitted.append(step)
    steps = emitted
    descriptors = bytes(binary)
    require(len(descriptors) == len(steps) * a.DESC.size, "Descriptor metadata mismatch")
    cmd = encode(descriptors)
    require(decode(cmd) == descriptors, "v2 编码往返失败")
    heads = [
        dict(
            name=pool_tensor.get(k, k),
            address=outs[k],
            bytes=(
                4 * prod(shape(t(k)))
                if k >= 0 and TYPES[t(k).Type()] == "FLOAT32"
                else a.tensor_bytes(tensors[k])
            ),
        )
        for k in heads
    ]
    row.update(
        cpu=cpu,
        launches=len(steps),
        words=len(cmd) // 4,
        params=len(params) + len(params2),
        flags=dict(flags),
    )
    return SimpleNamespace(
        params=params,
        params2=params2,
        cmd=cmd,
        heads=heads,
        steps=steps,
        image=initial if prefix else image,
        initial=initial,
        pre=pre,
        post=post,
        head=heads[0]["name"],
    )
