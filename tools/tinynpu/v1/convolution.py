"""Lower Conv, Gemm and MatMul into OC-major weights and quantized MAC operations."""

import numpy as np

from .abi import CONV3, DENSE3, DW, DW5, F_WINDOW, FC, PW
from .geometry import attrs, check_window, logical_dims, pad_for_window
from .lowering_context import LoweringContext
from .quantization import quantize_weights


def _fixed_axis(size, stride, radius, pads):
    """Fixed windows support symmetric padding or SAME_UPPER on an even stride-two axis."""
    return pads == (radius, radius) or (stride == 2 and size % 2 == 0 and pads == (radius - 1, radius))


def _subsample(ctx: LoweringContext, x, ci, oh, ow):
    """TNHY has no explicit windows. Sample every second pixel with a center-only DW."""
    sample = ctx.name("pw_stride2")
    weights = np.zeros((ci, 9), dtype=np.int8)
    weights[:, 4] = 1
    ctx.emit(
        DW,
        x,
        sample,
        (1, ci, oh, ow),
        domain=ctx.domain(x),
        stride=2,
        pads=(1, 1, 1, 1),
        weights=weights,
        qparams=np.tile([0, 1, 0], (ci, 1)).astype(np.int64),
        weight_scales=np.ones(ci),
    )
    return sample


def conv(ctx: LoweringContext, node, y):
    """Select fixed or parameterized convolution and map OIHW weights to OC-major rows."""
    a = attrs(node)
    x = ctx.physical(node.input[0])
    ih, iw, ci = ctx.dims(x)
    oh, ow, co = logical_dims(ctx.shape(y))
    if len(ctx.shape(node.input[0])) != 4 or len(ctx.shape(y)) != 4:
        raise ValueError("Conv expects NCHW")
    w = ctx.constant(node.input[1])
    if w.ndim != 4 or w.shape[0] != co:
        raise ValueError("Conv expects constant OIHW weights")
    kh, kw = w.shape[2:]
    dilation = list(a.get("dilations", [1, 1]))
    if list(a.get("kernel_shape", [kh, kw])) != [kh, kw]:
        raise ValueError("Conv kernel shape disagrees with OIHW weights")
    strides = list(a.get("strides", [1, 1]))
    if len(strides) != 2 or len(dilation) != 2 or any(v not in (1, 2) for v in strides + dilation):
        raise ValueError("Conv requires two strides and dilations in 1..2")
    stride, stride_w = strides
    dy, dx = dilation
    eh, ew = 1 + (kh - 1) * dy, 1 + (kw - 1) * dx
    group = int(a.get("group", 1))
    pads = pad_for_window(a, ih, iw, oh, ow, eh, ew, stride, stride_w)
    check_window(ih, iw, oh, ow, eh, ew, stride, pads, stride_w)
    depthwise = group == ci and group != 1 and ci == co and w.shape[1] == 1
    if group != 1 and not depthwise:
        raise ValueError("Grouped Conv requires depth multiplier one")
    if group == 1 and w.shape[1] != ci:
        raise ValueError("Conv weight input channel mismatch")

    # Select fixed kernels whenever their geometry fits the line buffers.
    fixed = stride == stride_w and dy == dx == 1
    radius = kh // 2
    window = None
    if kh == kw == 1 and group == 1 and stride == stride_w and (stride == 1 or ctx.hybrid):
        if any(pads):
            raise ValueError("Pointwise Conv requires zero padding")
        if stride == 2:
            x = _subsample(ctx, x, ci, oh, ow)
            stride = 1
        code = FC if (oh, ow) == (1, 1) and co % 4 else PW
    elif (
        fixed
        and kh == kw
        and (kh == 3 or (depthwise and kh == 5))
        and _fixed_axis(ih, stride, radius, pads[:2])
        and _fixed_axis(iw, stride, radius, pads[2:])
    ):
        if depthwise:
            code = DW if kh == 3 else DW5
        else:
            code = CONV3 if ci == 3 else DENSE3
    else:
        if ctx.hybrid:
            raise ValueError("TNHY requires a fixed convolution window")
        code = DW if depthwise else DENSE3
        window = dict(kh=kh, kw=kw, sx=stride_w, dy=dy, dx=dx)
    bias = ctx.constant(node.input[2]) if len(node.input) > 2 and node.input[2] else np.zeros(co)
    if bias.shape != (co,):
        raise ValueError("Conv bias must be a vector with one value per output channel")
    # RTL OC4 inner order is [ky,kx,ic,lane]; DW uses [ky,kx,lane].
    weights = w.transpose(0, 2, 3, 1).reshape(co, -1)
    target, clip, flags = ctx.fused_activation(y, code)
    domain = ctx.calibration(target)
    sx, zx = ctx.domain(x)
    packed, params, weight_scales = quantize_weights(weights, bias, sx, domain[0], zx)
    ctx.emit(
        code,
        x,
        target,
        ctx.shape(target),
        domain=domain,
        stride=stride,
        pads=pads,
        weights=packed,
        qparams=params,
        clip=clip,
        flags=flags,
        weight_scales=weight_scales,
    )
    if window is not None:
        ctx.steps[-1].update(flags=flags | F_WINDOW, window=window)


def fc(ctx: LoweringContext, node, y):
    a = attrs(node)
    x = ctx.physical(node.input[0])
    ih, iw, ci = ctx.dims(x)
    oh, ow, co = logical_dims(ctx.shape(y))
    if (ih, iw, oh, ow) != (1, 1, 1, 1) or len(ctx.shape(node.input[0])) != 2 or len(ctx.shape(y)) != 2:
        raise ValueError("Gemm/MatMul requires NC inputs, use spatial GAP+Flatten before FC")
    matrix = ctx.constant(node.input[1])
    if node.op_type == "Gemm":
        if int(a.get("transA", 0)) not in (0,) or int(a.get("transB", 0)) not in (0, 1):
            raise ValueError("Unsupported Gemm transpose")
        weights = matrix if a.get("transB", 0) else matrix.T
        weights = np.asarray(weights, dtype=np.float64) * float(a.get("alpha", 1.0))
        bias = ctx.constant(node.input[2]) if len(node.input) > 2 and node.input[2] else np.zeros(co)
        if bias.shape not in ((), (1,), (co,), (1, 1), (1, co)):
            raise ValueError("Unsupported Gemm bias broadcast")
        bias = np.broadcast_to(bias, (1, co)).reshape(-1) * float(a.get("beta", 1.0))
    else:
        weights = matrix.T
        bias = np.zeros(co)
        # Typical bias-free MatMul followed by a constant bias Add.
        index = ctx.single_consumer.get(y)
        if index is not None:
            add = ctx.nodes[index]
            other = next((v for v in add.input if v != y), None)
            if (
                add.domain in ("", "ai.onnx")
                and add.op_type == "Add"
                and other in ctx.constants
                and len(add.output) == 1
                and ctx.shape(add.output[0]) == ctx.shape(y)
            ):
                c = ctx.constant(other)
                if c.shape in ((), (1,), (co,), (1, 1), (1, co)):
                    bias = np.broadcast_to(c, (1, co)).reshape(-1)
                    y = add.output[0]
                    ctx.skip.add(index)
    if weights.shape != (co, ci):
        raise ValueError(f"FC matrix {weights.shape} does not match expected {(co, ci)}")
    y, clip, flags = ctx.fused_activation(y, FC)
    domain = ctx.calibration(y)
    sx, zx = ctx.domain(x)
    packed, params, weight_scales = quantize_weights(weights, bias, sx, domain[0], zx)
    ctx.emit(
        FC,
        x,
        y,
        ctx.shape(y),
        domain=domain,
        weights=packed,
        qparams=params,
        weight_scales=weight_scales,
        clip=clip,
        flags=flags,
    )
