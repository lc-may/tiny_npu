"""Translate explicitly supported CPU fallback operators into TNHY stages."""

import math

import numpy as np

from .abi import (
    CPU_AVGPOOL,
    CPU_MAXPOOL,
    CPU_PAD,
    CPU_RESIZE_LINEAR,
    CPU_RESIZE_NEAREST,
    CPU_SUB,
    CPU_TRANSPOSE,
    I32_MAX,
)
from .geometry import attrs, check_window, logical_dims, pad_for_window
from .lowering_context import LoweringContext
from .quantization import fixed_ratio, quantize_activation


def _resize(ctx: LoweringContext, node, y, reason):
    x = node.input[0]
    source, target = ctx.shape(x), ctx.shape(y)
    ih, iw, ci = ctx.cpu_dims(x)
    oh, ow, co = logical_dims(target, cpu=True)
    if len(source) != 4 or len(target) != 4 or ci != co:
        raise ValueError("CPU Resize requires static NCHW and unchanged channels")
    if ctx.opset < 11:
        raise ValueError("CPU Resize requires ONNX opset 11 or newer")
    a = attrs(node)
    mode = a.get("mode", b"nearest")
    coordinate = a.get("coordinate_transformation_mode", b"half_pixel")
    coordinates = {b"half_pixel": 0, b"align_corners": 1, b"asymmetric": 2, b"pytorch_half_pixel": 3}
    nearest_modes = {b"floor": 0, b"ceil": 1, b"round_prefer_floor": 2, b"round_prefer_ceil": 3}
    if mode not in (b"linear", b"nearest") or coordinate not in coordinates:
        raise ValueError("CPU Resize supports only linear/nearest and registered coordinate transforms")
    if (
        a.get("antialias", 0)
        or a.get("exclude_outside", 0)
        or a.get("keep_aspect_ratio_policy", b"stretch") != b"stretch"
    ):
        raise ValueError("CPU Resize does not support antialias, exclude_outside or aspect-ratio policy")
    nearest = a.get("nearest_mode", b"round_prefer_floor")
    if mode == b"nearest" and nearest not in nearest_modes:
        raise ValueError("Unsupported CPU Resize nearest_mode")
    axes = list(a.get("axes", [0, 1, 2, 3]))
    if not axes or any(not -4 <= axis < 4 for axis in axes):
        raise ValueError("Invalid CPU Resize axes")
    axes = [axis % 4 for axis in axes]
    if len(set(axes)) != len(axes) or any(source[i] != target[i] for i in range(4) if i not in axes):
        raise ValueError("CPU Resize changes unlisted axes or repeats an axis")
    sizes = ctx.int_vector(node.input[3]) if len(node.input) > 3 and node.input[3] else []
    scales = ctx.constant(node.input[2]) if len(node.input) > 2 and node.input[2] else np.array([])
    if scales.ndim != 1 or scales.dtype.kind != "f":
        raise ValueError("CPU Resize scales must be a static float vector")
    if len(sizes) and not len(scales):
        if sizes != [target[axis] for axis in axes]:
            raise ValueError("CPU Resize size does not match inferred static output")
    elif len(scales) and not len(sizes):
        # TNHY stores dimensions, so even a rounded floating ratio may
        # change a nearest-neighbor boundary. Check the supplied scales
        # as exact binary rationals instead of rounding the inferred ratio.
        def exact_scale(value, axis):
            numerator, denominator = float(value).as_integer_ratio()
            return numerator * source[axis] == denominator * target[axis]

        if (
            len(scales) != len(axes)
            or not np.isfinite(scales).all()
            or not all(exact_scale(value, axis) for value, axis in zip(scales, axes))
        ):
            raise ValueError("CPU Resize requires scales equal to the exact output/input ratio")
    else:
        raise ValueError("CPU Resize requires exactly one static sizes/scales input")
    code = CPU_RESIZE_LINEAR if mode == b"linear" else CPU_RESIZE_NEAREST
    rounding = nearest_modes[nearest] if mode == b"nearest" else 0
    ctx.emit_cpu(code, node, x, y, reason, scales=(coordinates[coordinate], rounding, 0, 0))


def _pad(ctx: LoweringContext, node, y, reason):
    x = node.input[0]
    source, target = ctx.shape(x), ctx.shape(y)
    a = attrs(node)
    if len(source) != 4 or len(target) != 4 or a.get("mode", b"constant") != b"constant":
        raise ValueError("CPU Pad requires rank-4 NCHW and constant mode")
    pads = ctx.int_vector(node.input[1]) if len(node.input) > 1 and node.input[1] else a.get("pads")
    axes = ctx.int_vector(node.input[3]) if len(node.input) > 3 and node.input[3] else [0, 1, 2, 3]
    if pads is None or len(pads) != 2 * len(axes) or not axes or any(not -4 <= axis < 4 for axis in axes):
        raise ValueError("CPU Pad requires static pads and axes")
    axes = [axis % 4 for axis in axes]
    if len(set(axes)) != len(axes) or min(pads) < 0 or max(pads) > 255:
        raise ValueError("CPU Pad requires unique axes and nonnegative uint8 padding")
    before, after = [0] * 4, [0] * 4
    for axis, lo, hi in zip(axes, pads[: len(axes)], pads[len(axes) :]):
        before[axis], after[axis] = lo, hi
    if any(before[:2] + after[:2]) or tuple(n + b + e for n, b, e in zip(source, before, after)) != target:
        raise ValueError("CPU Pad supports spatial padding only")
    value = (
        float(ctx.constant(node.input[2]).item())
        if len(node.input) > 2 and node.input[2]
        else float(a.get("value", 0.0))
    )
    scale, zero = ctx.domain(x)
    low, high = (-128 - zero) * scale, (127 - zero) * scale
    tolerance = np.finfo(np.float32).eps * max(abs(low), abs(high))
    if not math.isfinite(value) or value < low - tolerance or value > high + tolerance:
        raise ValueError("CPU Pad constant is outside the source INT8 quantization domain")
    quantized = int(quantize_activation(value, scale, zero))
    ctx.emit_cpu(
        CPU_PAD, node, x, y, reason, pads=(before[2], after[2], before[3], after[3]), clip=(quantized, 127)
    )


def _sub(ctx: LoweringContext, node, y, reason):
    left, right = node.input
    if ctx.shape(left) != ctx.shape(y) or ctx.shape(right) != ctx.shape(y):
        raise ValueError("CPU Sub requires two equal-shaped activation inputs")
    sx, zx = ctx.domain(left)
    sr, zr = ctx.domain(right)
    sy, zy = ctx.calibration(y)
    bx, br = max(abs(-128 - zx), abs(127 - zx)), max(abs(-128 - zr), abs(127 - zr))
    lm, ls = fixed_ratio(sx / sy, bx)
    rm, rs = fixed_ratio(sr / sy, br)
    if math.ceil(bx * lm / (1 << ls)) + math.ceil(br * rm / (1 << rs)) > I32_MAX - 128:
        raise ValueError("CPU Sub requantization may overflow signed INT32")
    ctx.emit_cpu(CPU_SUB, node, left, y, reason, rhs=right, domain=(sy, zy), scales=(lm, ls, rm, rs))


def _transpose(ctx: LoweringContext, node, y, reason):
    x = node.input[0]
    source, target = ctx.shape(x), ctx.shape(y)
    perm = list(attrs(node).get("perm", range(len(source) - 1, -1, -1)))
    if (
        len(source) != 4
        or len(target) != 4
        or len(perm) != 4
        or sorted(perm) != list(range(4))
        or perm[0] != 0
        or tuple(source[i] for i in perm) != target
    ):
        raise ValueError("CPU Transpose requires rank-4, a complete permutation and unchanged batch axis")
    packed = sum(axis << (8 * i) for i, axis in enumerate(perm))
    ctx.emit_cpu(CPU_TRANSPOSE, node, x, y, reason, scales=(packed, 0, 0, 0))


def _pool(ctx: LoweringContext, node, y, reason):
    a = attrs(node)
    x = node.input[0]
    ih, iw, ci = ctx.cpu_dims(x)
    oh, ow, co = logical_dims(ctx.shape(y), cpu=True)
    if len(ctx.shape(x)) != 4 or len(ctx.shape(y)) != 4 or ci != co:
        raise ValueError("CPU Pool requires rank-4 NCHW and unchanged channels")
    kernel = list(a.get("kernel_shape", []))
    strides = list(a.get("strides", [1, 1]))
    if len(kernel) != 2 or len(strides) != 2 or not all(1 <= value <= 255 for value in kernel + strides):
        raise ValueError("CPU Pool requires static uint8 kernel and stride on both axes")
    if a.get("ceil_mode", 0) or list(a.get("dilations", [1, 1])) != [1, 1] or a.get("storage_order", 0):
        raise ValueError("CPU Pool supports floor geometry, unit dilation and default storage_order")
    kh, kw = kernel
    sh, sw = strides
    if a.get("auto_pad") in (b"SAME_UPPER", b"SAME_LOWER") and (oh, ow) != (
        (ih + sh - 1) // sh,
        (iw + sw - 1) // sw,
    ):
        raise ValueError("CPU Pool SAME padding output must be the ceil of input/stride")
    pads = pad_for_window(a, ih, iw, oh, ow, kh, kw, sh, stride_w=sw)
    check_window(ih, iw, oh, ow, kh, kw, sh, pads, stride_w=sw)
    if max(pads) > 255 or max(pads[:2]) >= kh or max(pads[2:]) >= kw:
        raise ValueError("CPU Pool pads must be uint8 and smaller than the kernel")
    include = int(a.get("count_include_pad", 0))
    average = node.op_type == "AveragePool"
    if include not in (0, 1) or (not average and include):
        raise ValueError("Invalid count_include_pad")
    code = CPU_AVGPOOL if average else CPU_MAXPOOL
    ctx.emit_cpu(code, node, x, y, reason, pads=pads, scales=(kw | (kh << 8), sw | (sh << 8), 0, include))


CPU_FALLBACKS = {
    "Resize": _resize,
    "Pad": _pad,
    "Sub": _sub,
    "Transpose": _transpose,
    "MaxPool": _pool,
    "AveragePool": _pool,
}
