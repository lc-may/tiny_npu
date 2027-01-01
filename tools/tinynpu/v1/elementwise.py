"""Lower activation functions, binary arithmetic, broadcasts and Softmax."""

import numpy as np

from .abi import ADD, CLIP, EW, EW_MODES, LUT, MUL, SOFTMAX
from .geometry import attrs, logical_dims
from .lowering_context import LoweringContext
from .quantization import clip_codes, fixed_ratio, round_away


def _elementwise(ctx: LoweringContext, node, y):
    """Use a full-size X and independently broadcast the H/W/C axes of RHS."""
    left, right = node.input
    kind = node.op_type
    shape = ctx.shape(y)
    swapped = ctx.shape(left) != shape
    if swapped:
        left, right = right, left
    rhs_shape = ctx.shape(right)
    if ctx.shape(left) != shape or len(rhs_shape) != len(shape):
        raise ValueError(f"{kind} needs one full-sized operand and equal ranks")
    xdims = logical_dims(shape)
    rdims = logical_dims(rhs_shape)
    if any(r not in (1, x) for x, r in zip(xdims, rdims)):
        raise ValueError(f"Invalid {kind} broadcast {shape} with {rhs_shape}")
    mask = sum(1 << i for i, (x, r) in enumerate(zip(xdims, rdims)) if x != r)
    target, clip, flags = ctx.fused_activation(y, EW)
    domain = ctx.calibration(target)
    sy, _ = domain
    if kind == "Sub" and swapped:
        # r - x = (-x) + r. Bitwise reflection is exact even for -128,
        # with no saturation or change of the two rounding points.
        sx, zx = ctx.domain(left)
        reflected = ctx.name("reflect")
        table = np.arange(256, dtype=np.uint8) ^ 255
        ctx.emit(LUT, left, reflected, shape, domain=(sx, -1 - zx), table=table.tobytes())
        left, kind = reflected, "Add"
    sx, zx = ctx.domain(left)
    sr, zr = ctx.domain(right)
    bx = max(abs(-128 - zx), abs(127 - zx))
    br = max(abs(-128 - zr), abs(127 - zr))
    if kind in ("Add", "Sub"):
        scales = (*fixed_ratio(sx / sy, bx), *fixed_ratio(sr / sy, br))
    elif kind == "Mul":
        scales = (*fixed_ratio(sx * sr / sy, bx * br), 0, 0)
    else:
        # MIN/MAX compare signed bytes, so both operands must already
        # use the output domain. Requantization is monotone, even at the
        # saturation limits, and therefore commutes with MIN and MAX.
        left = ctx.requant(left, domain)
        right = ctx.requant(right, domain)
        scales = (1, 0, 0, 0)
    ctx.emit(
        EW,
        left,
        target,
        shape,
        domain=domain,
        rhs=right,
        pads=(EW_MODES[kind] | mask << 3, 0, 0, 0),
        mid_zero=ctx.domain(left)[1],
        scales=scales,
        clip=clip,
        flags=flags,
    )


def _scalar(ctx: LoweringContext, node, y):
    left, right = node.input
    # Scalar arithmetic can be represented as a calibrated shared LUT.
    if left in ctx.constants and right in ctx.constants:
        raise ValueError("Constant-only arithmetic must be folded by the frontend")
    name = right if left in ctx.constants else left
    c = ctx.constant(left if left in ctx.constants else right)
    if c.size != 1 or ctx.shape(name) != ctx.shape(y):
        raise ValueError("Only scalar constant arithmetic is supported")
    scalar = float(c.item())
    operations = {
        "Add": lambda v: v + scalar,
        "Mul": lambda v: v * scalar,
        "Sub": lambda v: scalar - v if left in ctx.constants else v - scalar,
        "Min": lambda v: np.minimum(v, scalar),
        "Max": lambda v: np.maximum(v, scalar),
        "Div": lambda v: scalar / v if left in ctx.constants else v / scalar,
    }
    if node.op_type not in operations:
        raise ValueError("Unsupported scalar constant arithmetic")
    ctx.lookup(name, y, ctx.shape(y), operations[node.op_type])


def _add(ctx: LoweringContext, node, y):
    left, right = node.input
    shape = ctx.shape(y)
    if ctx.shape(left) != shape or ctx.shape(right) != shape:
        raise ValueError("ADD requires two equal logical shapes")
    y, clip, flags = ctx.fused_activation(y, ADD)
    sx, zx = ctx.domain(left)
    sr, zr = ctx.domain(right)
    sy, zy = ctx.calibration(y)
    bx, br = max(abs(-128 - zx), abs(127 - zx)), max(abs(-128 - zr), abs(127 - zr))
    lm, ls = fixed_ratio(sx / sy, bx)
    rm, rs = fixed_ratio(sr / sy, br)
    ctx.emit(ADD, left, y, shape, domain=(sy, zy), rhs=right, scales=(lm, ls, rm, rs), clip=clip, flags=flags)


def _mul(ctx: LoweringContext, node, y):
    left, right = node.input
    shape = ctx.shape(y)
    # Commute to make the full tensor the left operand.
    if ctx.shape(left) != shape and ctx.shape(right) == shape:
        left, right = right, left
    if ctx.shape(left) != shape:
        raise ValueError("MUL needs a full-sized left operand")
    rhs_shape = ctx.shape(right)
    _, _, ci = logical_dims(shape)
    if rhs_shape == shape:
        mode = 0
    elif len(rhs_shape) == len(shape) == 4 and rhs_shape == (1, ci, 1, 1):
        mode = 1
    elif len(rhs_shape) == len(shape) and all(v == 1 for v in rhs_shape):
        mode = 2
    else:
        raise ValueError(f"MUL broadcast {shape} * {rhs_shape} is unsupported")
    y, clip, flags = ctx.fused_activation(y, MUL)
    sx, zx = ctx.domain(left)
    sr, zr = ctx.domain(right)
    sy, zy = ctx.calibration(y)
    bound = max(abs(-128 - zx), abs(127 - zx)) * max(abs(-128 - zr), abs(127 - zr))
    m, s = fixed_ratio(sx * sr / sy, bound)
    ctx.emit(MUL, left, y, shape, domain=(sy, zy), rhs=right, scales=(m, s, mode, 0), clip=clip, flags=flags)


def binary(ctx: LoweringContext, node, y):
    """Keep ADD eligible for residual fusion. Use EW when independent axes broadcast."""
    if len(node.input) != 2:
        raise ValueError(f"{node.op_type} requires exactly two inputs")
    if any(name in ctx.constants for name in node.input):
        _scalar(ctx, node, y)
        return
    kind = node.op_type
    full = all(ctx.shape(name) == ctx.shape(y) for name in node.input)
    if not ctx.hybrid and kind in EW_MODES and (not full or kind not in ("Add", "Mul")):
        _elementwise(ctx, node, y)
    elif kind == "Add":
        _add(ctx, node, y)
    elif kind == "Mul":
        _mul(ctx, node, y)
    elif ctx.hybrid:
        raise ValueError(f"TNHY has no dynamic {kind} instruction")
    else:
        raise ValueError(f"Unsupported dynamic {kind} operation")


def unary(ctx: LoweringContext, node, y):
    x = node.input[0]
    shape = ctx.shape(y)
    if ctx.shape(x) != shape:
        raise ValueError("Unary operator changes tensor shape")
    a = attrs(node)
    kind = node.op_type
    index = ctx.single_consumer.get(y)
    if kind == "Sigmoid" and index is not None:
        consumer = ctx.nodes[index]
        if (
            consumer.domain in ("", "ai.onnx")
            and consumer.op_type == "Mul"
            and len(consumer.input) == 2
            and len(consumer.output) == 1
            and set(consumer.input) == {x, y}
            and ctx.shape(consumer.output[0]) == shape
        ):
            # x * sigmoid(x) is a single pointwise function. Quantize it
            # directly from x to the calibrated output using one LUT.
            ctx.lookup(x, consumer.output[0], shape, lambda v: v / (1 + np.exp(-np.clip(v, -80, 80))))
            ctx.skip.add(index)
            return
    if kind in ("Relu", "Clip"):
        limits = ctx.clip_limits(node)
        domain = ctx.calibration(y)
        if domain == ctx.domain(x):
            ctx.emit(CLIP, x, y, shape, domain=domain, clip=clip_codes(limits, domain))
        else:
            ctx.lookup(x, y, shape, lambda v: np.clip(v, *limits), domain)
        return
    operations = {
        "Sigmoid": lambda v: 1 / (1 + np.exp(-np.clip(v, -80, 80))),
        "Tanh": np.tanh,
        "HardSigmoid": lambda v: np.clip(float(a.get("alpha", 0.2)) * v + float(a.get("beta", 0.5)), 0, 1),
        "HardSwish": lambda v: v * np.clip(v / 6 + 0.5, 0, 1),
        "LeakyRelu": lambda v: np.where(v >= 0, v, v * float(a.get("alpha", 0.01))),
        "Abs": np.abs,
        "Neg": np.negative,
    }
    ctx.lookup(x, y, shape, operations[kind])


def softmax(ctx: LoweringContext, node, y):
    x = node.input[0]
    h, w, c = ctx.dims(x)
    shape = ctx.shape(x)
    # Opset 13+ defaults to last axis; earlier versions default to 1.
    axis = int(attrs(node).get("axis", -1 if ctx.opset >= 13 else 1))
    if (
        (h, w) != (1, 1)
        or shape != ctx.shape(y)
        or not -len(shape) <= axis < len(shape)
        or axis % len(shape) != 1
    ):
        raise ValueError("Softmax supports only class/channel axis of a 1x1 or NC vector")
    sx, _ = ctx.domain(x)
    table = round_away((1 << 20) * np.exp(-np.arange(256, dtype=np.float64) * sx)).astype("<u4")
    ctx.emit(SOFTMAX, x, y, ctx.shape(y), domain=(1 / 256, -128), table=table.tobytes())
