"""Lower reductions, pooling, spatial resize and tensor-layout operators."""

import math

from .abi import AVGPOOL, BILINEAR2, CONCAT, GAP, MAX5, MAXPOOL, SLICE, UP2, align4
from .geometry import attrs, check_window, logical_dims, pad_for_window
from .lowering_context import LoweringContext


def pool(ctx: LoweringContext, node, y):
    a = attrs(node)
    x = node.input[0]
    ih, iw, ci = ctx.dims(x)
    oh, ow, co = logical_dims(ctx.shape(y))
    if ci != co or len(ctx.shape(x)) != 4:
        raise ValueError("Pooling requires NCHW with unchanged channels")
    if node.op_type in ("GlobalAveragePool", "ReduceMean"):
        if node.op_type == "ReduceMean":
            axes = a.get("axes", None)
            if len(node.input) > 1 and node.input[1]:
                axes = ctx.constant(node.input[1]).reshape(-1)
            if (
                axes is None
                or len(axes) != 2
                or any(not -4 <= i < 4 for i in axes)
                or {int(i) % 4 for i in axes} != {2, 3}
            ):
                raise ValueError("ReduceMean supports only axes H,W")
        if (oh, ow) != (1, 1):
            raise ValueError("GAP must produce 1x1")
        ctx.emit(GAP, x, y, ctx.shape(y), domain=ctx.domain(x))
        return
    kernel = list(a.get("kernel_shape", []))
    strides = list(a.get("strides", [1, 1]))
    if (
        len(kernel) != 2
        or min(kernel) < 1
        or len(strides) != 2
        or strides[0] != strides[1]
        or strides[0] not in (1, 2)
    ):
        raise ValueError("Pooling requires static 2D kernel with equal strides 1 or 2")
    if (
        int(a.get("ceil_mode", 0))
        or list(a.get("dilations", [1, 1])) != [1, 1]
        or int(a.get("storage_order", 0))
    ):
        raise ValueError("Pooling ceil_mode, dilation or storage_order unsupported")
    stride = strides[0]
    kh, kw = kernel
    pads = pad_for_window(a, ih, iw, oh, ow, kh, kw, stride)
    check_window(ih, iw, oh, ow, kh, kw, stride, pads)
    if node.op_type == "AveragePool" and int(a.get("count_include_pad", 0)) and any(pads):
        raise ValueError("AVGPOOL excludes padded samples; count_include_pad unsupported with padding")
    if node.op_type == "AveragePool" and (kh, kw) == (ih, iw) and (oh, ow) == (1, 1) and not any(pads):
        ctx.emit(GAP, x, y, ctx.shape(y), domain=ctx.domain(x))
        return
    if kh > 5 or kw > 5 or max(pads) > 2 or max(pads[:2]) >= kh or max(pads[2:]) >= kw or max(oh, ow) > 224:
        raise ValueError("Pool kernel/pads/output exceed local pooling constraints")
    if node.op_type == "MaxPool" and kh == kw == 5 and stride == 1 and pads == (2, 2, 2, 2):
        ctx.emit(MAX5, x, y, ctx.shape(y), domain=ctx.domain(x), pads=pads)
        return
    code = MAXPOOL if node.op_type == "MaxPool" else AVGPOOL
    ctx.emit(
        code,
        x,
        y,
        ctx.shape(y),
        domain=ctx.domain(x),
        stride=stride,
        pads=pads,
        scales=(kw | (kh << 8), 0, 0, 0),
    )


def concat(ctx: LoweringContext, node, y):
    shape = ctx.shape(y)
    axis = int(attrs(node).get("axis", 1))
    if not -len(shape) <= axis < len(shape) or axis % len(shape) != 1 or len(node.input) < 2:
        raise ValueError("Concat supports channel axis only")
    oh, ow, co = logical_dims(shape)
    domain = ctx.calibration(y)
    x = ctx.requant(node.input[0], domain)
    h, w, c = ctx.dims(x)
    if (h, w) != (oh, ow):
        raise ValueError("Concat spatial dimensions differ")
    for i, r in enumerate(node.input[1:], start=1):
        rhs = ctx.requant(r, domain)
        rh, rw, rc = ctx.dims(rhs)
        if (rh, rw) != (h, w) or rc % 4:
            raise ValueError("Concat requires matching spatial dimensions and aligned input channels")
        c += rc
        last = i == len(node.input) - 1
        target = y if last else ctx.name("concat")
        merged_shape = shape if last else ((1, c, h, w) if len(shape) == 4 else (1, c))
        if last and c != co:
            raise ValueError("Concat output channels do not match input sum")
        ctx.emit(CONCAT, x, target, merged_shape, domain=domain, rhs=rhs)
        x = target


def channel_slice(ctx: LoweringContext, node, y):
    x = node.input[0]
    shape = ctx.shape(x)
    a = attrs(node)

    def field(index, key, default=None):
        if len(node.input) > index and node.input[index]:
            return ctx.constant(node.input[index]).reshape(-1).tolist()
        return a.get(key, default)

    starts = field(1, "starts")
    ends = field(2, "ends")
    axes = field(3, "axes", list(range(len(starts))) if starts is not None else [])
    steps = field(4, "steps", [1])
    if (
        starts is None
        or ends is None
        or len(starts) != 1
        or len(ends) != 1
        or len(axes) != 1
        or not -len(shape) <= axes[0] < len(shape)
        or axes[0] % len(shape) != 1
        or list(steps) != [1]
    ):
        raise ValueError("Slice supports a single static channel axis with step 1")
    h, w, ci = ctx.dims(x)
    start, end, _ = slice(int(starts[0]), int(ends[0]), 1).indices(ci)
    oh, ow, co = logical_dims(ctx.shape(y))
    if (h, w) != (oh, ow) or co != end - start or start % 4 or co % 4:
        raise ValueError("Slice requires aligned contiguous channels and unchanged spatial dimensions")
    ctx.emit(SLICE, x, y, ctx.shape(y), domain=ctx.domain(x), scales=(start, 0, 0, 0))


def channel_split(ctx: LoweringContext, node):
    x = node.input[0]
    shape = ctx.shape(x)
    axis = int(attrs(node).get("axis", 0))
    if not -len(shape) <= axis < len(shape) or axis % len(shape) != 1:
        raise ValueError("Split supports a static channel axis only")
    h, w, ci = ctx.dims(x)
    sizes = []
    for target in node.output:
        oh, ow, co = logical_dims(ctx.shape(target))
        if (oh, ow) != (h, w) or co % 4:
            raise ValueError("Split outputs require aligned channels and matching spatial dimensions")
        sizes.append(co)
    declared = attrs(node).get("split", None)
    if len(node.input) > 1 and node.input[1]:
        declared = ctx.constant(node.input[1]).reshape(-1).tolist()
    if declared is None:
        outputs = len(sizes)
        if attrs(node).get("num_outputs") is not None:
            if int(attrs(node)["num_outputs"]) != outputs:
                raise ValueError("Split num_outputs does not match graph outputs")
            chunk = (ci + outputs - 1) // outputs
            declared = [chunk] * (outputs - 1) + [ci - chunk * (outputs - 1)]
        else:
            if ci % outputs:
                raise ValueError("Implicit equal Split requires divisible channels")
            declared = [ci // outputs] * outputs
    if sum(sizes) != ci or list(declared) != sizes:
        raise ValueError("Split sizes do not match the static shapes")
    offset = 0
    for target, size in zip(node.output, sizes):
        ctx.emit(SLICE, x, target, ctx.shape(target), domain=ctx.domain(x), scales=(offset, 0, 0, 0))
        offset += size


def resize(ctx: LoweringContext, node, y):
    x = node.input[0]
    ih, iw, ci = ctx.dims(x)
    oh, ow, co = logical_dims(ctx.shape(y))
    a = attrs(node)
    method = a.get("mode", b"nearest")
    linear = method == b"linear"
    if (
        node.op_type != "Resize"
        or (method != b"nearest" and not linear)
        or (oh, ow, co) != (2 * ih, 2 * iw, ci)
    ):
        raise ValueError("Resize requires exact 2x spatial NCHW in nearest or linear mode")
    if linear and iw * (align4(ci) // 4) > 2047:
        raise ValueError("BILINEAR2 row exceeds 2047 words")
    mode = a.get("coordinate_transformation_mode", b"half_pixel")
    nearest = a.get("nearest_mode", b"round_prefer_floor")
    if linear:
        if mode != b"asymmetric" or a.get("keep_aspect_ratio_policy", b"stretch") != b"stretch":
            raise ValueError("BILINEAR2 requires asymmetric coordinates and stretch")
    elif not (
        (mode == b"asymmetric" and nearest == b"floor")
        or (
            mode in (b"half_pixel", b"pytorch_half_pixel")
            and nearest in (b"round_prefer_floor", b"round_prefer_ceil")
        )
    ):
        raise ValueError("Resize coordinate/rounding mode does not equal RTL replication")
    if len(ctx.shape(x)) != 4 or int(a.get("antialias", 0)) or a.get("exclude_outside", 0):
        raise ValueError("Unsupported Resize attributes")
    # Explicitly verify static scales or sizes, including the N/C axes.
    # A shape annotation alone is not proof of a constant resize.
    axes = list(a.get("axes", [0, 1, 2, 3]))
    if len(set(axes)) != len(axes) or any(not -4 <= axis < 4 for axis in axes):
        raise ValueError("Invalid Resize axes")
    axes = [axis % 4 for axis in axes]
    if len(set(axes)) != len(axes):
        raise ValueError("Repeated Resize axes")
    source_shape = ctx.shape(x)
    target_shape = ctx.shape(y)
    if any(source_shape[i] != target_shape[i] for i in range(4) if i not in axes):
        raise ValueError("Resize changes an unlisted axis")
    sizes = ctx.constant(node.input[3]).reshape(-1) if len(node.input) > 3 and node.input[3] else []
    scales = ctx.constant(node.input[2]).reshape(-1) if len(node.input) > 2 and node.input[2] else []
    if len(sizes) and not len(scales):
        if list(sizes) != [target_shape[axis] for axis in axes]:
            raise ValueError("Resize size does not match static output")
    elif len(scales) and not len(sizes):
        if list(scales) != [target_shape[axis] / source_shape[axis] for axis in axes]:
            raise ValueError("Resize scales must be exact 2x spatial, 1x elsewhere")
    else:
        raise ValueError("Resize requires a constant sizes or scales input")
    ctx.emit(BILINEAR2 if linear else UP2, x, y, ctx.shape(y), domain=ctx.domain(x))


def _check_reshape(ctx: LoweringContext, node, source_shape, target_shape):
    """Resolve ONNX 0-copy and -1-inference rules against the declared output."""
    if len(node.input) < 2 or not node.input[1]:
        raise ValueError("Reshape requires a constant shape input")
    specification = ctx.constant(node.input[1])
    if specification.ndim != 1 or specification.dtype.kind not in "iu":
        raise ValueError("Reshape shape must be a static integer vector")
    desired = list(map(int, specification))
    for j, v in enumerate(desired):
        if v == 0 and not attrs(node).get("allowzero", 0):
            if j >= len(source_shape):
                raise ValueError("Reshape zero index exceeds source rank")
            desired[j] = source_shape[j]
    if desired.count(-1) > 1 or any(v < -1 or v == 0 for v in desired):
        raise ValueError("Invalid Reshape dimensions")
    if -1 in desired:
        known = math.prod(v for v in desired if v != -1)
        total = math.prod(source_shape)
        if total % known:
            raise ValueError("Reshape inferred dimension is not integral")
        desired[desired.index(-1)] = total // known
    if tuple(desired) != target_shape or math.prod(desired) != math.prod(source_shape):
        raise ValueError("Reshape shape input disagrees with inferred static shape")


def alias(ctx: LoweringContext, node, y):
    """Eliminate shape-only nodes if the physical NHWC4 indexing is unchanged."""
    source = ctx.physical(node.input[0])
    source_shape = ctx.shape(node.input[0])
    target_shape = ctx.shape(y)
    if node.op_type == "Reshape":
        _check_reshape(ctx, node, source_shape, target_shape)
    if source_shape != target_shape:
        if node.op_type == "Identity":
            raise ValueError("Identity changes shape")
        dims = logical_dims(source_shape, cpu=ctx.hybrid)
        if dims != logical_dims(target_shape, cpu=ctx.hybrid) or dims[:2] != (1, 1):
            raise ValueError("Flatten/Reshape requires layout-preserving 1x1 NCHW and NC")
    ctx.alias[y] = source
