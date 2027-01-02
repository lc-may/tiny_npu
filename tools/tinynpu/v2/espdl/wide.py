"""NumPy host operations for wider ESP-DL graphs.

Values have the declared graph dtype and shape. Integer MACs accumulate in
wide precision before bias, a single rounding and saturation. The routines
implement TinyNPU's quantization policy, not a cycle or chip-accuracy model.
"""

from math import prod

import numpy as np

from . import weights
from .reference import _divide, _packed_attention, _windows


def exponent(g, name):
    (e,) = g.exponents[name]
    return int(e)


def rounding(op, target):
    if target not in ("s3", "p4", "s31"):
        raise ValueError(f"Unknown target {target}")
    if op in ("QuantizeLinear", "RequantizeLinear", "LUT"):
        return "s3" if target == "s3" else "p4"
    if target == "s3" and op in (
        "Conv",
        "Gemm",
        "MatMul",
        "PRelu",
        "GlobalAveragePool",
        "ReduceMean",
        "ReduceSum",
    ):
        return "s3"
    return "tiny"


def _saturate(value, dtype):
    limits = np.iinfo(dtype)
    return value.clip(limits.min, limits.max).astype(dtype)


def requantize(x, exp_delta, dtype, rounding="tiny", divisor=1):
    """Round x * 2**exp_delta / divisor once, retaining signed accumulators."""
    if rounding not in ("tiny", "p4", "s3") or np.dtype(dtype) not in (np.int8, np.int16):
        raise ValueError("Unknown integer quantization mode")
    value = np.asarray(x, dtype=np.int64)
    delta = np.asarray(exp_delta, dtype=np.int64)
    divisor = np.asarray(divisor, dtype=np.int64)
    right = int(max(0, -delta.min()))
    left = int(max(0, delta.max()))
    if right > 60 or divisor.min() <= 0 or divisor.max() > (1 << (61 - right)):
        raise ValueError("Invalid divisor or right shift")
    if left:
        if left > 62 or value.min() < -(1 << (63 - left)) or value.max() >= (1 << (63 - left)):
            raise ValueError("Left shift would overflow INT64")
        value = value << np.maximum(delta, 0)
    if right or np.any(divisor != 1):
        value = _divide(value, divisor << np.maximum(-delta, 0), rounding)
    return _saturate(value, dtype)


def _float_to_codes(values, dtype, mode):
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite quantization input")
    if mode == "p4":
        rounded = np.rint(values)
    elif mode == "s3":
        rounded = np.floor(values + 0.5)
    else:
        rounded = np.copysign(np.floor(np.abs(values) + 0.5), values)
    return _saturate(rounded, dtype)


def matmul_weights(g, node, args):
    """Unpack ESP-PPQ [...,K,N] to the logical [...,N,K] matrix."""
    x, rhs = args
    k, n = rhs.shape[-2:]
    if node.op != "MatMul" or x.shape[-1] != k or rhs.dtype not in (np.int8, np.int16):
        raise ValueError("Invalid MatMul input")
    layout = node.attrs.get("input1_layout", "packed")
    if layout == "native_kn":
        return rhs.swapaxes(-1, -2)
    if layout != "packed":
        raise ValueError(f"Unexpected MatMul layout {layout}")
    # Grouped OC16 (or OC8 for INT16), with a contiguous K vector for
    # each tail output. Apply to batches independently, including dynamic RHS.
    width = 16 // rhs.itemsize
    full = n // width * width
    batch = rhs.shape[:-2]
    blocks = rhs.reshape(*batch, n, k)
    front = blocks[..., :full, :].reshape(*batch, full // width, k, width)
    front = front.swapaxes(-1, -2).reshape(*batch, full, k)
    return np.concatenate((front, blocks[..., full:, :]), axis=-2) if n != full else front


def _dot(x, w):
    # For K<=2^20, even the absolute sum of signed INT16 products stays
    # below 2^51, within binary64's exact integer range.
    if x.shape[-1] > (1 << 20) or any(a.dtype not in (np.int8, np.int16) for a in (x, w)):
        raise ValueError("Expected bounded INT8 / INT16 dot products")
    return (x.astype(np.float64) @ w.astype(np.float64).swapaxes(-1, -2)).astype(np.int64)


def _conv(x, attrs, w, group):
    one_dimensional = x.ndim == 3
    if one_dimensional:
        left, right = attrs.get("pads", (0, 0))
        x = x[:, None, :, :]
        attrs = dict(
            attrs,
            strides=(1, *attrs.get("strides", (1,))),
            dilations=(1, *attrs.get("dilations", (1,))),
            pads=(0, left, 0, right),
        )
    co, kh, kw, depth = w.shape
    patches = _windows(x, attrs, (kh, kw))
    if group == 1:
        # Flatten only a strip at a time. A full 736x736 im2col matrix
        # would require several hundred MB when converted to binary64.
        n, h, width = patches.shape[:3]
        result = np.empty((n, h, width, co), dtype=np.int64)
        k = kh * kw * depth
        strip = max(1, (1 << 20) // (width * max(k, co)))
        for begin in range(0, h, strip):
            rows = patches[:, begin : begin + strip].transpose(0, 1, 2, 4, 5, 3)
            result[:, begin : begin + strip] = _dot(rows.reshape(n, -1, width, k), w.reshape(co, k))
    elif group == co == x.shape[-1] and depth == 1:
        result = np.einsum("nhwcij,cij->nhwc", patches, w[:, :, :, 0], dtype=np.int64)
    else:
        raise ValueError("Only multiplier-one depthwise convolution is supported for groups > 1")
    return result.squeeze(axis=1) if one_dimensional else result


def _mac(g, node, args, mode):
    src, weight = node.inputs[:2]
    dst = node.outputs[0]
    if node.op == "Conv":
        w, bias, group = weights.conv(g, node)
        value = _conv(args[0], node.attrs, w, group)
    else:
        if node.op == "Gemm":
            w, bias = weights.gemm(g, node)
        else:
            w, bias = matmul_weights(g, node, args), 0
        value = _dot(args[0], w)
    ew = np.asarray(g.exponents[weight], np.int64)
    if ew.size not in (1, value.shape[-1]):
        raise ValueError("Inconsistent output channel exponents")
    scale = exponent(g, src) + ew - exponent(g, dst)
    y = requantize(value + bias, scale, g.dtypes[dst], mode)
    act = node.attrs.get("activation", "Linear")
    if act == "Relu":
        return np.maximum(y, 0)
    if act != "Linear":
        raise ValueError(f"Unsupported activation {act}")
    return y


def _binary(g, node, args, mode):
    x, y = args
    op = node.op
    dst = node.outputs[0]
    if x.dtype == np.float32:
        with np.errstate(divide="raise", invalid="raise"):
            return {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.divide}[op](x, y)
    # PPQ advertises NHWC-derived dimensions on a physical NCHW transpose
    # in YOLO attention. The residual Add consumes the contiguous NCHW view.
    if (
        op == "Add"
        and x.ndim == 4
        and x.shape == g.shapes[dst]
        and y.shape == (x.shape[0], x.shape[2], x.shape[1], x.shape[3])
        and y.shape != x.shape
    ):
        y = y.reshape(x.shape)
    a, b = (exponent(g, name) for name in node.inputs)
    e = exponent(g, dst)
    dtype = g.dtypes[dst]
    x, y = x.astype(np.int64), y.astype(np.int64)
    if op == "Mul":
        return requantize(x * y, a + b - e, dtype, mode)
    if op == "Div":
        return requantize(x * np.sign(y), a - b - e, dtype, mode, np.abs(y))
    lo = min(a, b)
    if abs(a - b) > 45:
        raise ValueError("Invalid exponent span for ADD/SUB")
    left, right = x << (a - lo), y << (b - lo)
    return requantize(left + right if op == "Add" else left - right, lo - e, dtype, mode)


def _lut(g, node, x, target):
    table = g.constants[node.attrs["lut"]].ravel()
    if x.dtype == np.int8 and table.size == 256:
        return table[x.astype(np.int16) + 128]
    if x.dtype != np.int16 or table.size < 2:
        raise ValueError("Unknown activation table format")
    step = 65536 // (table.size - 1)
    if (
        not step
        or step & (step - 1)
        or (table.size - 1) * step != 65536
        or node.attrs.get("int16_lut_step", step) != step
    ):
        raise ValueError("Invalid reduced S16 LUT")
    index = _divide(x.astype(np.int32) + 32768, step, rounding("LUT", target))
    return table[index]


def _resize(x, attrs, shape):
    _, h, w, _c = x.shape
    _, oh, ow, _ = shape
    coord = attrs.get("coordinate_transformation_mode")
    if attrs.get("mode") == "nearest" and coord == "asymmetric" and attrs.get("nearest_mode") == "floor":
        return x[:, (np.arange(oh) * h // oh)[:, None], np.arange(ow) * w // ow, :]
    if attrs.get("mode") != "linear" or coord != "half_pixel":
        raise ValueError("Expected asymmetric nearest or half-pixel linear Resize")
    y = x.astype(np.float32)
    for axis, dim, out in ((1, h, oh), (2, w, ow)):
        pos = np.clip((np.arange(out, dtype=np.float32) + 0.5) * (dim / out) - 0.5, 0, dim - 1)
        lo = pos.astype(np.int32)
        fraction = (pos - lo).astype(np.float32).reshape((1,) * axis + (out,) + (1,) * (3 - axis))
        a = y.take(lo, axis=axis)
        b = y.take(np.minimum(lo + 1, dim - 1), axis=axis)
        y = a + (b - a) * fraction
    return y


def _one(g, node, args, target):
    op = node.op
    a = node.attrs
    src = node.inputs[0]
    dst = node.outputs[0]
    shape = g.shapes[dst]
    dtype = g.dtypes[dst]
    mode = rounding(op, target)
    x = args[0]
    if op in ("Conv", "Gemm", "MatMul"):
        return _mac(g, node, args, mode)
    if op == "PRelu":
        alpha = weights.prelu(g, node)
        delta = exponent(g, src) - exponent(g, dst)
        neg = requantize(x.astype(np.int64) * alpha, delta + exponent(g, node.inputs[1]), dtype, mode)
        return np.where(x < 0, neg, requantize(x, delta, dtype, mode))
    if op in ("Add", "Sub", "Mul", "Div"):
        if op == "Mul" and x.dtype == np.int8 and node.inputs[1] in g.constants and args[1].size == 1:
            # Scalar attention multipliers compile to a target-rounded lookup table.
            mode = rounding("LUT", target)
        return _binary(g, node, args, mode)
    if op in ("LUT", "Gelu", "Sigmoid", "HardSigmoid", "Swish", "HardSwish", "Sqrt") and "lut" in a:
        return _lut(g, node, x, target)
    if op == "Sqrt" and x.dtype == np.float32:
        return np.sqrt(x)
    if op == "Concat":
        return np.concatenate(args, axis=a["axis"])
    if op == "Split":
        axis = a["axis"]
        sizes = args[1].ravel()
        if np.any(sizes < 0) or sizes.sum() != x.shape[axis]:
            raise ValueError("Invalid Split widths")
        return tuple(np.split(x, sizes.cumsum()[:-1], axis=axis))
    if op == "Transpose":
        return x.transpose(a["perm"]).reshape(shape)
    if op in ("Flatten", "Reshape", "Squeeze", "Unsqueeze"):
        return x.reshape(shape)
    if op == "Slice":
        slices = [slice(None)] * x.ndim
        for begin, end, axis, step in zip(*(v.ravel() for v in args[1:]), strict=True):
            slices[axis] = slice(begin, end, step)
        return x[tuple(slices)]
    if op == "InsertZeros":
        sy, sx = a["stride"]
        y = np.zeros(shape, dtype=x.dtype)
        # ESP-DL InsertZeros copies codes even if the declared exponents differ.
        y[:, ::sy, ::sx] = x
        return y
    if op == "Clip":
        return x.clip(args[1], args[2])
    if op == "Relu":
        return np.maximum(x, 0)
    if op in ("ReduceMean", "ReduceSum", "GlobalAveragePool"):
        axes = (1, 2) if op == "GlobalAveragePool" else tuple(args[1].ravel())
        keep = bool(a.get("keepdims", 1))
        if x.dtype == np.float32:
            return (np.sum if op == "ReduceSum" else np.mean)(x, axis=axes, keepdims=keep)
        val = x.sum(axes, keepdims=keep, dtype=np.int64)
        count = 1 if op == "ReduceSum" else prod(x.shape[i] for i in axes)
        return requantize(val, exponent(g, src) - exponent(g, dst), dtype, mode, count)
    if op in ("AveragePool", "MaxPool"):
        kernel = a["kernel_shape"]
        patch = _windows(x, a, kernel, np.iinfo(x.dtype).min if op == "MaxPool" else 0)
        if op == "MaxPool":
            value, count = patch.max(axis=(-1, -2)), 1
        else:
            if any(a.get("pads", [])) and not a.get("count_include_pad"):
                raise NotImplementedError("AveragePool with variable valid count")
            value, count = patch.sum(axis=(-1, -2), dtype=np.int64), prod(kernel)
        return requantize(value, exponent(g, src) - exponent(g, dst), dtype, mode, count)
    if op == "Resize":
        y = _resize(x, a, shape)
        e = exponent(g, src) - exponent(g, dst)
        if y.dtype == np.float32:
            return _float_to_codes(y * 2.0**e, dtype, mode)
        return requantize(y, e, dtype, mode) if e else y
    if op in ("QuantizeLinear", "DequantizeLinear", "RequantizeLinear"):
        # ESP-DL aliases all three to TensorBase::assign. Its scale is
        # encoded by tensor exponents. For example, both pose-v2 exports
        # use an unused zero-valued scale input and output exponent -11.
        if np.any(args[2]):
            raise ValueError("Only symmetric quantization supported")
        if op == "QuantizeLinear":
            return _float_to_codes(x * 2.0 ** -exponent(g, dst), dtype, mode)
        if op == "DequantizeLinear":
            return x.astype(np.float32) * 2.0 ** exponent(g, src)
        return requantize(x, exponent(g, src) - exponent(g, dst), dtype, mode)
    if op == "Softmax":
        # Only COCO-320 uses the v2 Q20 / Q7 fused attention primitive.
        if x.shape == (1, 2, 100, 100) and len(g.nodes) == 252 and g.nodes[113] is node:
            return _packed_attention(g, node, {src: x}, "tiny_" + target, mode)
        axis = a.get("axis", -1)
        v = x.astype(np.float32) * 2.0 ** exponent(g, src)
        p = np.exp(v - v.max(axis=axis, keepdims=True))
        return p / p.sum(axis=axis, keepdims=True)
    if op == "LayerNormalization":
        if a.get("axis", -1) != -1:
            raise NotImplementedError("LayerNormalization axis")
        v, scale, bias = (
            arr.astype(np.float32) * 2.0 ** exponent(g, k) for arr, k in zip(args, node.inputs, strict=True)
        )
        centered = v - v.mean(axis=-1, keepdims=True)
        var = (centered**2).mean(axis=-1, keepdims=True)
        out = centered / np.sqrt(var + a.get("epsilon", 1e-5)) * scale + bias
        if dtype == "float32":
            return out
        return _float_to_codes(out * 2.0 ** (-exponent(g, dst)), dtype, mode)
    raise NotImplementedError(f"Unsupported op {node.op}")


def evaluate(g, node, args, target, state):
    """Compute a single stateless node and validate each declared tensor."""
    value = _one(g, node, args, target)
    out = value if isinstance(value, tuple) else (value,)
    for k, y in zip(node.outputs, out, strict=True):
        if y.dtype != g.dtypes[k] or y.shape != g.shapes[k]:
            raise ValueError(
                f"{node.name}: expected {k} {g.dtypes[k]} {g.shapes[k]}, got {y.dtype} {y.shape}"
            )
    return out
