"""Independent NumPy evaluation of static INT8 ESP-DL vision graphs.

Run with OPENBLAS_NUM_THREADS=1 for small matrix products. Targets p4, s3 and
tiny select one rounding rule. The tiny_p4 and tiny_s3 targets apply
the per-operator rounding profile used by the corresponding v2 package. They do not emulate chip
timing, platform-specific accumulator compression or the ESP-IDF runtime.
No TinyNPU graph lowering, physical activation padding or C model is used.
"""

import numpy as np

from .reader import Graph


def _divide(x, divisor, target):
    # Floor quotient, nonnegative remainder. At a tie choose the upper
    # integer on S3, the even integer on P4, and the larger magnitude on Tiny.
    q, r = np.divmod(x, divisor)
    if target == "s3":
        return q + (r * 2 >= divisor)
    tie = (q & 1) != 0 if target == "p4" else x >= 0
    return q + ((r * 2 > divisor) | ((r * 2 == divisor) & tie))


def _scale(x, exponent, target, count=1):
    """Quantize x * 2**exponent / count once and clamp to signed INT8."""
    value = np.asarray(x, np.int64)
    e = np.asarray(exponent, np.int64)
    if np.any(e < -45) or np.any(e > 30) or count <= 0 or count > 65536:
        raise ValueError("Scale outside the supported INT8 vision graph range")
    if np.any(e > 0):
        value = value << np.maximum(e, 0)
    if count != 1 or np.any(e < 0):
        value = _divide(value, count << np.maximum(-e, 0), target)
    return value.clip(-128, 127).astype(np.int8)


def _exp(g, name):
    exponents = g.exponents[name]
    if len(exponents) != 1:
        raise ValueError(f"Expected a scalar activation exponent for {name}")
    return exponents[0]


def _windows(x, attrs, kernel, pad_value=0):
    if x.ndim != 4 or attrs.get("auto_pad", "NOTSET") != "NOTSET" or attrs.get("ceil_mode", 0):
        raise ValueError("Expected NHWC spatial input with explicit padding")
    sy, sx = attrs.get("strides", (1, 1))
    dy, dx = attrs.get("dilations", (1, 1))
    t, left, b, r = attrs.get("pads", (0, 0, 0, 0))
    if min(t, left, b, r) < 0 or min(sy, sx, dy, dx) <= 0:
        raise ValueError("Invalid padding, stride or dilation")
    if t or left or b or r:
        x = np.pad(x, ((0, 0), (t, b), (left, r), (0, 0)), constant_values=pad_value)
    kh, kw = kernel
    window = ((kh - 1) * dy + 1, (kw - 1) * dx + 1)
    patches = np.lib.stride_tricks.sliding_window_view(x, window, axis=(1, 2))
    return patches[:, ::sy, ::sx, :, ::dy, ::dx]


def _dot(x, w):
    # Exact integer products and partial sums in binary64. Even 2^20
    # terms of magnitude 128*128 have absolute sum at most 2^34.
    if x.shape[-1] > 1 << 20 or w.dtype != np.int8 or x.dtype != np.int8:
        raise ValueError("Expected bounded INT8 dot products")
    rows = x.reshape(-1, x.shape[-1])
    product = rows.astype(np.float64) @ w.astype(np.float64).T
    return product.astype(np.int64).reshape(*x.shape[:-1], w.shape[0])


def _linear(g, node, x, target):
    from . import weights

    attrs = node.attrs
    if node.op == "MatMul":
        # OCR has two static RHS matrices. Each product is requantized
        # before adding the separate INT8 broadcast bias in the next node.
        dot = _dot(x, weights.matmul(g, node))
        bias = 0
    elif node.op == "Gemm":
        if attrs.get("transA", 0) or attrs.get("alpha", 1) != 1 or attrs.get("beta", 1) != 1:
            raise ValueError("Unsupported Gemm attributes")
        w, bias = weights.gemm(g, node)
        dot = _dot(x, w)
    else:
        w, bias, group = weights.conv(g, node)
        co, kh, kw, depth = w.shape
        one_dimensional = x.ndim == 3
        if one_dimensional:
            left, right = attrs.get("pads", (0, 0))
            attrs = {
                **attrs,
                "strides": (1, *attrs.get("strides", (1,))),
                "dilations": (1, *attrs.get("dilations", (1,))),
                "pads": (0, left, 0, right),
            }
            x = x[:, None, :, :]
        patches = _windows(x, attrs, (kh, kw))
        if group == 1:
            flat = patches.transpose(0, 1, 2, 4, 5, 3).reshape(*patches.shape[:3], kh * kw * depth)
            dot = _dot(flat, w.reshape(co, -1))
        elif group == co == x.shape[-1] and depth == 1:
            dot = np.einsum("nhwcij,cij->nhwc", patches, w[:, :, :, 0], dtype=np.int64)
        else:
            raise ValueError("Expected ordinary or multiplier-one depthwise Conv")
        if one_dimensional:
            dot = dot.squeeze(axis=1)
    ew = np.asarray(g.exponents[node.inputs[1]], np.int64)
    if ew.size not in (1, dot.shape[-1]):
        raise ValueError("Expected scalar or per-output-channel weight exponent")
    product_exp = _exp(g, node.inputs[0]) + ew
    if len(node.inputs) > 2 and node.inputs[2]:
        if not np.all(np.asarray(g.exponents[node.inputs[2]]) == product_exp):
            raise ValueError("Bias does not share the product exponent")
    # Keep the full mathematical result. Some P4 detector channels have
    # bias INT32_MIN, nonzero weights and an identically zero ReLU.
    acc = dot + bias
    result = _scale(acc, product_exp - _exp(g, node.outputs[0]), target)
    activation = attrs.get("activation", "Linear")
    if activation == "Relu":
        return np.maximum(result, 0)
    if activation != "Linear":
        raise ValueError(f"Unsupported fused activation {activation}")
    return result


def _evaluate(g, node, values, target):
    op, attrs = node.op, node.attrs
    src, dst = node.inputs[0], node.outputs[0]
    x = values[src]
    ex, ey = _exp(g, src), _exp(g, dst)
    if op in ("Conv", "Gemm", "MatMul"):
        return _linear(g, node, x, target)
    if op == "PRelu":
        from . import weights

        alpha = weights.prelu(g, node)
        slope = _exp(g, node.inputs[1])
        neg = _scale(x.astype(np.int64) * alpha, ex + slope - ey, target)
        return np.where(x < 0, neg, _scale(x, ex - ey, target))
    if op == "RequantizeLinear":
        if len(node.inputs) > 2 and np.any(values[node.inputs[2]] != 0):
            raise ValueError("Expected symmetric requantization")
        return _scale(x, ex - ey, target)
    if op in ("Sigmoid", "HardSigmoid", "Gelu", "HardSwish", "Swish"):
        table = g.constants[attrs["lut"]].reshape(256)
        return table[x.astype(np.int16) + 128]
    if op in ("Add", "Mul"):
        name = node.inputs[1]
        rhs = values[name].astype(np.int64)
        er = _exp(g, name)
        left = x.astype(np.int64)
        if op == "Mul":
            return _scale(left * rhs, ex + er - ey, target)
        common = min(ex, er)
        if max(ex, er) - common > 16:
            raise ValueError("Unsupported ADD exponent span")
        if target == "tiny" and not (-16 <= common - ey and max(ex, er) - ey <= 7):
            raise ValueError("ADD terms outside the exact Q16 range")
        # The powers of two in these graphs can be represented exactly
        # as Q16 terms. Align at the smaller exponent and round once.
        return _scale((left << (ex - common)) + (rhs << (er - common)), common - ey, target)
    if op in ("GlobalAveragePool", "ReduceMean", "ReduceSum"):
        axes = (1, 2) if op == "GlobalAveragePool" else tuple(values[node.inputs[1]].ravel())
        if axes != (1, 2) or attrs.get("keepdims", 1) != 1:
            raise ValueError("Expected a spatial reduction keeping both axes")
        total = x.sum(axes, keepdims=True, dtype=np.int64)
        count = 1 if op == "ReduceSum" else x.shape[1] * x.shape[2]
        return _scale(total, ex - ey, target, count)
    if op in ("MaxPool", "AveragePool"):
        kh, kw = attrs["kernel_shape"]
        windows = _windows(x, attrs, (kh, kw), -128 if op == "MaxPool" else 0)
        if op == "MaxPool":
            return _scale(windows.max((-1, -2)), ex - ey, target)
        if any(attrs.get("pads", ())) and not attrs.get("count_include_pad", 0):
            raise ValueError("Padding-excluding AveragePool is unsupported")
        return _scale(windows.sum((-1, -2), dtype=np.int64), ex - ey, target, kh * kw)
    if op == "Split":
        axis = attrs["axis"]
        lengths = values[node.inputs[1]].ravel()
        if lengths.sum() != x.shape[axis] or any(_exp(g, t) != ex for t in node.outputs):
            raise ValueError("Invalid split")
        return np.split(x, np.cumsum(lengths)[:-1], axis)
    if op == "Concat":
        if any(_exp(g, t) != ey for t in node.inputs):
            raise ValueError("Concat requires identical input and output exponents")
        return np.concatenate([values[t] for t in node.inputs], attrs["axis"])
    if ex != ey:
        raise ValueError("Unexpected exponent change on a layout operation")
    if op == "Resize":
        if (
            attrs.get("mode") != "nearest"
            or attrs.get("coordinate_transformation_mode") != "asymmetric"
            or attrs.get("nearest_mode") != "floor"
            or not np.array_equal(values[node.inputs[2]], [1, 1, 2, 2])
        ):
            raise ValueError("Only 2x nearest-neighbor Resize is supported")
        return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)
    if op == "Transpose":
        # ESP-DL advertises NHWC-style dimensions even for the terminal
        # NHWC -> NCHW reorder. Flatten consumes the permuted byte order.
        return x.transpose(attrs["perm"]).reshape(g.shapes[dst])
    if op == "Squeeze":
        # PP-OCR stores transposed NCHW bytes with a declared NHWC shape.
        # The axis in Squeeze is relative to the physical transpose.
        axes = tuple(values[node.inputs[1]].ravel())
        if x.ndim == 4 and any(x.shape[axis] != 1 for axis in axes):
            producer = next(n for n in g.nodes if src in n.outputs)
            if producer.op != "Transpose" or producer.attrs["perm"] != [0, 3, 1, 2]:
                raise ValueError("Squeeze requires singleton axes")
            x = x.reshape(tuple(g.shapes[producer.inputs[0]][i] for i in producer.attrs["perm"]))
        return x.squeeze(axis=axes)
    if op in ("Flatten", "Reshape"):
        return x.reshape(g.shapes[dst])
    raise ValueError(f"Unsupported ESP-DL operator {op}")


def _packed_attention(g, node, values, target, rounding):
    """Follow the original PPQ graph, including the split 96+4 RHS layout."""
    x = values[node.inputs[0]]
    if node.op == "Slice":
        starts, ends, axes, steps = (values[k].ravel() for k in node.inputs[1:])
        if tuple(axes) != (0, 1, 2, 3) or tuple(steps) != (1, 1, 1, 1):
            raise ValueError("Expected PPQ attention split")
        return x[tuple(slice(a, b) for a, b in zip(starts, ends, strict=True))]
    if node.op == "MatMul":
        # The reader retains the packed bytes of the ESP-DL Conv filter.
        # The first 96 output channels are in groups of 16. The final
        # four channels each retain a contiguous input-channel vector.
        a, b = node.inputs
        rhs = values[b]
        if x.ndim != 4 or rhs.shape != (*x.shape[:2], x.shape[-1], 100):
            raise ValueError("Expected batched MatMul with 100 output positions")
        packed = rhs.reshape(*x.shape[:2], 100, x.shape[-1])
        front = packed[:, :, :96].reshape(*x.shape[:2], 6, x.shape[-1], 16)
        front = front.swapaxes(-1, -2).reshape(*x.shape[:2], 96, x.shape[-1])
        w = np.concatenate((front, packed[:, :, 96:]), axis=2)
        exponent = _exp(g, a) + _exp(g, b) - _exp(g, node.outputs[0])
        return _scale(x.astype(np.int64) @ w.swapaxes(-1, -2), exponent, rounding)
    if node.op == "Mul":
        return _evaluate(g, node, values, target.removeprefix("tiny_"))
    if node.op == "Softmax":
        delta = x.astype(np.int16) - x.max(axis=-1, keepdims=True)
        log_probs = delta * (2.0 ** _exp(g, node.inputs[0]))
        if target.startswith("tiny"):
            # This is the exact Q20 entry value, before integer normalization.
            numer = np.rint(np.exp(log_probs) * (1 << 20)).astype(np.int64)
            denom = numer.sum(axis=-1, keepdims=True)
            code = ((128 * numer + denom // 2) // denom).clip(0, 127)
            return code.astype(np.float32) / np.float32(128)
        exp = np.exp(log_probs.astype(np.float32))
        return exp / exp.sum(axis=-1, keepdims=True)
    if node.op == "QuantizeLinear":
        scale, zero = (values[k].item() for k in node.inputs[1:])
        codes = x / scale + zero
        rounded = np.floor(codes + 0.5) if target == "s3" else np.rint(codes)
        return rounded.clip(-128, 127).astype(np.int8)
    if node.op == "Add":
        # PPQ declares NHWC-like dimensions on a physical NCHW transpose.
        # Restore the byte view consumed by the equal-exponent residual.
        k = node.inputs[1]
        return _evaluate(g, node, {**values, k: values[k].reshape(x.shape)}, rounding)
    return _evaluate(g, node, values, rounding)


def run(graph: Graph, feed: dict[str, np.ndarray], target: str = "tiny") -> dict[str, np.ndarray]:
    """Return inputs, constants and every node result keyed by original tensor name."""
    if target not in ("tiny", "p4", "s3", "tiny_p4", "tiny_s3"):
        raise ValueError("Expected target tiny, p4, s3, tiny_p4 or tiny_s3")
    if set(feed) != set(graph.inputs):
        raise ValueError(f"Expected graph inputs {graph.inputs}")
    values = {**graph.constants, **feed}

    attention = (
        len(graph.nodes) == 252
        and len(graph.inputs) == 1
        and graph.shapes[graph.inputs[0]] == (1, 320, 320, 3)
        and graph.nodes[111].op == "MatMul"
        and graph.nodes[122].op == "MatMul"
    )

    def check(name, array):
        if (
            attention
            and name == graph.nodes[113].outputs[0]
            and graph.dtypes[name] == "float32"
            and array.dtype == np.float32
            and array.shape == graph.shapes[name]
        ):
            return
        if graph.dtypes[name] != "int8" or array.dtype != np.int8 or array.shape != graph.shapes[name]:
            raise ValueError(f"{name}: expected INT8 {graph.shapes[name]}, got {array.dtype} {array.shape}")

    for name in graph.inputs:
        check(name, values[name])
    for i, node in enumerate(graph.nodes):
        rounding = target
        if target.startswith("tiny_"):
            rounding = "tiny"
            if node.op == "RequantizeLinear":
                rounding = target[5:]
            if target == "tiny_s3" and node.op in (
                "Conv",
                "Gemm",
                "PRelu",
                "MatMul",
                "GlobalAveragePool",
                "ReduceMean",
                "ReduceSum",
            ):
                rounding = "s3"
        if attention and 95 <= i <= 126:
            result = _packed_attention(graph, node, values, target, rounding)
        else:
            result = _evaluate(graph, node, values, rounding)
        outputs = result if node.op == "Split" else [result]
        for name, array in zip(node.outputs, outputs, strict=True):
            check(name, array)
            values[name] = array
    return values
