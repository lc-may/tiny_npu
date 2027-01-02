"""Host kernels for the LT-DETRv2 exports in ESP-DL 11edaa0.

The graph retains its INT8/INT16 boundaries. Attention uses mathematical
float32 softmax with bounded query tiles, so ESP vector LUT/kernel
approximations may differ. These routines are host execution, not NPU ops.
See models/ltdetrv2/operators and esp-dl/dl/base in the pinned source tree.
"""

from pathlib import Path

import numpy as np

_FIELDS = {
    "Attention": (3, ()),
    "RotaryEmbedding": (3, ()),
    "ProposalTopKSelect": (3, ("topk",)),
    "TopK": (2, ("axis", "sorted", "largest")),
    "MSDeformableAttention": (3, ("spatial_shapes", "num_points_list")),
    "GatedLayerNorm": (5, ("epsilon",)),
    "InverseSigmoid": (1, ("eps",)),
    "DFineBoxDecode": (3, ()),
}
OPS = frozenset(_FIELDS)


def _require(ok, msg):
    if not ok:
        raise ValueError("LT-DETRv2: " + msg)


def _scale(g, name):
    if g.dtypes[name] == "float32":
        return np.float32(1)
    exp = g.exponents[name]
    _require(len(exp) == 1 and -60 <= exp[0] <= 60, f"expected a scalar exponent for {name}")
    return np.float32(2.0 ** exp[0])


def example(g, root):
    """Full bus example, RGB stretch and ImageNet normalization per ltdetrv2.cpp."""
    from PIL import Image

    from .inputs import _resize

    (name,) = g.inputs
    b, h, w, c = g.shapes[name]
    _require(
        (b, c) == (1, 3) and h == w and h in (512, 640) and g.dtypes[name] == "int8",
        "unexpected image layout",
    )
    with Image.open(Path(root) / "examples/ltdetrv2/main/bus.jpg") as image:
        pixels, _ = _resize(np.asarray(image.convert("RGB")), h, w, False)
    mean = np.array([123.675, 116.28, 103.53], np.float32)
    std = np.array([58.395, 57.12, 57.375], np.float32)
    values = (pixels - mean) * (np.float32(1) / std) / _scale(g, name)
    return {name: np.rint(values).clip(-128, 127).astype(np.int8)[None]}


def _attention(q, k, v, scale=None):
    """Attend to *all* keys for each query. Never renormalize partial key tiles."""
    _require(
        q.ndim == 4 and k.shape == v.shape and q.shape == k.shape, "expected self attention in BHSD order"
    )
    scale = np.float32(1.0 / np.sqrt(q.shape[-1]) if scale is None else scale)
    _require(np.isfinite(scale) and scale > 0, "invalid attention scale")
    y = np.empty_like(q)
    kt = k.swapaxes(-1, -2)
    # Limit the 1601-token encoder temporaries to 128 query rows per head.
    for i in range(0, q.shape[-2], 128):
        tile = slice(i, i + 128)
        scores = (q[..., tile, :] @ kt) * scale
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        y[..., tile, :] = scores @ v
    return y


def _rotary(x, cos, sin):
    batch, _, length, d = x.shape
    _require(cos.shape == sin.shape == (batch, length, d // 2) and d % 2 == 0, "invalid rotary cache shape")
    # NeoX pairs the two halves of each head.
    a, b = np.split(x, 2, axis=-1)
    c, s = cos[:, None], sin[:, None]
    return np.concatenate((a * c - b * s, a * s + b * c), axis=-1)


def _rank(x, k):
    _require(0 < k <= x.shape[-1], "K out of range")
    # Keep the lower input index on ties. Cast before negating signed minima.
    return np.argsort(-x.astype(np.float32), axis=-1, kind="stable")[..., :k].astype(np.int64)


def _select(logits, memory, anchors, k):
    b, count, _ = logits.shape
    _require(
        memory.shape[:2] == (b, count) and anchors.shape in ((b, count, 4), (1, count, 4)),
        "invalid proposals",
    )
    indices = _rank(logits.max(axis=-1), k)[..., None]
    return tuple(np.take_along_axis(a, indices, axis=1) for a in (memory, logits, anchors))


def _msda(values, locations, attn, shapes, points):
    """Bilinear deformable sampling. Outside the feature map each tap is zero."""
    b, n, heads, channels = values.shape
    _require(points and len(shapes) == 2 * len(points) and min(*shapes, *points) > 0, "invalid levels")
    levels = list(zip(shapes[::2], shapes[1::2], points))
    _require(sum(h * w for h, w, _ in levels) == n, "invalid spatial extent")
    _require(
        locations.shape == (b, locations.shape[1], heads, sum(points), 2)
        and locations.shape[:-1] == attn.shape,
        "invalid sampling tensor",
    )
    out = np.zeros((*locations.shape[:3], channels), np.float32)
    batch = np.arange(b)[:, None, None]
    head = np.arange(heads)[None, None, :]
    start = point = 0
    for h, w, num in levels:
        for _ in range(num):
            xy = locations[..., point, :] * np.array([w, h], np.float32) - np.float32(0.5)
            xy0 = np.floor(xy)
            fx, fy = np.moveaxis(xy - xy0, -1, 0)
            x0, y0 = np.moveaxis(xy0.astype(np.int32), -1, 0)
            samples = np.zeros_like(out)
            for x, wx in ((x0, 1 - fx), (x0 + 1, fx)):
                for y, wy in ((y0, 1 - fy), (y0 + 1, fy)):
                    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    idx = start + np.where(valid, y * w + x, 0)
                    samples += values[batch, idx, head] * (wx * wy * valid)[..., None]
            out += samples * attn[..., point, None]
            point += 1
        start += h * w
    return out.reshape(b, locations.shape[1], heads * channels)


def _gated(gates, a, b, gamma, beta, epsilon, scale):
    _require(
        epsilon > 0 and a.shape == b.shape and gamma.shape == beta.shape == a.shape[-1:], "invalid gated norm"
    )
    _require(gates.shape == (*a.shape[:-1], 2 * a.shape[-1]), "invalid gates")
    # ESP tabulates the positive half of sigmoid and interpolates large domains.
    limit = min(32768, int(18.0 / scale) + 1)
    step = 1
    while limit // step > 8192:
        step *= 2
    table = 1 / (1 + np.exp(-np.arange(limit // step + 2, dtype=np.float32) * step * scale))
    pos = np.minimum(np.abs(gates) / (step * scale), len(table) - 1)
    lo = np.minimum(pos.astype(np.int32), len(table) - 2)
    weight = table[lo] + (table[lo + 1] - table[lo]) * (pos - lo.astype(np.float32))
    left, right = np.split(np.where(gates < 0, 1 - weight, weight), 2, axis=-1)
    y = a * left + b * right
    y -= y.mean(axis=-1, keepdims=True)
    return y / np.sqrt((y * y).mean(axis=-1, keepdims=True) + epsilon) * gamma + beta


def _dfine(box, distances, scale):
    _require(box.shape == distances.shape and box.shape[-1] == 4 and scale.size == 1, "invalid box inputs")
    size = np.abs(scale.item())
    _require(np.isfinite(size) and size > 0, "invalid regression scale")
    center = box[..., :2]
    wh = box[..., 2:] * np.float32(1.0 / size)
    lo = center - (size * 0.5 + distances[..., :2]) * wh
    hi = center + (size * 0.5 + distances[..., 2:]) * wh
    return np.concatenate(((lo + hi) * 0.5, hi - lo), axis=-1)


def evaluate(g, node, args, target, state):
    """Return logical tensors in the original graph's shapes and dtypes."""
    op, attrs = node.op, node.attrs
    _require(target == "p4" and op in OPS, f"unsupported {op} on {target}")
    count, fields = _FIELDS[op]
    required = {"quant_type", *fields}
    optional = {"scale"} if op == "Attention" else set()
    _require(required <= attrs.keys() <= required | optional, f"unsupported attributes for {op}")
    _require(
        len(node.inputs) == len(args) == count and all(x is not None for x in args),
        f"invalid input list for {node.name}",
    )
    for x, name in zip(args, node.inputs):
        _require(x.shape == g.shapes[name] and x.dtype.name == g.dtypes[name], f"invalid input {name}")
    if op == "TopK":
        x, k = args
        _require(
            attrs["axis"] in (-1, x.ndim - 1) and attrs["largest"] == attrs["sorted"] == 1, "unsupported TopK"
        )
        _require(x.dtype == np.int16 and k.dtype == np.int64 and k.size == 1, "invalid TopK data")
        _require(_scale(g, node.inputs[0]) == _scale(g, node.outputs[0]), "TopK requantization")
        ix = _rank(x, k.item())
        values, indices = node.outputs
        _require(
            g.shapes[values] == g.shapes[indices] == ix.shape
            and g.dtypes[values] == "int16"
            and g.dtypes[indices] == "int64",
            "invalid TopK outputs",
        )
        return np.take_along_axis(x, ix, axis=-1), ix
    vals = [x.astype(np.float32) * _scale(g, k) for x, k in zip(args, node.inputs)]
    if op == "Attention":
        ys = (_attention(*vals, attrs.get("scale")),)
    elif op == "RotaryEmbedding":
        ys = (_rotary(*vals),)
    elif op == "ProposalTopKSelect":
        ys = _select(*vals, attrs["topk"])
    elif op == "MSDeformableAttention":
        ys = (_msda(*vals, attrs["spatial_shapes"], attrs["num_points_list"]),)
    elif op == "GatedLayerNorm":
        ys = (_gated(*vals, attrs["epsilon"], _scale(g, node.inputs[0])),)
    elif op == "DFineBoxDecode":
        ys = (_dfine(*vals),)
    else:
        eps = attrs["eps"]
        _require(0 < eps < 1, "invalid inverse sigmoid epsilon")
        x = vals[0].clip(0, 1)
        ys = (np.log(np.maximum(x, eps) / np.maximum(1 - x, eps)),)
    outputs = []
    for y, name in zip(ys, node.outputs, strict=True):
        _require(y.shape == g.shapes[name] and np.isfinite(y).all(), f"invalid result for {name}")
        dt = np.dtype(g.dtypes[name])
        limits = np.iinfo(dt)
        outputs.append(np.rint(y / _scale(g, name)).clip(limits.min, limits.max).astype(dt))
    return tuple(outputs)
