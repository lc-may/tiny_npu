"""Decode ESP32-S3/P4 parameters packed by esp-ppq ResetParamLayoutPattern.

The FlatBuffer records the kernel dimensions, but the bytes follow the SIMD
layout of the target. This decoder assumes S3/P4 exports. CPU-only exports
use a different layout with the same dimensions and no layout tag.
"""

import numpy as np

from .reader import Graph, Node


# Activation dtype, filter dtype, bias dtype, outputs per packed block.
# W8A16 follows the eight-lane accumulator even though its weights are bytes.
_FORMATS = {
    "S8": (np.int8, np.int8, np.int32, 16),
    "S16": (np.int16, np.int16, np.int64, 8),
    "W8A16": (np.int16, np.int8, np.int64, 8),
}


def _constant(graph, node, name, dtype):
    data = graph.constants.get(name)
    if data is None or data.dtype != dtype:
        raise ValueError(f"{node.name}: expected a constant {np.dtype(dtype)} tensor for {name}")
    return data


def _exponents(graph, node, name, channels=1):
    exps = graph.exponents.get(name, ())
    if len(exps) not in (1, channels):
        raise ValueError(f"{node.name}: invalid exponent count for {name}")
    return np.asarray(exps, dtype=np.int64)


def _bias(graph, node, outputs, dtype):
    # S3's 20/40-bit bias packing is performed by TensorBase::reset_bias_layout
    # after loading. The serialized bias is already in accumulator units.
    x, w, *bias = node.inputs
    acc_exp = _exponents(graph, node, x) + _exponents(graph, node, w, outputs)
    if not bias or not bias[0]:
        return np.zeros(outputs, dtype=dtype)
    b = _constant(graph, node, bias[0], dtype)
    if b.size != outputs or np.any(_exponents(graph, node, bias[0], outputs) != acc_exp):
        raise ValueError(f"{node.name}: bias must have one accumulator-domain value per output")
    return b.reshape(outputs)


def _unpack(data, group, block):
    # Convolution and Gemm share the same packing. Treat a 1D filter as H=1.
    h, w, a, b = (1, *data.shape) if data.ndim == 3 else data.shape
    ci, co = (a, b) if group == 1 else (b, a)
    full = co // block * block
    raw = data.reshape(-1)
    offset = full * h * w * ci
    kernel = np.empty((co, h, w, ci), dtype=data.dtype)
    if full:
        blocks = raw[:offset].reshape(full // block, h, w, ci, block)
        kernel[:full].reshape(-1, block, h, w, ci)[:] = blocks.transpose(0, 4, 1, 2, 3)
    if full < co:
        # Full blocks are interleaved. The unpadded tail is OHWI for regular
        # filters and IHWO for depthwise filters, including when co < block.
        tail = raw[offset:]
        if group == 1:
            kernel[full:] = tail.reshape(co - full, h, w, ci)
        else:
            kernel[full:] = tail.reshape(ci, h, w, co - full).transpose(3, 1, 2, 0)
    return kernel


def _kernel(graph, node, group):
    fmt = _FORMATS.get(node.attrs.get("quant_type"))
    if fmt is None or len(node.inputs) not in (2, 3) or len(node.outputs) != 1:
        raise ValueError(f"{node.name}: expected an integer filter and optional bias")
    activation_dtype, weight_dtype, bias_dtype, block = fmt
    x, w = node.inputs[:2]
    y = node.outputs[0]
    data = _constant(graph, node, w, weight_dtype)
    if data.ndim not in (3, 4) or not data.size:
        raise ValueError(f"{node.name}: invalid packed filter dimensions {data.shape}")
    if node.op == "Gemm" and data.shape[:-2] != (1, 1):
        raise ValueError(f"{node.name}: expected a packed 1x1 Gemm filter")
    if tuple(node.attrs.get("kernel_shape", data.shape[:-2])) != data.shape[:-2]:
        raise ValueError(f"{node.name}: inconsistent kernel_shape")
    if not isinstance(group, int) or group < 1:
        raise ValueError(f"{node.name}: expected a positive integer group")
    if group > 1 and data.shape[-2:] != (group, 1):
        raise ValueError(f"{node.name}: only depthwise convolution with multiplier one is supported")
    ci, co = data.shape[-2:] if group == 1 else (group, group)
    dtype = np.dtype(activation_dtype).name
    for name, channels in ((x, ci), (y, co)):
        if graph.shapes.get(name, ())[-1:] != (channels,) or graph.dtypes.get(name) != dtype:
            raise ValueError(f"{node.name}: unexpected activation shape or dtype for {name}")
    bias = _bias(graph, node, co, bias_dtype)
    return _unpack(data, group, block), bias


def conv(graph: Graph, node: Node) -> tuple[np.ndarray, np.ndarray, int]:
    """Return OHWI weights, accumulator bias and group. Depthwise uses CHW1."""
    if node.op != "Conv":
        raise ValueError(f"{node.name}: expected Conv")
    group = node.attrs.get("group", 1)
    weights, bias = _kernel(graph, node, group)
    return weights, bias, group


def gemm(graph: Graph, node: Node) -> tuple[np.ndarray, np.ndarray]:
    """Return OI weights and accumulator bias for an already normalized Gemm."""
    if node.op != "Gemm" or any(node.attrs.get(key, 0) for key in ("transA", "transB")):
        raise ValueError(f"{node.name}: expected a Gemm with transA=transB=0")
    if any(node.attrs.get(key, 1) != 1 for key in ("alpha", "beta")):
        raise ValueError(f"{node.name}: expected Gemm alpha=beta=1")
    weights, bias = _kernel(graph, node, 1)
    return weights[:, 0, 0, :], bias


def matmul(graph: Graph, node: Node) -> np.ndarray:
    """Restore the OI matrix for an S8 MatMul with a constant rank-two RHS."""
    if node.op != "MatMul" or node.attrs.get("quant_type") != "S8" or len(node.inputs) != 2:
        raise ValueError(f"{node.name}: expected S8 MatMul with a constant RHS")
    x, w = node.inputs
    data = _constant(graph, node, w, np.int8)
    if data.ndim != 2 or not data.size:
        raise ValueError(f"{node.name}: expected a rank-two packed MatMul matrix")
    ci, co = data.shape
    (y,) = node.outputs
    if graph.shapes[x][-1] != ci or graph.shapes[y] != (*graph.shapes[x][:-1], co):
        raise ValueError(f"{node.name}: packed MatMul dimensions disagree with activations")
    _exponents(graph, node, w, co)
    # esp-ppq restores the original IO dimensions after packing a 1x1 kernel.
    return _unpack(data.reshape(1, 1, ci, co), 1, 16)[:, 0, 0, :]


def prelu(graph: Graph, node: Node) -> np.ndarray:
    """Return one unscaled slope code per channel, broadcasting a scalar."""
    quant = node.attrs.get("quant_type")
    if node.op != "PRelu" or quant not in ("S8", "S16") or len(node.inputs) != 2:
        raise ValueError(f"{node.name}: expected integer PRelu with a constant slope")
    x, alpha = node.inputs
    channels = graph.shapes[x][-1]
    slope = _constant(graph, node, alpha, _FORMATS[quant][0])
    _exponents(graph, node, alpha)
    if channels <= 0 or slope.size not in (1, channels) or sum(d > 1 for d in slope.shape) > 1:
        raise ValueError(f"{node.name}: expected a scalar or channel-wise PRelu slope")
    return np.broadcast_to(slope.reshape(-1), (channels,))
