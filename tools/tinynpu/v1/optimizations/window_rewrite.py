"""Rewrite grouped, dilated and stride-four convolutions into supported ONNX windows."""

import math
from copy import deepcopy

import numpy as np
from onnx import checker, helper, numpy_helper, shape_inference

from ..abi import align4
from ..frontend import shapes
from ..geometry import attrs, pad_for_window


def rewrite_windows(model, *, max_expansion=6.0):
    """Lower unsupported parameter combinations under a per-filter size budget.

    Measure expansion on logical OIHW weights, before normal OC4 packing. Keep
    shared constants immutable. Unsupported geometry still fails in the backend.
    """
    if not math.isfinite(max_expansion) or max_expansion < 1:
        raise ValueError("max_expansion must be finite and >= 1")
    dims = shapes(model)
    filters = {t.name: t for t in model.graph.initializer if len(t.dims) == 4}
    used = set(dims)
    # Most graphs already use native windows. Defer copying the graph and
    # reading filter data until a rewrite actually needs them.
    nodes, expanded = [], []
    decisions = []
    replaced = set()

    def fresh(name):
        start = name
        index = 0
        while name in used:
            index += 1
            name = f"{start}_{index}"
        used.add(name)
        return name

    for node in model.graph.node:
        if node.op_type != "Conv" or node.domain not in ("", "ai.onnx") or node.input[1] not in filters:
            nodes.append(node)
            continue
        a = attrs(node)
        sy, sx = a.get("strides", (1, 1))
        dy, dx = a.get("dilations", (1, 1))
        group = a.get("group", 1)
        kernel = filters[node.input[1]]
        co, cg, kh, kw = kernel.dims
        _, ci, h, w = dims[node.input[0]]
        y = node.output[0]
        _, _, oh, ow = dims[y]
        if min(dy, dx, group, sy, sx) < 1 or cg * group != ci or co % group:
            raise ValueError(f"{y}: invalid grouped convolution or window")
        # Preserve physical tap coordinates. Even factors can use native d=2.
        ndy, ndx = (2 if v % 2 == 0 else 1 for v in (dy, dx))
        fy, fx = dy // ndy, dx // ndx
        ny, nx = (kh - 1) * fy + 1, (kw - 1) * fx + 1
        eh, ew = (kh - 1) * dy + 1, (kw - 1) * dx + 1
        dense = group > 1 and (group != ci or co != ci or max(ny, nx) > 8 or (eh > 8 and w > 114))
        sample = sy == sx == 4
        if not (dense or sample or fy > 1 or fx > 1):
            nodes.append(node)
            continue
        new_group = 1 if dense else group
        new_ci = ci // new_group
        ratio = ny * nx * new_ci / (kh * kw * cg)
        if ratio > max_expansion:
            raise ValueError(
                f"{y}: window rewrite expands weights {ratio:.3g}x, "
                f"above --max-weight-expansion {max_expansion:g}"
            )
        if max(ny, nx) > 16 or (new_group == 1 and ny * nx * align4(ci) > 2044):
            raise ValueError(f"{y}: expanded kernel exceeds hardware window capacity")
        inputs = list(node.input)
        if dense or fy > 1 or fx > 1:
            weights = numpy_helper.to_array(kernel)
            packed = np.zeros((co, new_ci, ny, nx), dtype=weights.dtype)
            if dense:
                block = co // group
                for i in range(group):
                    out = slice(i * block, (i + 1) * block)
                    packed[out, i * cg : (i + 1) * cg, ::fy, ::fx] = weights[out]
            else:
                packed[:, :, ::fy, ::fx] = weights
            replaced.add(inputs[1])
            inputs[1] = fresh(y + "__expanded_weights")
            expanded.append(numpy_helper.from_array(packed, inputs[1]))
        a.update(kernel_shape=[ny, nx], dilations=[ndy, ndx], group=new_group)
        if sample:
            # Freeze SAME_UPPER/LOWER at the original sampling phase before
            # changing the stride. A 1x1 max pool is a bit-exact decimator.
            top, bottom, left, right = pad_for_window(a, h, w, oh, ow, eh, ew, sy, sx)
            a.pop("auto_pad", None)
            a.update(strides=[2, 2], pads=[top, left, bottom, right])
        mid = fresh(y + "__stride2") if sample else y
        nodes.append(helper.make_node("Conv", inputs, [mid], name=node.name, **a))
        if sample:
            nodes.append(helper.make_node("MaxPool", [mid], [y], kernel_shape=[1, 1], strides=[2, 2]))
        decisions.append(
            dict(
                output=y,
                dilation=[dy, dx],
                kernel=[ny, nx],
                dense_groups=group if dense else 0,
                decimate=sample,
                weight_ratio=ratio,
            )
        )
    if not decisions:
        return model, []
    result = deepcopy(model)
    graph = result.graph
    del graph.node[:]
    graph.node.extend(nodes)
    graph.initializer.extend(expanded)
    live = {name for node in nodes for name in node.input}
    live.update(x.name for x in (*graph.input, *graph.output))
    unused = replaced - live
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in unused:
            del graph.initializer[i]
    checker.check_model(result)
    return shape_inference.infer_shapes(result, strict_mode=True, data_prop=True), decisions
