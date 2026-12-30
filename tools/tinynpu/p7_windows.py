"""Shape rewrites for the P7 compiler. Emit only existing P6 instructions."""
from copy import deepcopy
import math

import numpy as np
from onnx import checker, helper, numpy_helper, shape_inference

from .frontend import initializers, shapes
from .lower import attrs, pad_for_window


def rewrite_windows(model, *, max_expansion=6.0):
    """Lower unsupported parameter combinations under a per-filter size budget.

    Measure expansion on logical OIHW weights, before normal OC4 packing. Keep
    shared constants immutable. Unsupported geometry still fails in the backend.
    """
    if not math.isfinite(max_expansion) or max_expansion < 1:
        raise ValueError("max_expansion must be finite and >= 1")
    dims, constants = shapes(model), initializers(model)
    used = set(dims)
    result = deepcopy(model)
    graph = result.graph
    del graph.node[:]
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
        if (node.op_type != "Conv" or node.domain not in ("", "ai.onnx")
                or node.input[1] not in constants or constants[node.input[1]].ndim != 4):
            graph.node.append(node)
            continue
        a = attrs(node)
        sy, sx = a.get("strides", (1, 1))
        dy, dx = a.get("dilations", (1, 1))
        group = a.get("group", 1)
        weights = constants[node.input[1]]
        co, cg, kh, kw = weights.shape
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
        dense = group > 1 and (group != ci or co != ci or max(ny, nx) > 8
                               or (eh > 8 and w > 114))
        sample = sy == sx == 4
        if not (dense or sample or fy > 1 or fx > 1):
            graph.node.append(node)
            continue
        new_group = 1 if dense else group
        new_ci = ci // new_group
        ratio = ny * nx * new_ci / (kh * kw * cg)
        if ratio > max_expansion:
            raise ValueError(f"{y}: window rewrite expands weights {ratio:.3g}x, "
                             f"above --max-weight-expansion {max_expansion:g}")
        if max(ny, nx) > 16 or (new_group == 1 and ny * nx * ((ci + 3) & ~3) > 2044):
            raise ValueError(f"{y}: expanded kernel exceeds P6 window capacity")
        inputs = list(node.input)
        if dense or fy > 1 or fx > 1:
            packed = np.zeros((co, new_ci, ny, nx), dtype=weights.dtype)
            if dense:
                block = co // group
                for i in range(group):
                    out = slice(i * block, (i + 1) * block)
                    packed[out, i * cg:(i + 1) * cg, ::fy, ::fx] = weights[out]
            else:
                packed[:, :, ::fy, ::fx] = weights
            replaced.add(inputs[1])
            inputs[1] = fresh(y + "__p7_weights")
            graph.initializer.append(numpy_helper.from_array(packed, inputs[1]))
        a.update(kernel_shape=[ny, nx], dilations=[ndy, ndx], group=new_group)
        if sample:
            # Freeze SAME_UPPER/LOWER at the original sampling phase before
            # changing the stride. A 1x1 max pool is a bit-exact decimator.
            top, bottom, left, right = pad_for_window(a, h, w, oh, ow, eh, ew, sy, sx)
            a.pop("auto_pad", None)
            a.update(strides=[2, 2], pads=[top, left, bottom, right])
        mid = fresh(y + "__p7_stride2") if sample else y
        graph.node.append(helper.make_node("Conv", inputs, [mid], name=node.name, **a))
        if sample:
            graph.node.append(helper.make_node("MaxPool", [mid], [y],
                                               kernel_shape=[1, 1], strides=[2, 2]))
        decisions.append(dict(output=y, dilation=[dy, dx], kernel=[ny, nx],
                              dense_groups=group if dense else 0,
                              decimate=sample, weight_ratio=ratio))
    if not decisions:
        return model, []
    live = {name for node in graph.node for name in node.input}
    live.update(x.name for x in (*graph.input, *graph.output))
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in replaced - live:
            del graph.initializer[i]
    checker.check_model(result)
    return shape_inference.infer_shapes(result, strict_mode=True, data_prop=True), decisions
