"""Replace static ONNX singleton-axis chains with verified NHWC4 aliases."""

from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from ...v1.frontend import input_name, shapes
from ...v1.geometry import attrs, logical_dims
from ...v1.pipeline import read_samples


def _view(node):
    return node.domain in ("", "ai.onnx") and node.op_type in ("Squeeze", "Unsqueeze")


def _axes(node, constants, opset):
    if opset < 13:
        return attrs(node).get("axes")
    if len(node.input) < 2 or not node.input[1]:
        return None
    axes = constants.get(node.input[1])
    if axes is None or axes.ndim != 1 or axes.dtype != np.int64 or not axes.size:
        raise ValueError(f"{node.op_type} requires a nonempty constant INT64 axes vector")
    return axes.tolist()


def _result(node, shape, axes, opset):
    insert = node.op_type == "Unsqueeze"
    if axes is None:
        if insert:
            raise ValueError("Unsqueeze requires axes")
        return tuple(d for d in shape if d != 1)
    rank = len(shape) + (len(axes) if insert else 0)
    if not axes or any(a < (-rank if opset >= 11 else 0) or a >= rank for a in axes):
        raise ValueError(f"{node.op_type} axes {axes} outside rank {rank}")
    selected = {a % rank for a in axes}
    if len(selected) != len(axes):
        raise ValueError(f"Repeated {node.op_type} axes {axes}")
    if insert:
        dims = iter(shape)
        return tuple(1 if i in selected else next(dims) for i in range(rank))
    if any(shape[i] != 1 for i in selected):
        raise ValueError(f"Squeeze axes {axes} include non-singletons in {shape}")
    return tuple(d for i, d in enumerate(shape) if i not in selected)


def rewrite_shapes(model):
    """Collapse private intermediate ranks, checking every externally consumed view."""
    try:
        onnx.checker.check_model(model)
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
        raise ValueError(f"Invalid ONNX shape graph: {exc}") from exc
    graph = model.graph
    opset = next((o.version for o in model.opset_import if not o.domain), 0)
    if opset < 5:
        raise ValueError("Shape aliases need ONNX opset 5 or later")
    sizes = shapes(model)
    # A rank-3/5 tensor may occur inside a view chain, never at an NPU boundary.
    visible = {v.name for v in graph.output}
    visible.update(x for n in graph.node if not _view(n) for x in n.input)
    axes_names = {n.input[1] for n in graph.node if _view(n) and len(n.input) > 1 and n.input[1]}
    if axes_names.intersection(v.name for v in graph.input):
        raise ValueError("Runtime or overridable axes are unsupported")
    constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer if t.name in axes_names}
    origins, nodes, removed = {}, [], set()
    for index, node in enumerate(graph.node):
        if not _view(node):
            if node.domain in ("", "ai.onnx") and node.op_type == "Constant" and node.output[0] in axes_names:
                values = attrs(node)
                if "value" in values:
                    constants[node.output[0]] = numpy_helper.to_array(values["value"])
                elif "value_ints" in values:
                    constants[node.output[0]] = np.asarray(values["value_ints"], dtype=np.int64)
            nodes.append(node)
            continue
        x, y = node.input[0], node.output[0]
        target = _result(node, sizes[x], _axes(node, constants, opset), opset)
        if target != sizes[y]:
            raise ValueError(f"{node.op_type} output {y!r} disagrees with inferred shape")
        origin = origins[y] = origins.get(x, x)
        if y not in visible:
            removed.add(y)
            continue
        source = sizes[origin]
        layout = logical_dims(source)
        if logical_dims(target) != layout or (source != target and layout[:2] != (1, 1)):
            raise ValueError(f"Shape alias would change NHWC4 layout: {source} -> {target}")
        name = f"__tn2_shape_{index}"
        while name in sizes:
            name += "_"
        graph.initializer.append(numpy_helper.from_array(np.asarray(target, dtype=np.int64), name))
        nodes.append(helper.make_node("Reshape", [origin, name], [y], name=node.name))

    removed.update(axes_names - visible)
    retained = [t for t in graph.initializer if t.name not in removed]
    info = [v for v in graph.value_info if v.name not in removed]
    del graph.initializer[:]
    graph.initializer.extend(retained)
    del graph.value_info[:]
    graph.value_info.extend(info)
    del graph.node[:]
    graph.node.extend(n for n in nodes if n.op_type != "Constant" or n.output[0] not in removed)
    onnx.checker.check_model(model)
    return model


def prepare_shapes(source: Path, destination: Path, validation: Path, samples: int):
    """Compare original and rewritten FP32 outputs before handing off to PTQ."""
    model = onnx.load(str(source), load_external_data=False)
    if not any(map(_view, model.graph.node)):
        return None
    onnx.external_data_helper.load_external_data_for_model(model, str(source.parent))
    original = dict(Counter(n.op_type for n in model.graph.node))
    rewritten = rewrite_shapes(model)
    name = input_name(rewritten)
    data = read_samples(validation, shapes(rewritten)[name])[:samples]
    onnx.save(rewritten, str(destination))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    before, after = (
        ort.InferenceSession(str(p), sess_options=options, providers=["CPUExecutionProvider"])
        for p in (source, destination)
    )
    for index, sample in enumerate(data):
        feed = {name: sample[None]}
        for a, b in zip(before.run(None, feed), after.run(None, feed), strict=True):
            if not np.array_equal(a, b):
                raise ValueError(f"Shape alias changed FP32 output at sample {index}")
    return original
