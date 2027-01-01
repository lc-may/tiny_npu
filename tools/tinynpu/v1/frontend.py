"""Static FP32 ONNX input, inference-safe simplification and PTQ observations.

The compiler uses batch-one NCHW or NC inputs. Calibration arrays contain
already-preprocessed model inputs; image decoding and normalization are the
application's responsibility.
"""

import inspect
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference


def initializers(model):
    """Return dense ONNX constants, indexed by tensor name."""
    return {tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}


def _value_info(model):
    graph = model.graph
    return {item.name: item for item in (*graph.value_info, *graph.input, *graph.output)}


def _tensor_shape(info):
    if not info.type.HasField("tensor_type") or not info.type.tensor_type.HasField("shape"):
        raise ValueError(f"Tensor {info.name!r} has no inferred tensor shape")
    dimensions = info.type.tensor_type.shape.dim
    if any(not dim.HasField("dim_value") or dim.dim_value <= 0 for dim in dimensions):
        raise ValueError(f"Tensor {info.name!r} has a dynamic or empty dimension")
    return tuple(dim.dim_value for dim in dimensions)


def shapes(model):
    """Static ONNX tensor shapes, including initializer shapes."""
    result = {tensor.name: tuple(tensor.dims) for tensor in model.graph.initializer}
    values = _value_info(model)
    graph = model.graph
    live = {item.name for item in (*graph.input, *graph.output)}
    live.update(name for node in graph.node for name in (*node.input, *node.output) if name)
    for name in sorted(live - result.keys()):
        if name not in values:
            raise ValueError(f"No inferred shape for tensor {name!r}")
        result[name] = _tensor_shape(values[name])
    return result


def input_name(model):
    constant_names = {tensor.name for tensor in model.graph.initializer}
    inputs = [item for item in model.graph.input if item.name not in constant_names]
    if len(inputs) != 1:
        raise ValueError(f"Expected exactly one runtime input, found {len(inputs)}")
    info = inputs[0]
    if info.type.tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError("Only FP32 ONNX inputs are currently supported")
    shape = _tensor_shape(info)
    if len(shape) not in (2, 4) or shape[0] != 1:
        raise ValueError(f"Expected static batch-one NCHW or NC input, found {shape}")
    return info.name


def _replace_nodes(graph, nodes, obsolete=()):
    """Copy before replacing protobuf repeated fields backing the original nodes."""
    copies = []
    for node in nodes:
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        copies.append(copy)
    del graph.node[:]
    graph.node.extend(copies)
    retained = []
    for value in graph.value_info:
        if value.name not in obsolete:
            copy = onnx.ValueInfoProto()
            copy.CopyFrom(value)
            retained.append(copy)
    del graph.value_info[:]
    graph.value_info.extend(retained)


def _attributes(node):
    return {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}


def _fold_constants(model):
    """Move dense, literal Constant nodes to the static initializer store."""
    graph = model.graph
    nodes = []
    for node in graph.node:
        if node.op_type != "Constant" or node.domain not in ("", "ai.onnx"):
            nodes.append(node)
            continue
        attrs = _attributes(node)
        if "value" in attrs:
            value = numpy_helper.to_array(attrs["value"])
        elif "value_float" in attrs:
            value = np.asarray(attrs["value_float"], dtype=np.float32)
        elif "value_floats" in attrs:
            value = np.asarray(attrs["value_floats"], dtype=np.float32)
        elif "value_int" in attrs:
            value = np.asarray(attrs["value_int"], dtype=np.int64)
        elif "value_ints" in attrs:
            value = np.asarray(attrs["value_ints"], dtype=np.int64)
        else:
            # Sparse/string constants are left for the support checker to reject.
            nodes.append(node)
            continue
        if value.dtype.kind not in "fiub":
            nodes.append(node)
            continue
        graph.initializer.append(numpy_helper.from_array(value, node.output[0]))
    _replace_nodes(graph, nodes)


def _drop_identity(model):
    graph = model.graph
    outputs = {value.name for value in graph.output}
    aliases = {}
    nodes = []
    # Nodes are topologically ordered. Named graph outputs retain their original
    # Identity operation so the public ONNX tensor name stays unchanged.
    for node in graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = aliases.get(name, name)
        if node.op_type == "Identity" and node.domain in ("", "ai.onnx") and node.output[0] not in outputs:
            aliases[node.output[0]] = node.input[0]
        else:
            nodes.append(node)
    _replace_nodes(graph, nodes, aliases)


def _fold_batchnorm(model):
    """Fold inference Conv->BN with a private Conv output and static parameters."""
    graph = model.graph
    nodes = list(graph.node)
    constants = initializers(model)
    outputs = {value.name for value in graph.output}
    consumers = defaultdict(list)
    used_names = set(constants) | set(_value_info(model))
    for i, node in enumerate(nodes):
        for name in node.input:
            consumers[name].append(i)
        used_names.update(node.input)
        used_names.update(node.output)

    def add_initializer(name, array):
        candidate = name
        suffix = 0
        while candidate in used_names:
            suffix += 1
            candidate = f"{name}_{suffix}"
        used_names.add(candidate)
        graph.initializer.append(numpy_helper.from_array(array, candidate))
        return candidate

    removed = set()
    obsolete = set()
    replaced_constants = set()
    for conv in nodes:
        if conv.op_type != "Conv" or conv.domain not in ("", "ai.onnx"):
            continue
        name = conv.output[0]
        users = consumers[name]
        if len(users) != 1 or name in outputs:
            continue
        bn_index = users[0]
        bn = nodes[bn_index]
        if (
            bn.op_type != "BatchNormalization"
            or bn.domain not in ("", "ai.onnx")
            or len(bn.input) != 5
            or any(bn.output[1:])
            or bn.input[0] != name
        ):
            continue
        if len(conv.input) not in (2, 3):
            continue
        bias_name = conv.input[2] if len(conv.input) == 3 else ""
        param_names = [conv.input[1], *bn.input[1:]] + ([bias_name] if bias_name else [])
        if any(key not in constants for key in param_names):
            continue
        attrs = _attributes(bn)
        if attrs.get("training_mode", 0) or attrs.get("is_test", 1) != 1:
            continue
        weight = constants[conv.input[1]]
        gamma, beta, mean, variance = [constants[key] for key in bn.input[1:]]
        if weight.ndim != 4 or weight.dtype != np.float32:
            continue
        co = weight.shape[0]
        bias = constants[bias_name] if bias_name else np.zeros(co, dtype=np.float32)
        vectors = [gamma, beta, mean, variance, bias]
        if any(arr.shape != (co,) or arr.dtype != np.float32 for arr in vectors):
            continue
        epsilon = float(attrs.get("epsilon", 1e-5))
        if (
            not np.isfinite(epsilon)
            or epsilon < 0
            or not all(np.isfinite(value).all() for value in [weight, *vectors])
            or np.any(variance.astype(np.float64) + epsilon <= 0)
        ):
            raise ValueError(f"Invalid Conv/BatchNormalization parameters for {name!r}")
        factor = gamma.astype(np.float64) / np.sqrt(variance.astype(np.float64) + epsilon)
        folded_weight = (weight.astype(np.float64) * factor[:, None, None, None]).astype(np.float32)
        folded_bias = ((bias.astype(np.float64) - mean) * factor + beta).astype(np.float32)
        if not np.isfinite(folded_weight).all() or not np.isfinite(folded_bias).all():
            raise ValueError(f"BatchNormalization folding overflow for {name!r}")

        conv.input[1] = add_initializer(name + "_bn_weight", folded_weight)
        new_bias = add_initializer(name + "_bn_bias", folded_bias)
        if len(conv.input) == 3:
            conv.input[2] = new_bias
        else:
            conv.input.append(new_bias)
        conv.output[0] = bn.output[0]
        removed.add(bn_index)
        obsolete.add(name)
        replaced_constants.update(param_names)

    _replace_nodes(graph, (n for i, n in enumerate(nodes) if i not in removed), obsolete)

    # Removed constants may also be shared by unrelated nodes or exposed as
    # graph inputs/outputs. Preserve those. A static graph has no subgraph captures.
    if replaced_constants:
        used = {value.name for value in (*graph.input, *graph.output)}
        used.update(key for node in graph.node for key in node.input)
        keep = []
        for tensor in graph.initializer:
            if tensor.name not in replaced_constants or tensor.name in used:
                clone = TensorProto()
                clone.CopyFrom(tensor)
                keep.append(clone)
        del graph.initializer[:]
        graph.initializer.extend(keep)


def load_model(path):
    """Load, simplify and infer a well-formed, static FP32 model."""
    return prepare_model(onnx.load(str(path), load_external_data=True))


def prepare_model(model):
    """Normalize an owned ONNX graph in place, then infer and check static shapes."""
    onnx.checker.check_model(model)
    if model.ir_version < 4:
        raise ValueError("ONNX IR version 4 or newer is required")
    if model.graph.sparse_initializer or any(
        attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
        for node in model.graph.node
        for attr in node.attribute
    ):
        raise ValueError("Sparse initializers and control-flow subgraphs are unsupported")
    # Freeze initializers even for older exports that exposed them as overridable
    # inputs. The deployment ABI accepts activation data only.
    constants = {tensor.name for tensor in model.graph.initializer}
    inputs = []
    for value in model.graph.input:
        if value.name not in constants:
            copy = onnx.ValueInfoProto()
            copy.CopyFrom(value)
            inputs.append(copy)
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    input_name(model)
    _fold_constants(model)
    _drop_identity(model)
    _fold_batchnorm(model)
    _drop_identity(model)
    model = shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    onnx.checker.check_model(model)
    shapes(model)
    constants = {tensor.name for tensor in model.graph.initializer}
    for value in model.graph.output:
        if value.type.tensor_type.elem_type != TensorProto.FLOAT or value.name in constants:
            raise ValueError(f"Output {value.name!r} must be a runtime FP32 tensor")
    return model


def _runtime(model):
    """Expose floating graph intermediates as outputs of an ORT evaluation copy."""
    evaluation = onnx.ModelProto()
    evaluation.CopyFrom(model)
    known = _value_info(evaluation)
    constants = {tensor.name for tensor in evaluation.graph.initializer}
    exposed = {value.name for value in evaluation.graph.output}
    for node in evaluation.graph.node:
        for name in node.output:
            if not name or name in exposed or name in constants or name not in known:
                continue
            value = known[name]
            if value.type.tensor_type.elem_type == TensorProto.FLOAT:
                evaluation.graph.output.append(value)
                exposed.add(name)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        evaluation.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return session, [value.name for value in evaluation.graph.output]


def _sample_batch(sample, shape):
    sample = np.asarray(sample)
    if sample.shape == shape[1:]:
        sample = sample[None]
    if sample.shape != shape or sample.dtype.kind != "f":
        raise ValueError(f"Expected a floating sample of shape {shape}, found {sample.shape}/{sample.dtype}")
    sample = sample.astype(np.float32, copy=False)
    if not np.isfinite(sample).all():
        raise ValueError("Model input contains nonfinite values")
    return sample


def _run(session, names, name, sample):
    values = session.run(names, {name: sample})
    result = {name: sample}
    for tensor_name, value in zip(names, values):
        if not isinstance(value, np.ndarray) or value.dtype.kind != "f":
            raise ValueError(f"Non-floating model activation {tensor_name!r}")
        if value.size == 0 or not np.isfinite(value).all():
            raise ValueError(f"Activation {tensor_name!r} has empty or nonfinite values")
        result[tensor_name] = value
    return result


class ActivationObserver:
    """Reuse one optimized-graph session for calibration and validation samples."""

    def __init__(self, model):
        self.name = input_name(model)
        self.shapes = shapes(model)
        self.input_shape = self.shapes[self.name]
        self.session, self.outputs = _runtime(model)

    def infer(self, sample):
        batch = _sample_batch(sample, self.input_shape)
        return _run(self.session, self.outputs, self.name, batch)

    def calibrate(self, samples):
        """Collect the range of every floating activation over representative data."""
        shape = self.input_shape
        samples = np.asarray(samples)
        if (
            samples.ndim != len(shape)
            or samples.shape[1:] != shape[1:]
            or len(samples) < 1
            or samples.dtype.kind != "f"
        ):
            raise ValueError(
                f"Calibration data must be a nonempty float array [N,{','.join(map(str, shape[1:]))}]"
            )
        ranges = {}
        for sample in samples:
            for key, array in self.infer(sample).items():
                low, high = float(array.min()), float(array.max())
                if key in ranges:
                    prev_low, prev_high = ranges[key]
                    low, high = min(low, prev_low), max(high, prev_high)
                ranges[key] = (low, high)
        return ranges


def infer_values(model, sample):
    """Evaluate one sample. Use ActivationObserver to evaluate a batch of samples."""
    return ActivationObserver(model).infer(sample)


def calibrate(model, samples):
    """Collect activation ranges without retaining the inference session."""
    return ActivationObserver(model).calibrate(samples)


def export_torch(model, example, path):
    """Export a trusted nn.Module or TorchScript module to static ONNX opset 17.

    A raw state_dict requires its Python model definition and is not a complete
    model. TorchScript files must be from a trusted source.
    """
    import torch

    if isinstance(model, (str, Path)):
        model = torch.jit.load(str(model), map_location="cpu")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Pass a PyTorch nn.Module or a trusted TorchScript file")
    if not isinstance(example, torch.Tensor):
        example = torch.as_tensor(example)
    if example.dtype != torch.float32 or example.ndim not in (2, 4) or example.shape[0] != 1:
        raise ValueError("PyTorch export example must be a batch-one FP32 NCHW or NC tensor")
    if not torch.isfinite(example).all().item():
        raise ValueError("PyTorch export example contains nonfinite values")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    options = dict(opset_version=17, input_names=["input"], do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        options["dynamo"] = False  # export the TorchScript/nn.Module statically
    training = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            torch.onnx.export(model, example, str(target), **options)
    finally:
        for module, state in training:
            module.training = state
    return target
