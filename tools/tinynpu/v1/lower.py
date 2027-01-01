"""Lower calibrated ONNX graphs to the TinyNPU v1 intermediate representation.

A node normally emits NPU steps. In a hybrid plan a registered operator may
retry on the CPU if its NPU implementation cannot represent the input.
"""

from . import convolution, elementwise, tensor_ops
from .cpu_fallback import CPU_FALLBACKS
from .lowering_context import LoweringContext
from .optimizations.residual_fusion import schedule_residuals
from .validation import validate_cpu_step, validate_step

# Each handler receives (context, node, output_name). Split has multiple outputs.
_HANDLERS = {
    "Conv": convolution.conv,
    "Gemm": convolution.fc,
    "MatMul": convolution.fc,
    **dict.fromkeys(("Add", "Sub", "Mul", "Div", "Min", "Max"), elementwise.binary),
    **dict.fromkeys(
        ("Relu", "Clip", "Sigmoid", "Tanh", "HardSigmoid", "HardSwish", "LeakyRelu", "Abs", "Neg"),
        elementwise.unary,
    ),
    "Softmax": elementwise.softmax,
    **dict.fromkeys(("GlobalAveragePool", "ReduceMean", "AveragePool", "MaxPool"), tensor_ops.pool),
    **dict.fromkeys(("Identity", "Reshape", "Flatten"), tensor_ops.alias),
    "Concat": tensor_ops.concat,
    "Slice": tensor_ops.channel_slice,
    "Resize": tensor_ops.resize,
}

_NODE_ERRORS = (ValueError, KeyError, IndexError, TypeError, FloatingPointError, OverflowError)


def _emit_npu(ctx: LoweringContext, node):
    if node.domain not in ("", "ai.onnx"):
        raise ValueError(f"Unsupported operator domain {node.domain}")
    if node.op_type == "Constant":
        if len(node.output) != 1 or node.output[0] not in ctx.constants:
            raise ValueError("Constant node must be folded into an initializer")
        return
    if node.op_type == "Split":
        tensor_ops.channel_split(ctx, node)
        return
    if not node.output or not node.output[0] or any(node.output[1:]):
        raise ValueError("Only single-output operators supported")

    handler = _HANDLERS.get(node.op_type)
    if handler is None:
        if ctx.hybrid and node.op_type in CPU_FALLBACKS:
            raise ValueError(f"No TinyNPU opcode for {node.op_type}")
        raise ValueError("Unsupported operator; no silent CPU fallback")
    handler(ctx, node, node.output[0])


def _emit_hybrid(ctx: LoweringContext, node):
    """Retry only registered single-output operators after an NPU capability error."""
    first = len(ctx.steps)
    fallback = CPU_FALLBACKS.get(node.op_type)
    if node.domain not in ("", "ai.onnx") or not node.output or not node.output[0] or any(node.output[1:]):
        fallback = None
    if fallback:
        # An NPU handler may add tensors, aliases or a fused consumer before
        # validation fails. Existing entries and prior steps are immutable here.
        snapshot = ctx.tensors.copy(), ctx.alias.copy(), ctx.skip.copy(), ctx.serial
    try:
        _emit_npu(ctx, node)
        for step in ctx.steps[first:]:
            validate_step(step, ctx.tensors, hybrid=True)
    except ValueError as npu_error:
        if not fallback:
            raise
        ctx.tensors, ctx.alias, ctx.skip, ctx.serial = snapshot
        del ctx.steps[first:]
        try:
            fallback(ctx, node, node.output[0], str(npu_error))
            for step in ctx.steps[first:]:
                validate_cpu_step(step, ctx.tensors)
        except _NODE_ERRORS as cpu_error:
            raise ValueError(f"NPU: {npu_error}; CPU: {cpu_error}") from cpu_error


def lower(model, ranges, *, fuse_residuals=True, hybrid=False):
    """Return ordered steps, tensor metadata, runtime input and resolved output names."""
    ctx = LoweringContext(model, ranges, hybrid=hybrid)
    emit = _emit_hybrid if hybrid else _emit_npu
    for index, node in enumerate(ctx.nodes):
        if index in ctx.skip:
            continue
        try:
            emit(ctx, node)
        except _NODE_ERRORS as exc:
            name = node.name or f"node {index}"
            raise ValueError(f"{name} ({node.op_type}): {exc}") from exc

    if not ctx.steps:
        raise ValueError("Model does not contain executable TinyNPU instructions")
    outputs = [ctx.physical(name) for name in ctx.outputs]
    if fuse_residuals:
        ctx.steps = schedule_residuals(ctx.steps, ctx.tensors, outputs)
    if ctx.steps[0]["x"] != ctx.input:
        raise ValueError("Initial TinyNPU instruction must consume the runtime input")
    return ctx.steps, ctx.tensors, ctx.input, outputs
