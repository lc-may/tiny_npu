"""Compile lowered tensor operations into a TinyNPU command package.

Validation and constant packing precede global memory placement. Only then
are D1..D5 addresses known and the final descriptor stream can be emitted.
"""

from . import abi
from .encoding import constant_record, hybrid_plan, pack_descriptor
from .memory import allocate, place_constants
from .validation import require, validate_cpu_step, validate_quant, validate_step


def _validate_and_pack_constants(steps, tensors, input_name, output_names, hybrid):
    """Validate all inputs and attach the originating command to step errors."""
    require(1 <= len(steps) <= abi.MAX_COMMANDS, f"Expected 1..{abi.MAX_COMMANDS} TinyNPU descriptors")
    require(
        input_name in tensors and steps[0]["x"] == input_name,
        "First descriptor must consume the single graph input",
    )
    require(output_names and all(name in tensors for name in output_names), "Graph output metadata missing")
    for name, tensor in tensors.items():
        validate_quant(tensor, name)
    records = []
    for i, step in enumerate(steps):
        try:
            device = step.get("device", "npu")
            if device == "npu":
                validate_step(step, tensors, hybrid=hybrid)
                logical_channels = abi.hwc(tensors[step["x"]])[2]
                records.append(constant_record(step, logical_channels))
            elif hybrid and device == "cpu":
                validate_cpu_step(step, tensors)
                records.append((b"", b""))
            else:
                raise ValueError(f"Unsupported device {device!r} in this plan")
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Command {i} ({step.get('y', '?')}): {exc}") from exc
    return records


def _tensor_info(tensor):
    return dict(
        bytes=abi.tensor_bytes(tensor),
        shape=list(tensor["shape"]),
        scale=float(tensor["scale"]),
        zero=int(tensor["zero"]),
    )


def _compile_ir(steps, tensors, input_name, output_names, *, hybrid):
    records = _validate_and_pack_constants(steps, tensors, input_name, output_names, hybrid)
    params, params2, constants = place_constants(steps, records)
    addresses, outputs = allocate(steps, tensors, input_name, output_names, bool(params2))

    packed = []
    schedule = []
    for i, (step, slots, pointers) in enumerate(zip(steps, addresses, constants)):
        packed.append(pack_descriptor(step, slots, pointers))
        src, rhs, dst = slots
        code = int(step["code"])
        op_names = abi.CPU_NAMES if step.get("device") == "cpu" else abi.OP_NAMES
        schedule.append(
            dict(
                index=i,
                code=code,
                op=op_names[code],
                x=src,
                y=dst,
                rhs=rhs,
                weights=pointers[0],
                qparams=pointers[1],
                input=step["x"],
                output=step["y"],
                rhs_tensor=step["rhs"],
                **_tensor_info(tensors[step["y"]]),
            )
        )

    package = dict(
        params=params,
        params2=params2,
        schedule=schedule,
        input_address=abi.A,
        input_bytes=abi.tensor_bytes(tensors[input_name]),
        outputs=[
            dict(name=name, address=outputs[name], **_tensor_info(tensors[name])) for name in output_names
        ],
    )
    if hybrid:
        package.update(hybrid_plan(steps, packed, schedule, uses_bank2=bool(params2)))
    else:
        package["commands"] = b"".join(packed)
    return package


def compile_ir(steps, tensors, input_name, output_names):
    """Emit the current v1 NPU command stream and its two contiguous parameter banks."""
    return _compile_ir(steps, tensors, input_name, output_names, hybrid=False)


def compile_hybrid_ir(steps, tensors, input_name, output_names):
    """Emit a TNHY plan using one tensor allocation across all CPU and NPU stages."""
    return _compile_ir(steps, tensors, input_name, output_names, hybrid=True)
