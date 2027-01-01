"""Serialize validated operations, constants and hybrid plans for TinyNPU v1."""

import numpy as np

from . import abi
from .abi import DESC, F_WINDOW, align4
from .validation import require, validate_weights


def _window_word(step):
    """D11[31:16]. D0 retains the vertical stride."""
    if not step["flags"] & F_WINDOW:
        return 0
    w = step["window"]
    return (
        (w["kw"] - 1)
        | ((w["kh"] - 1) << 4)
        | ((w["sx"] - 1) << 8)
        | ((w["dx"] - 1) << 9)
        | ((w["dy"] - 1) << 10)
    )


def _dot_length(step):
    """Count packed taps per output channel, omitting dilation holes."""
    code = step["code"]
    ci = step["cin"]
    if step["flags"] & F_WINDOW:
        kernel = step["window"]
        return kernel["kh"] * kernel["kw"] * (1 if code == abi.DW else ci)
    return {abi.CONV3: 27, abi.PW: ci, abi.DW: 9, abi.FC: ci, abi.DENSE3: 9 * ci, abi.DW5: 25}[code]


def constant_record(step, logical_channels):
    """Pack OC4 weights and qparams, or a single LUT/Softmax table."""
    code = int(step["code"])
    if code in abi.WEIGHTED:
        require(
            step["weights"] is not None and step["qparams"] is not None and step["table"] is None,
            "Weighted operator requires weights and qparams",
        )
        co, k = step["cout"], _dot_length(step)
        weights, params = validate_weights(step, k, logical_channels)
        padded_co = align4(co)
        packed_weights = np.zeros((padded_co, k), dtype=np.int8)
        packed_weights[:co] = weights
        packed_params = np.zeros((padded_co, 3), dtype="<i4")
        packed_params[:co] = params
        # OC4 group, inner K, output lane. Bias/mul/shift records stay OC-major.
        return packed_weights.reshape(-1, 4, k).transpose(0, 2, 1).tobytes(), packed_params.tobytes()
    require(step["weights"] is None and step["qparams"] is None, "Unexpected weights or quantization records")
    if code in (abi.LUT, abi.SOFTMAX):
        require(step["table"] is not None, "Lookup operation requires a table")
        data = bytes(step["table"])
        size = (4096 if step["scales"][0] == 16 else 256) if code == abi.LUT else 1024
        require(len(data) == size, f"Lookup table must contain exactly {size} bytes")
        if code == abi.SOFTMAX:
            values = np.frombuffer(data, dtype="<u4")
            require(
                values[0] == 1 << 20 and np.all(values <= 1 << 20) and np.all(values[1:] <= values[:-1]),
                "Softmax requires a monotone Q20 exponential table",
            )
        return data, b""
    require(step["table"] is None, "Unexpected lookup table")
    return b"", b""


def pack_descriptor(step, addresses, constants) -> bytes:
    """Encode a single 64-byte NPU descriptor or CPU stage record."""
    # CPU stage records use a bare opcode in D0.
    cmd = int(step["code"])
    if step.get("device", "npu") == "npu":
        cmd = abi.npu_header(cmd, int(step["stride"]), int(step["flags"]))
    return abi.DESC_FIELDS.pack(
        cmd,
        *addresses,
        *constants,
        *(int(step[k]) for k in ("hin", "win", "cin", "cout", "hout", "wout")),
        *map(int, step["pads"]),
        *(int(step[k]) for k in ("zx", "zm", "zr", "zy")),
        *map(int, step["clip"]),
        _window_word(step),
        *map(int, step["scales"]),
    )


def hybrid_plan(steps, packed, schedule, *, uses_bank2):
    """Group adjacent NPU operations, annotating the schedule with stage offsets.

    A TNHY plan starts with the header, then one record per stage, then all
    NPU descriptors. CPU instructions are already complete stage records.
    """
    descriptors = bytearray()
    stages = []
    stage_records = []
    for i, (step, record, entry) in enumerate(zip(steps, packed, schedule)):
        if step.get("device", "npu") == "cpu":
            stage = dict(
                index=len(stages),
                device="cpu",
                op=entry["op"],
                cpu_op=step["cpu_op"],
                fallback_reason=step["fallback_reason"],
                step_indices=[i],
            )
            stages.append(stage)
            stage_records.append(record)
            entry.update(
                device="cpu",
                stage_index=stage["index"],
                stage_offset=0,
                descriptor_index=None,
                fallback_reason=step["fallback_reason"],
                cpu_op=step["cpu_op"],
            )
            continue

        index = len(descriptors) // DESC.size
        if not stages or stages[-1]["device"] != "npu":
            stages.append(dict(index=len(stages), device="npu", first=index, count=0, step_indices=[]))
            stage_records.append(None)
        stage = stages[-1]
        entry.update(
            device="npu",
            stage_index=stage["index"],
            stage_offset=stage["count"],
            descriptor_index=index,
            fallback_reason=None,
        )
        stage["count"] += 1
        stage["step_indices"].append(i)
        descriptors.extend(record)

    # The stage count is now final. Each NPU record names a contiguous run.
    for stage in stages:
        if stage["device"] == "npu":
            stage_records[stage["index"]] = DESC.pack(0, stage["first"], stage["count"], *([0] * 13))
    npu_count = len(descriptors) // DESC.size
    desc_offset = DESC.size * (1 + len(stages))
    total_bytes = desc_offset + len(descriptors)
    require(
        total_bytes <= abi.SCRATCH - abi.LIST,
        f"Hybrid header, stages and NPU descriptors exceed 64 KiB ({total_bytes} bytes)",
    )
    header = DESC.pack(
        abi.HYBRID_MAGIC,
        abi.HYBRID_VERSION,
        len(stages),
        npu_count,
        desc_offset,
        total_bytes,
        int(uses_bank2),
        *([0] * 9),
    )
    return dict(
        commands=header + b"".join(stage_records) + descriptors,
        hybrid=True,
        stages=stages,
        stage_count=len(stages),
        npu_count=npu_count,
        cpu_count=len(steps) - npu_count,
    )
