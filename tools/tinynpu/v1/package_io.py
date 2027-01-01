"""Write TinyNPU firmware inputs, board transfer plans and reproducible build metadata."""

from __future__ import annotations

import csv
import hashlib
import json
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx

from . import __version__
from .abi import (
    ABI_ID,
    BASE,
    EW,
    F_ADD,
    F_RELU,
    F_VIEW,
    F_WINDOW,
    HYBRID_VERSION,
    LIST,
    PARAM2,
    SOFTMAX,
    TARGET,
    A,
)

BOARD_INPUT_LIMIT = 224 * 224 * 4


@dataclass
class CompiledProgram:
    """Keep logical calibration tensors separate from the packed wire representation."""

    steps: list[dict]
    tensors: dict
    input_name: str
    package: dict
    hybrid: bool
    layout: dict | None = None

    @property
    def suffix(self) -> str:
        return ".hybrid" if self.hybrid else ".cmd"

    @property
    def input_info(self) -> dict:
        return self.tensors[self.input_name]

    @property
    def outputs(self) -> list[dict]:
        return self.package["outputs"]


def packet(path: Path, address: int) -> dict:
    raw = path.read_bytes()
    return {"file": path.name, "offset": address - BASE, "length": len(raw), "crc": zlib.crc32(raw)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_file(path: Path, data) -> None:
    def encode(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"unsupported JSON value {type(value).__name__}")

    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=encode) + "\n", encoding="utf-8")


def write_schedule(path: Path, schedule: list[dict]) -> None:
    fields = list(dict.fromkeys(key for entry in schedule for key in entry))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(schedule)


def instruction_quantization(steps: list[dict]) -> list[dict]:
    records = []
    for index, step in enumerate(steps):
        record = {
            key: step[key]
            for key in (
                "code",
                "x",
                "y",
                "rhs",
                "stride",
                "pads",
                "flags",
                "zx",
                "zm",
                "zr",
                "zy",
                "clip",
                "scales",
            )
        }
        record["index"] = index
        if step["flags"] & F_WINDOW:
            record["window"] = step["window"]
        if "view_offset" in step:
            record["view_offset"] = step["view_offset"]
        record["device"] = step.get("device", "npu")
        if record["device"] == "cpu":
            record["cpu_op"] = step["cpu_op"]
            record["fallback_reason"] = step["fallback_reason"]
        if step["qparams"] is not None:
            record["qparams_bias_mul_shift"] = step["qparams"]
        if step.get("weight_scales") is not None:
            record["weight_scales"] = step["weight_scales"]
        if step.get("fused_intermediate") is not None:
            record["fused_intermediate"] = step["fused_intermediate"]
            record["mid_scale"] = step["mid_scale"]
        if step["table"] is not None:
            dtype = "<u4" if step["code"] == SOFTMAX else np.int8
            record["lookup_table"] = np.frombuffer(step["table"], dtype=dtype)
        records.append(record)
    return records


def write_program(stage: Path, program: CompiledProgram, model, ranges: dict, calibration_count: int):
    """Write the commands, both parameter banks and their source-level annotations."""
    package = program.package
    onnx.save(model, str(stage / "optimized.onnx"))
    (stage / ("model" + program.suffix)).write_bytes(package["commands"])
    (stage / "model.params").write_bytes(package["params"])
    (stage / "model.params2").write_bytes(package["params2"])
    write_schedule(stage / "schedule.csv", package["schedule"])
    json_file(stage / "quantization.json", program.tensors)
    json_file(stage / "instruction_quantization.json", instruction_quantization(program.steps))
    if program.hybrid:
        json_file(stage / "execution_plan.json", {"format": "TNHY-v1", "stages": package["stages"]})
    json_file(stage / "calibration.json", {"samples": calibration_count, "ranges": ranges})


def write_case(stage: Path, program: CompiledProgram, stem: str, image: bytes) -> dict:
    """Prepare the inputs shared by the scalar runner, RTL driver and UART loader."""
    package = program.package
    cmd = stage / (stem + program.suffix)
    cmd.write_bytes(package["commands"])
    cmd.with_suffix(program.suffix + ".params").write_bytes(package["params"])
    if package["params2"]:
        cmd.with_suffix(program.suffix + ".params2").write_bytes(package["params2"])
    input_path = cmd.with_suffix(program.suffix + ".rgbx")
    input_path.write_bytes(image)
    case = {
        "name": stem,
        "count": len(program.steps),
        "cmd": packet(cmd, LIST),
        "image": packet(input_path, package["input_address"]),
        "heads": [{"address": h["address"], "bytes": h["bytes"], "stride": 1} for h in program.outputs],
    }
    if program.hybrid:
        for key in ("stage_count", "npu_count", "cpu_count"):
            case[key] = package[key]
        case["hybrid"] = True
    return case


def write_board_plan(stage: Path, program: CompiledProgram, name: str, cases: list[dict]) -> str | None:
    """Only publish plans that fit the input buffer of the SDK board loader."""
    if any(c["image"]["offset"] != A - BASE or c["image"]["length"] > BOARD_INPUT_LIMIT for c in cases):
        return None
    plan = {"model": name, "cases": cases, "target": TARGET}
    for key, address in (("params", BASE), ("params2", PARAM2)):
        if program.package[key]:
            plan[key] = packet(stage / ("model." + key), address)
    json_file(stage / "plan.json", plan)
    return "plan.json"


def write_manifest(
    stage: Path,
    program: CompiledProgram,
    *,
    model_path: Path,
    calibration_path: Path,
    validation_path: Path | None,
    original_ops: dict,
    model,
    cases: list[dict],
    fuse_residuals: bool,
    rewrites: list[dict],
    max_weight_expansion: float | None,
) -> dict:
    """Finalize the package after every reference check has passed."""
    package = program.package
    steps = program.steps
    plan = write_board_plan(stage, program, model_path.stem, cases)
    input_info = {
        "name": program.input_name,
        **program.input_info,
        "address": package["input_address"],
        "bytes": package["input_bytes"],
    }
    if program.layout:
        input_info["layout"] = program.layout
    manifest = {
        "compiler_version": __version__,
        "target": TARGET,
        "abi": ABI_ID,
        "format": "hybrid_v1" if program.hybrid else "npu_v1",
        "fuse_residuals": fuse_residuals,
        "onnx_sha256": sha256(model_path),
        "optimized_onnx_sha256": sha256(stage / "optimized.onnx"),
        "calibration_sha256": sha256(calibration_path),
        "validation_sha256": sha256(validation_path) if validation_path else None,
        "original_operators": original_ops,
        "optimized_operators": dict(Counter(node.op_type for node in model.graph.node)),
        "lowered_operators": dict(Counter(entry["op"] for entry in package["schedule"])),
        "fused_clipping_commands": sum(bool(s["flags"] & F_RELU) for s in steps),
        "fused_residual_commands": sum(bool(s["flags"] & F_ADD) for s in steps),
        "input": input_info,
        "outputs": program.outputs,
        "command_count": len(steps),
        "parameter_bytes": len(package["params"]),
        "parameter2_bytes": len(package["params2"]),
        "samples": [case["name"] for case in cases],
        "board_plan": plan,
    }
    if program.hybrid:
        manifest.update(
            stage_count=package["stage_count"],
            npu_count=package["npu_count"],
            cpu_count=package["cpu_count"],
            hybrid_plan_bytes=len(package["commands"]),
            hybrid_abi_version=HYBRID_VERSION,
        )
    else:
        manifest.update(
            parameterized_window_commands=sum(bool(s["flags"] & F_WINDOW) for s in steps),
            window_rewrites=rewrites,
            max_weight_expansion=max_weight_expansion,
            view_optimizations=package.get("view_optimizations", {}),
            view_commands=sum(bool(s["flags"] & F_VIEW) for s in steps),
            ew_commands=sum(s["code"] == EW for s in steps),
        )
    # The private staging directory contains only final artifacts at this point.
    manifest["artifact_sha256"] = {
        path.name: sha256(path) for path in sorted(stage.iterdir()) if path.is_file()
    }
    json_file(stage / "manifest.json", manifest)
    return manifest
