"""Build a verified TinyNPU package, including the board loader's test plan."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import tempfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from . import __version__
from .backend import compile_ir, compile_hybrid_ir, F_RELU, F_ADD, F_WINDOW
from .frontend import calibrate, infer_values, load_model, shapes
from .lower import lower, quantize_activation


ROOT = Path(__file__).resolve().parents[2]
BASE = 0x30000000
PARAM2 = 0x30630000
LIST = 0x30750000
SDRAM_SIZE = 0x800000
BOARD_INPUT_LIMIT = 224 * 224 * 4
TARGET = "p2_full_pipe"
WINDOW_TARGET = "p2_p2"
STREAM_TARGET = "p2_p3"
DENSE_TARGET = "p2_p4"
P6_TARGET = "p2_p6"
P7_TARGET = "p2_p7"  # Software profile. Both the RTL and the loader use P6.
RTL_BUILDS = {TARGET: "full_pipe", WINDOW_TARGET: "p2", STREAM_TARGET: "p3", DENSE_TARGET: "p4",
              P6_TARGET: "p6", P7_TARGET: "p6"}


def read_samples(path: Path, expected_shape: tuple[int, ...]) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.dtype != np.float32:
        raise ValueError(f"{path}: expected a float32 .npy array")
    if data.ndim != len(expected_shape) or tuple(data.shape[1:]) != expected_shape[1:] or not len(data):
        raise ValueError(f"{path}: expected [N, {', '.join(map(str, expected_shape[1:]))}], got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: samples contain NaN or infinity")
    return data


def quantize_input(sample: np.ndarray, scale: float, zero: int, *, layout=None) -> bytes:
    values = quantize_activation(sample, scale, zero)
    if layout is not None:
        from .p7_input import pack_mono
        if layout["format"] != "mono2x2" or values.shape != (1, 1, layout["height"], layout["width"]):
            raise ValueError("Input does not match mono2x2 metadata")
        return pack_mono(values.tobytes(), layout, zero)
    if values.ndim == 4:
        values = values.transpose(0, 2, 3, 1)
    channels = values.shape[-1]
    padded_shape = (*values.shape[:-1], (channels + 3) // 4 * 4)
    padded = np.full(padded_shape, zero, dtype=np.int8)
    padded[..., :channels] = values
    return padded.tobytes()


def decode_tensor(raw: bytes, shape: tuple[int, ...], scale: float, zero: int) -> np.ndarray:
    channels = shape[1]
    padded_channels = (channels + 3) // 4 * 4
    values = np.frombuffer(raw, dtype=np.int8)
    if len(shape) == 4:
        values = values.reshape(1, shape[2], shape[3], padded_channels)[..., :channels]
        values = values.transpose(0, 3, 1, 2)
    else:
        values = values.reshape(1, padded_channels)[:, :channels]
    return (values.astype(np.float64) - zero) * scale


def packet(path: Path, address: int) -> dict:
    raw = path.read_bytes()
    return {"file": path.name, "offset": address - BASE,
            "length": len(raw), "crc": zlib.crc32(raw)}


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


def metrics(actual: np.ndarray, expected: np.ndarray) -> dict:
    actual = actual.astype(np.float64).ravel()
    expected = expected.astype(np.float64).ravel()
    if actual.size != expected.size:
        raise ValueError("dequantized tensor and FP32 reference have different element counts")
    difference = actual - expected
    norm = np.linalg.norm(actual) * np.linalg.norm(expected)
    return {"elements": int(actual.size), "mae": float(np.abs(difference).mean()),
            "rmse": float(np.sqrt(np.mean(difference ** 2))),
            "max_abs": float(np.abs(difference).max()),
            "cosine": float(np.clip(np.dot(actual, expected) / norm, -1, 1)) if norm else None}


def build_reference(path: Path, compiler: str, window_fast: bool = False, stream_ops: bool = False,
                    dense_rows: bool = False, *, p6: bool = False) -> None:
    subprocess.run([compiler, "-std=c11", "-O2", "-UNDEBUG",
                    *(["-DTN_WINDOW_FAST"] if window_fast else []),
                    *(["-DTN_STREAM_OPS"] if stream_ops else []),
                    *(["-DTN_DENSE_ROWS"] if dense_rows else []),
                    *(["-DTN_P6"] if p6 else []),
                    "-iquote", str(ROOT / "sdk/include"),
                    str(Path(__file__).with_name("reference_runner.c")),
                    str(Path(__file__).with_name("tn_model.c")),
                    str(ROOT / "sdk/bsp/tiny_npu_hybrid.c"), "-lm", "-o", str(path)],
                   check=True)


def run_reference(executable: Path, folder: Path, stem: str, params2_path: Path, suffix: str) -> bytes:
    result = subprocess.run([str(executable), str(folder / f"{stem}{suffix}"),
                             str(folder / f"{stem}{suffix}.params"), str(params2_path),
                             str(folder / f"{stem}{suffix}.rgbx"),
                             str(folder / f"{stem}.reference.tensors")],
                            check=True, stdout=subprocess.PIPE)
    if len(result.stdout) != SDRAM_SIZE:
        raise ValueError("integer reference returned an invalid SDRAM image")
    return result.stdout


def write_schedule(path: Path, schedule: list[dict]) -> None:
    fields = list(dict.fromkeys(key for entry in schedule for key in entry))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(schedule)


def instruction_quantization(steps: list[dict]) -> list[dict]:
    records = []
    for index, step in enumerate(steps):
        record = {key: step[key] for key in ("code", "x", "y", "rhs", "stride", "pads", "flags",
                                              "zx", "zm", "zr", "zy", "clip", "scales")}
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
            dtype = "<u4" if step["code"] == 20 else np.int8
            record["lookup_table"] = np.frombuffer(step["table"], dtype=dtype)
        records.append(record)
    return records


def compile_model(model_path: Path, calibration_path: Path, output: Path,
                  validation_path: Path | None = None, labels_path: Path | None = None,
                  samples: int = 3, compiler: str = "cc", max_error: float | None = None,
                  *, fuse_residuals: bool = True, hybrid: bool = False, target: str = TARGET,
                  max_weight_expansion: float | None = None) -> dict:
    """Compile one static FP32 graph and create CPU-reference test cases."""
    if target not in RTL_BUILDS:
        raise ValueError(f"unsupported target {target}")
    p7 = target == P7_TARGET
    p6 = target == P6_TARGET or p7
    if max_weight_expansion is not None and not p7:
        raise ValueError("--max-weight-expansion requires --target p2_p7")
    if hybrid and p6:
        raise ValueError("P6 only supports pure NPU packages, remove --hybrid")
    if samples < 1:
        raise ValueError("--samples must be positive")
    if max_error is not None and (not np.isfinite(max_error) or max_error < 0):
        raise ValueError("--max-error must be a finite nonnegative number")
    if labels_path is not None and validation_path is None:
        raise ValueError("--labels requires separate --validation data")
    output = output.resolve()
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    original = onnx.load(str(model_path))
    model = load_model(model_path)
    if p7:
        from .p7_windows import rewrite_windows
        if max_weight_expansion is None:
            max_weight_expansion = 6.0
        model, rewrites = rewrite_windows(model, max_expansion=max_weight_expansion)
    input_name = next(item.name for item in model.graph.input
                      if item.name not in {init.name for init in model.graph.initializer})
    input_shape = shapes(model)[input_name]
    calibration = read_samples(calibration_path, input_shape)
    validation = read_samples(validation_path, input_shape) if validation_path else calibration
    labels = None
    if labels_path:
        labels = np.load(labels_path, allow_pickle=False)
        if not isinstance(labels, np.ndarray) or labels.shape != (len(validation),) or labels.dtype.kind not in "iu":
            raise ValueError("labels must be an integer .npy vector matching validation samples")

    ranges = calibrate(model, calibration)
    steps, tensors, input_name, output_names = lower(
        model, ranges, fuse_residuals=fuse_residuals, hybrid=hybrid, window_fast=target != TARGET,
        p6=p6, p7=p7)
    wire, layout = tensors, None
    if p7:
        from .p7_input import fold_mono_input
        steps, wire, layout = fold_mono_input(steps, tensors, input_name, output_names)
    package = (compile_hybrid_ir(steps, tensors, input_name, output_names) if hybrid else
               compile_ir(steps, wire, input_name, output_names, p6=p6, p7=p7))
    if p7:
        from .p7_view import optimize_views
        steps, package = optimize_views(steps, package)
    suffix = ".hybrid" if hybrid else ".cmd"
    input_info = tensors[input_name]
    graph_outputs = [value.name for value in model.graph.output]
    if len(graph_outputs) != len(package["outputs"]):
        raise ValueError("lowering did not preserve the graph output count")
    for name, desc in zip(graph_outputs, package["outputs"]):
        desc["onnx_name"] = name
        desc["onnx_shape"] = shapes(model)[name]
    if labels is not None and (len(graph_outputs) != 1 or len(shapes(model)[graph_outputs[0]]) != 2):
        raise ValueError("labels require one [1, classes] classifier output")

    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage output files on the same filesystem and publish only a complete package.
    with tempfile.TemporaryDirectory(prefix="tinynpu-", dir=output.parent) as stage_name:
        stage = Path(stage_name)
        onnx.save(model, str(stage / "optimized.onnx"))
        (stage / ("model" + suffix)).write_bytes(package["commands"])
        (stage / "model.params").write_bytes(package["params"])
        (stage / "model.params2").write_bytes(package["params2"])
        write_schedule(stage / "schedule.csv", package["schedule"])
        json_file(stage / "quantization.json", tensors)
        json_file(stage / "instruction_quantization.json", instruction_quantization(steps))
        if hybrid:
            json_file(stage / "execution_plan.json", {"format": "TNHY-v1", "stages": package["stages"]})
        json_file(stage / "calibration.json", {"samples": len(calibration), "ranges": ranges})

        # Compare rewrites with identical ORT kernels on both sides. The
        # default NCHWc transform can change long dot-product rounding even
        # for a graph with no rewrites. Match frontend._runtime for P7.
        options = None
        if p7:
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            options.intra_op_num_threads = 1
        raw_session = ort.InferenceSession(str(model_path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        raw_input = raw_session.get_inputs()[0].name
        raw_outputs = [value.name for value in raw_session.get_outputs()]
        optimization_error = 0.0
        cases, reports, sample_names = [], [], []
        board_compatible = True
        heads = [{"address": desc["address"], "bytes": desc["bytes"], "stride": 1}
                 for desc in package["outputs"]]
        count = len(steps)

        with tempfile.TemporaryDirectory(prefix="tn-ref-") as ref_dir:
            reference = Path(ref_dir) / "reference_runner"
            build_reference(reference, compiler, target != TARGET, target == STREAM_TARGET,
                            target == DENSE_TARGET, p6=p6)
            for index in range(min(samples, len(validation))):
                sample = validation[index:index + 1]
                stem = f"sample_{index:04d}"
                sample_names.append(stem)
                optimized_values = infer_values(model, sample)
                original_values = raw_session.run(raw_outputs, {raw_input: sample})
                for name, expected in zip(graph_outputs, original_values):
                    actual = optimized_values[name]
                    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
                        raise ValueError(f"graph optimization changed FP32 output {name!r} on sample {index}")
                    optimization_error = max(optimization_error, float(np.max(np.abs(actual - expected))))

                for extension, content in ((suffix, package["commands"]), (suffix + ".params", package["params"]),
                                        (suffix + ".rgbx", quantize_input(sample, input_info["scale"], input_info["zero"], layout=layout))):
                    (stage / (stem + extension)).write_bytes(content)
                if package["params2"]:
                    (stage / (stem + suffix + ".params2")).write_bytes(package["params2"])
                memory = run_reference(reference, stage, stem, stage / "model.params2", suffix)
                trace = (stage / f"{stem}.reference.tensors").read_bytes()
                cursor, layer_reports = 0, []
                for step in steps:
                    size = step["hout"] * step["wout"] * ((step["cout"] + 3) // 4 * 4)
                    # The reference and RTL dump the entire parent after a
                    # VIEW write. Compare only the just-written channel slice.
                    if step["flags"] & (1 << 11):
                        size = step["hout"] * step["wout"] * step["scales"][1]
                    raw = trace[cursor:cursor + size]
                    cursor += size
                    if step["flags"] & (1 << 11):
                        offset = step["view_offset"]
                        parent = np.frombuffer(raw, dtype=np.int8).reshape(-1, step["scales"][1])
                        raw = parent[:, offset:offset + step["cout"]].tobytes()
                    name = step["y"]
                    if name in optimized_values:
                        tensor = tensors[name]
                        actual = decode_tensor(raw, tuple(tensor["shape"]), tensor["scale"], tensor["zero"])
                        layer_reports.append({"tensor": name, **metrics(actual, optimized_values[name])})
                if cursor != len(trace):
                    raise ValueError("reference output trace does not match compiled schedule")

                gold, output_reports = bytearray(), []
                for graph_name, desc in zip(graph_outputs, package["outputs"]):
                    offset = desc["address"] - BASE
                    raw = memory[offset:offset + desc["bytes"]]
                    gold.extend(raw)
                    actual = decode_tensor(raw, tuple(desc["shape"]), desc["scale"], desc["zero"])
                    expected = optimized_values[graph_name]
                    stats = {"tensor": graph_name, **metrics(actual, expected)}
                    if max_error is not None and stats["max_abs"] > max_error:
                        raise ValueError(f"{graph_name}: max_abs {stats['max_abs']} exceeds --max-error {max_error}")
                    if expected.ndim == 2:
                        stats.update(fp32_top1=int(expected.argmax()), int8_top1=int(actual.argmax()))
                        if labels is not None:
                            label = int(labels[index])
                            if not 0 <= label < expected.shape[1]:
                                raise ValueError(f"sample {index}: label {label} is outside the class range")
                            stats["label"] = label
                    output_reports.append(stats)
                (stage / (stem + ".gold")).write_bytes(gold)
                reports.append({"sample": stem, "outputs": output_reports, "layers": layer_reports})
                image = packet(stage / (stem + suffix + ".rgbx"), package["input_address"])
                board_compatible &= image["offset"] == 0x390000 and image["length"] <= BOARD_INPUT_LIMIT
                case = {"name": stem, "count": count, "cmd": packet(stage / (stem + suffix), LIST),
                        "image": image, "heads": heads}
                if hybrid:
                    case.update(hybrid=True, stage_count=package["stage_count"],
                                npu_count=package["npu_count"], cpu_count=package["cpu_count"])
                cases.append(case)

        plan = {"model": model_path.stem, "cases": cases}
        if target != TARGET:
            plan["target"] = P6_TARGET if p7 else target
        if package["params"]:
            plan["params"] = packet(stage / "model.params", BASE)
        if package["params2"]:
            plan["params2"] = packet(stage / "model.params2", PARAM2)
        if board_compatible:
            json_file(stage / "plan.json", plan)
        classifier_reports = [item["outputs"][0] for item in reports
                              if len(item["outputs"]) == 1 and "int8_top1" in item["outputs"][0]]
        summary = {"data": "validation" if validation_path else "calibration_smoke",
                   "samples": len(reports), "fp32_optimization_max_abs": optimization_error,
                   "reports": reports}
        if len(classifier_reports) == len(reports):
            summary["top1_agreement"] = sum(item["fp32_top1"] == item["int8_top1"] for item in classifier_reports) / len(reports)
            if labels is not None:
                summary["fp32_top1_accuracy"] = sum(item["fp32_top1"] == item["label"] for item in classifier_reports) / len(reports)
                summary["int8_top1_accuracy"] = sum(item["int8_top1"] == item["label"] for item in classifier_reports) / len(reports)
        json_file(stage / "accuracy.json", summary)
        manifest = {"compiler_version": __version__, "target": target, "abi": "0x544e0101",
                    "format": "hybrid_v1" if hybrid else "npu_v1",
                    "fuse_residuals": fuse_residuals,
                    "onnx_sha256": sha256(model_path), "optimized_onnx_sha256": sha256(stage / "optimized.onnx"),
                    "calibration_sha256": sha256(calibration_path),
                    "validation_sha256": sha256(validation_path) if validation_path else None,
                    "original_operators": dict(Counter(node.op_type for node in original.graph.node)),
                    "optimized_operators": dict(Counter(node.op_type for node in model.graph.node)),
                    "lowered_operators": dict(Counter(entry["op"] for entry in package["schedule"])),
                    "fused_clipping_commands": sum(bool(step["flags"] & F_RELU) for step in steps),
                    "fused_residual_commands": sum(bool(step["flags"] & F_ADD) for step in steps),
                    "input": {"name": input_name, **input_info, "address": package["input_address"],
                              "bytes": package["input_bytes"]},
                    "outputs": package["outputs"], "command_count": count,
                    "parameter_bytes": len(package["params"]), "parameter2_bytes": len(package["params2"]),
                    "samples": sample_names, "board_plan": "plan.json" if board_compatible else None}
        if p6:
            manifest["parameterized_window_commands"] = sum(bool(step["flags"] & F_WINDOW) for step in steps)
        if p7:
            if layout:
                manifest["input"]["layout"] = layout
            manifest.update(hardware_target=P6_TARGET, window_rewrites=rewrites,
                            max_weight_expansion=max_weight_expansion,
                            view_optimizations=package.get("view_optimizations", []),
                            view_commands=sum(bool(s["flags"] & (1 << 11)) for s in steps),
                            ew_commands=sum(s["code"] == 22 for s in steps))
        if hybrid:
            manifest.update(stage_count=package["stage_count"], npu_count=package["npu_count"], cpu_count=package["cpu_count"],
                            hybrid_plan_bytes=len(package["commands"]), hybrid_abi_version=1)
        artifact_names = ["model" + suffix, "model.params", "model.params2", "quantization.json", "instruction_quantization.json", "schedule.csv",
                          "optimized.onnx", "calibration.json", "accuracy.json"]
        if hybrid:
            artifact_names.append("execution_plan.json")
        if board_compatible:
            artifact_names.append("plan.json")
        for stem in sample_names:
            artifact_names.extend(stem + extension for extension in (suffix, suffix + ".params", suffix + ".rgbx", ".gold", ".reference.tensors"))
            if package["params2"]:
                artifact_names.append(stem + suffix + ".params2")
        manifest["artifact_sha256"] = {name: sha256(stage / name) for name in artifact_names}
        json_file(stage / "manifest.json", manifest)
        if output.exists():
            raise ValueError(f"output appeared during compilation: {output}")
        # Move staged files into a new directory, then allow TemporaryDirectory to clean the empty stage.
        os.rename(stage, output)
    return manifest


def verify_package(folder: Path, *, existing: bool = False) -> list[dict]:
    folder = folder.resolve()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["target"] not in RTL_BUILDS:
        raise ValueError(f"unsupported package target {manifest['target']}")
    for name, expected_hash in manifest.get("artifact_sha256", {}).items():
        if Path(name).name != name:
            raise ValueError(f"invalid package artifact name: {name}")
        path = folder / name
        if not path.is_file() or sha256(path) != expected_hash:
            raise ValueError(f"package artifact changed or is missing: {name}")
    if any(Path(name).name != name for name in manifest["samples"]):
        raise ValueError("invalid sample name in the package manifest")
    package_format = manifest.get("format", "npu_v1")
    if package_format not in ("npu_v1", "hybrid_v1"):
        raise ValueError(f"unsupported package format {package_format!r}")
    hybrid = package_format == "hybrid_v1"
    if hybrid and manifest["target"] in (P6_TARGET, P7_TARGET):
        raise ValueError("P6 only supports pure NPU packages")
    suffix = ".hybrid" if hybrid else ".cmd"
    commands = [folder / (name + suffix) for name in manifest["samples"]]
    if not existing:
        env = dict(os.environ, TN_STREAM="1", TN_MAC32="1", TN_YOLO="1", TN_FUSE_SILU="1",
                   TN_EARLY_WRITE="1", TN_ROUTE_REG="1", TN_POST_OVERLAP="1", TN_PACKED="1",
                   TN_DUMP_TENSORS="1", TN_DUMP_SDRAM="1", TN_P1="full", TN_P2=RTL_BUILDS[manifest["target"]],
                   TN_SAME_CHECKS="0",
                   TN_DWPW_TRACE="0", TN_HYBRID="1" if hybrid else "0")
        subprocess.run(["bash", str(ROOT / "dv/run_npu.sh"), *map(str, commands)], cwd=ROOT, env=env, check=True)
    rows = []
    for stem, command in zip(manifest["samples"], commands):
        actual = command.with_suffix(suffix + ".tensors").read_bytes()
        expected = (folder / (stem + ".reference.tensors")).read_bytes()
        if actual != expected:
            raise ValueError(f"{stem}: RTL intermediate tensor bytes differ from C reference")
        memory = command.with_suffix(suffix + ".sdram").read_bytes()
        if len(memory) != SDRAM_SIZE:
            raise ValueError(f"{stem}: RTL SDRAM dump has the wrong length")
        final = b"".join(memory[item["address"] - BASE:item["address"] - BASE + item["bytes"]]
                         for item in manifest["outputs"])
        if final != (folder / (stem + ".gold")).read_bytes():
            raise ValueError(f"{stem}: RTL output differs from C reference")
        values = list(map(int, command.with_suffix(suffix + ".stats").read_text().split()))
        if hybrid:
            stages, npu_count, cpu_count, size, cycles, fetch, execute, reads, writes, hz = values
            with (folder / "schedule.csv").open(encoding="utf-8", newline="") as stream:
                npu_bytes = sum(int(row["bytes"]) for row in csv.DictReader(stream) if row["device"] == "npu")
            if ((stages, npu_count, cpu_count) != (manifest["stage_count"], manifest["npu_count"], manifest["cpu_count"])
                    or size != len(actual) or 4 * writes != npu_bytes or cycles != fetch + execute + npu_count
                    or hz != (54000000 if npu_count else 0) or (not npu_count and reads != 0)):
                raise ValueError(f"{stem}: hybrid RTL stage or tensor counter mismatch")
            rows.append({"sample": stem, "stages": stages, "npu_commands": npu_count, "cpu_stages": cpu_count,
                         "checked_bytes": size, "npu_cycles": cycles, "read_words": reads, "write_words": writes,
                         "npu_ms_at_54mhz": cycles / 54000})
        else:
            count, size, cycles, reads, writes = values
            write_bytes = size
            if manifest["target"] == P7_TARGET:
                with (folder / "schedule.csv").open(encoding="utf-8", newline="") as stream:
                    write_bytes = sum(int(row["bytes"]) for row in csv.DictReader(stream))
            if count != manifest["command_count"] or size != len(actual) or 4 * writes != write_bytes:
                raise ValueError(f"{stem}: RTL command or tensor counter mismatch")
            rows.append({"sample": stem, "commands": count, "checked_bytes": size, "cycles": cycles,
                         "read_words": reads, "write_words": writes, "ms_at_54mhz": cycles / 54000})
    json_file(folder / "rtl_verification.json", {"target": manifest["target"], "result": "PASS", "cases": rows})
    return rows
