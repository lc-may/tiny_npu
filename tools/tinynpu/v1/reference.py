"""Bridge ONNX Runtime and the C11 integer model to check emitted board inputs."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .abi import BASE, F_VIEW, SDRAM_SIZE, align4
from .frontend import ActivationObserver
from .optimizations.mono_input import pack_mono
from .package_io import CompiledProgram, json_file, write_case
from .quantization import quantize_activation

ROOT = Path(__file__).resolve().parents[3]


def quantize_input(sample: np.ndarray, scale: float, zero: int, *, layout=None) -> bytes:
    values = quantize_activation(sample, scale, zero)
    if layout is not None:
        if layout["format"] != "mono2x2" or values.shape != (1, 1, layout["height"], layout["width"]):
            raise ValueError("Input does not match mono2x2 metadata")
        return pack_mono(values.tobytes(), layout, zero)
    if values.ndim == 4:
        values = values.transpose(0, 2, 3, 1)
    channels = values.shape[-1]
    padded_shape = (*values.shape[:-1], align4(channels))
    padded = np.full(padded_shape, zero, dtype=np.int8)
    padded[..., :channels] = values
    return padded.tobytes()


def decode_tensor(raw: bytes, shape: tuple[int, ...], scale: float, zero: int) -> np.ndarray:
    channels = shape[1]
    padded_channels = align4(channels)
    values = np.frombuffer(raw, dtype=np.int8)
    if len(shape) == 4:
        values = values.reshape(1, shape[2], shape[3], padded_channels)[..., :channels]
        values = values.transpose(0, 3, 1, 2)
    else:
        values = values.reshape(1, padded_channels)[:, :channels]
    return (values.astype(np.float64) - zero) * scale


def metrics(actual: np.ndarray, expected: np.ndarray) -> dict:
    actual = actual.astype(np.float64).ravel()
    expected = expected.astype(np.float64).ravel()
    if actual.size != expected.size:
        raise ValueError("dequantized tensor and FP32 reference have different element counts")
    difference = actual - expected
    norm = np.linalg.norm(actual) * np.linalg.norm(expected)
    return {
        "elements": int(actual.size),
        "mae": float(np.abs(difference).mean()),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "max_abs": float(np.abs(difference).max()),
        "cosine": float(np.clip(np.dot(actual, expected) / norm, -1, 1)) if norm else None,
    }


def build_reference(path: Path, compiler: str) -> None:
    """Compile the current scalar ISA model and TNHY runtime into one host runner."""
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-O2",
            "-UNDEBUG",
            "-iquote",
            str(ROOT / "sdk/include"),
            str(Path(__file__).with_name("reference_runner.c")),
            str(Path(__file__).with_name("tn_model.c")),
            str(ROOT / "sdk/bsp/tiny_npu_hybrid.c"),
            "-lm",
            "-o",
            str(path),
        ],
        check=True,
    )


def run_reference(executable: Path, folder: Path, stem: str, params2_path: Path, suffix: str) -> bytes:
    result = subprocess.run(
        [
            str(executable),
            str(folder / f"{stem}{suffix}"),
            str(folder / f"{stem}{suffix}.params"),
            str(params2_path),
            str(folder / f"{stem}{suffix}.rgbx"),
            str(folder / f"{stem}.reference.tensors"),
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    if len(result.stdout) != SDRAM_SIZE:
        raise ValueError("integer reference returned an invalid SDRAM image")
    return result.stdout


def _original_session(path: Path, hybrid: bool):
    """Use the same FP32 kernels as the observer when checking window rewrites."""
    options = None
    if not hybrid:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _check_rewrite(session, sample, values, outputs, index) -> float:
    original = session.run(None, {session.get_inputs()[0].name: sample})
    error = 0.0
    for desc, expected in zip(outputs, original, strict=True):
        name = desc["onnx_name"]
        actual = values[name]
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
            raise ValueError(f"graph optimization changed FP32 output {name!r} on sample {index}")
        error = max(error, float(np.max(np.abs(actual - expected))))
    return error


def _layer_metrics(program: CompiledProgram, trace: bytes, values: dict) -> list[dict]:
    """A view trace holds the parent tensor. Only compare the just-written slice."""
    cursor, reports = 0, []
    for step in program.steps:
        view = step["flags"] & F_VIEW
        pitch = step["scales"][1] if view else align4(step["cout"])
        end = cursor + step["hout"] * step["wout"] * pitch
        if end > len(trace):
            raise ValueError("reference output trace is truncated")
        raw = trace[cursor:end]
        cursor = end
        name = step["y"]
        if name not in values:
            continue
        if view:
            offset = step["view_offset"]
            parent = np.frombuffer(raw, dtype=np.int8).reshape(-1, pitch)
            raw = parent[:, offset : offset + step["cout"]].tobytes()
        tensor = program.tensors[name]
        actual = decode_tensor(raw, tuple(tensor["shape"]), tensor["scale"], tensor["zero"])
        reports.append({"tensor": name, **metrics(actual, values[name])})
    if cursor != len(trace):
        raise ValueError("reference output trace does not match compiled schedule")
    return reports


def _output_metrics(outputs, memory, values, index, labels, max_error):
    gold, reports = bytearray(), []
    for desc in outputs:
        name = desc["onnx_name"]
        offset = desc["address"] - BASE
        raw = memory[offset : offset + desc["bytes"]]
        gold.extend(raw)
        actual = decode_tensor(raw, tuple(desc["shape"]), desc["scale"], desc["zero"])
        expected = values[name]
        stats = {"tensor": name, **metrics(actual, expected)}
        if max_error is not None and stats["max_abs"] > max_error:
            raise ValueError(f"{name}: max_abs {stats['max_abs']} exceeds --max-error {max_error}")
        if expected.ndim == 2:
            stats.update(fp32_top1=int(expected.argmax()), int8_top1=int(actual.argmax()))
            if labels is not None:
                label = int(labels[index])
                if not 0 <= label < expected.shape[1]:
                    raise ValueError(f"sample {index}: label {label} is outside the class range")
                stats["label"] = label
        reports.append(stats)
    return gold, reports


def _summary(reports: list[dict], source: str, error: float) -> dict:
    summary = {
        "data": source,
        "samples": len(reports),
        "fp32_optimization_max_abs": error,
        "reports": reports,
    }
    if all(len(row["outputs"]) == 1 and "int8_top1" in row["outputs"][0] for row in reports):
        heads = [row["outputs"][0] for row in reports]

        def fraction(left, right):
            return sum(head[left] == head[right] for head in heads) / len(heads)

        summary["top1_agreement"] = fraction("fp32_top1", "int8_top1")
        if "label" in heads[0]:
            summary["fp32_top1_accuracy"] = fraction("fp32_top1", "label")
            summary["int8_top1_accuracy"] = fraction("int8_top1", "label")
    return summary


def evaluate_samples(
    stage: Path,
    program: CompiledProgram,
    observer: ActivationObserver,
    *,
    model_path: Path,
    samples: np.ndarray,
    source: str,
    labels: np.ndarray | None,
    compiler: str,
    max_error: float | None,
) -> list[dict]:
    """Compare FP32 graphs, execute packed samples, and save per-layer INT8 errors."""
    session = _original_session(model_path, program.hybrid)
    cases, reports = [], []
    error = 0.0
    info = program.input_info
    with tempfile.TemporaryDirectory(prefix="tn-ref-") as ref_dir:
        reference = Path(ref_dir) / "reference_runner"
        build_reference(reference, compiler)
        for index in range(len(samples)):
            sample = samples[index : index + 1]
            stem = f"sample_{index:04d}"
            values = observer.infer(sample)
            error = max(error, _check_rewrite(session, sample, values, program.outputs, index))
            image = quantize_input(sample, info["scale"], info["zero"], layout=program.layout)
            cases.append(write_case(stage, program, stem, image))
            memory = run_reference(reference, stage, stem, stage / "model.params2", program.suffix)
            trace = (stage / f"{stem}.reference.tensors").read_bytes()
            layers = _layer_metrics(program, trace, values)
            gold, outputs = _output_metrics(program.outputs, memory, values, index, labels, max_error)
            (stage / (stem + ".gold")).write_bytes(gold)
            reports.append({"sample": stem, "outputs": outputs, "layers": layers})
    json_file(stage / "accuracy.json", _summary(reports, source, error))
    return cases
