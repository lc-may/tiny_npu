"""Compile one static FP32 ONNX model into a checked TinyNPU v1 package.

The command line and Python entry point share the same path. Tensor names
and shapes stay logical until the backend chooses the physical SDRAM layout.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx

from .backend import compile_hybrid_ir, compile_ir
from .frontend import ActivationObserver, prepare_model
from .lower import lower
from .optimizations.mono_input import fold_mono_input
from .optimizations.tensor_views import optimize_views
from .optimizations.window_rewrite import rewrite_windows
from .package_io import CompiledProgram, write_manifest, write_program
from .reference import evaluate_samples
from .reference import quantize_input as quantize_input
from .verification import verify_package as verify_package


def read_samples(path: Path, expected_shape: tuple[int, ...]) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.dtype != np.float32:
        raise ValueError(f"{path}: expected a float32 .npy array")
    if data.ndim != len(expected_shape) or tuple(data.shape[1:]) != expected_shape[1:] or not len(data):
        raise ValueError(f"{path}: expected [N, {', '.join(map(str, expected_shape[1:]))}], got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: samples contain NaN or infinity")
    return data


def _read_labels(path: Path | None, sample_count: int) -> np.ndarray | None:
    if path is None:
        return None
    labels = np.load(path, allow_pickle=False)
    if not isinstance(labels, np.ndarray) or labels.shape != (sample_count,) or labels.dtype.kind not in "iu":
        raise ValueError("labels must be an integer .npy vector matching validation samples")
    return labels


def _compile_program(model, ranges, shapes, *, fuse_residuals, hybrid) -> CompiledProgram:
    """Lower the graph and retain the ONNX names of all externally visible outputs."""
    steps, tensors, input_name, output_names = lower(
        model, ranges, fuse_residuals=fuse_residuals, hybrid=hybrid
    )
    layout = None
    if hybrid:
        # TNHY has CPU stage records and a stricter NPU descriptor subset.
        package = compile_hybrid_ir(steps, tensors, input_name, output_names)
    else:
        steps, physical, layout = fold_mono_input(steps, tensors, input_name, output_names)
        package = compile_ir(steps, physical, input_name, output_names)
        steps, package = optimize_views(steps, package)

    if len(model.graph.output) != len(package["outputs"]):
        raise ValueError("lowering did not preserve the graph output count")
    for value, desc in zip(model.graph.output, package["outputs"]):
        desc["onnx_name"] = value.name
        desc["onnx_shape"] = shapes[value.name]
    return CompiledProgram(steps, tensors, input_name, package, hybrid, layout)


def compile_model(
    model_path: Path,
    calibration_path: Path,
    output: Path,
    validation_path: Path | None = None,
    labels_path: Path | None = None,
    samples: int = 3,
    compiler: str = "cc",
    max_error: float | None = None,
    *,
    fuse_residuals: bool = True,
    hybrid: bool = False,
    max_weight_expansion: float | None = None,
) -> dict:
    """Publish firmware inputs only after the FP32 and integer reference checks pass."""
    if hybrid and max_weight_expansion is not None:
        raise ValueError("--max-weight-expansion applies only to pure NPU compilation")
    if samples < 1:
        raise ValueError("--samples must be positive")
    if max_error is not None and (not np.isfinite(max_error) or max_error < 0):
        raise ValueError("--max-error must be a finite nonnegative number")
    if labels_path is not None and validation_path is None:
        raise ValueError("--labels requires separate --validation data")
    output = output.resolve()
    if output.exists():
        raise ValueError(f"output already exists: {output}")

    model = onnx.load(str(model_path), load_external_data=True)
    original_ops = dict(Counter(node.op_type for node in model.graph.node))
    model = prepare_model(model)
    rewrites = []
    if not hybrid:
        if max_weight_expansion is None:
            max_weight_expansion = 6.0
        model, rewrites = rewrite_windows(model, max_expansion=max_weight_expansion)

    observer = ActivationObserver(model)
    calibration = read_samples(calibration_path, observer.input_shape)
    validation = read_samples(validation_path, observer.input_shape) if validation_path else calibration
    labels = _read_labels(labels_path, len(validation))
    ranges = observer.calibrate(calibration)
    program = _compile_program(model, ranges, observer.shapes, fuse_residuals=fuse_residuals, hybrid=hybrid)
    if labels is not None and (len(program.outputs) != 1 or len(program.outputs[0]["onnx_shape"]) != 2):
        raise ValueError("labels require one [1, classes] classifier output")

    # Stage on the destination filesystem so a failed build never publishes partial files.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tinynpu-", dir=output.parent) as tmp:
        stage = Path(tmp)
        write_program(stage, program, model, ranges, len(calibration))
        cases = evaluate_samples(
            stage,
            program,
            observer,
            model_path=model_path,
            samples=validation[:samples],
            source="validation" if validation_path else "calibration_smoke",
            labels=labels,
            compiler=compiler,
            max_error=max_error,
        )
        manifest = write_manifest(
            stage,
            program,
            model_path=model_path,
            calibration_path=calibration_path,
            validation_path=validation_path,
            original_ops=original_ops,
            model=model,
            cases=cases,
            fuse_residuals=fuse_residuals,
            rewrites=rewrites,
            max_weight_expansion=max_weight_expansion,
        )
        if output.exists():
            raise ValueError(f"output appeared during compilation: {output}")
        stage.rename(output)
    return manifest
