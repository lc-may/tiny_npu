"""Exercise graph partitioning, CPU fallback and mixed CPU/RTL execution."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .pipeline import DENSE_TARGET, compile_model, verify_package


def constant(name, values, dtype):
    return numpy_helper.from_array(np.asarray(values, dtype=dtype), name)


def make_graph(path: Path, cpu_only: bool = False):
    rng = np.random.default_rng(51)
    F, I = np.float32, np.int64
    nodes = []
    constants = []
    if not cpu_only:
        constants += [constant("stem_w", rng.normal(0, .12, (4, 3, 3, 3)), F),
                      constant("stem_b", [0.02, 0.1, -0.03, 0.04], F),
                      constant("pw_w", rng.normal(0, .2, (4, 4, 1, 1)), F),
                      constant("pw_b", [0.05, -0.03, 0.1, 0.02], F),
                      constant("starts", [1, 4, 11, 7], I),
                      constant("nearest_sizes", [1, 4, 9, 7], I)]
        nodes += [helper.make_node("Conv", ["input", "stem_w", "stem_b"], ["stem"], pads=[1, 1, 1, 1]),
                  helper.make_node("Relu", ["stem"], ["relu"]),
                  helper.make_node("Resize", ["relu", "", "", "starts"], ["resized"],
                                   mode="linear", coordinate_transformation_mode="half_pixel"),
                  helper.make_node("Resize", ["resized", "", "", "nearest_sizes"], ["nearest"],
                                   mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
                  helper.make_node("Conv", ["nearest", "pw_w", "pw_b"], ["pw"]),
                  helper.make_node("Sub", ["nearest", "pw"], ["difference"])]
        x, channels = "difference", 4
    else:
        constants += [constant("cpu_sizes", [1, 3, 9, 7], I)]
        nodes += [helper.make_node("Resize", ["input", "", "", "cpu_sizes"], ["resized"],
                                   mode="linear", coordinate_transformation_mode="align_corners")]
        x, channels = "resized", 3
    constants += [constant("pads", [0, 0, 1, 1, 0, 0, 1, 1], I), constant("pad_value", 0.0, F)]
    nodes += [helper.make_node("Pad", [x, "pads", "pad_value"], ["padded"], mode="constant"),
              helper.make_node("Transpose", ["padded"], ["transposed"], perm=[0, 1, 3, 2]),
              helper.make_node("MaxPool", ["transposed"], ["maxpool"], kernel_shape=[6, 5], strides=[2, 2]),
              helper.make_node("AveragePool", ["maxpool"], ["avgpool"], kernel_shape=[2, 2], strides=[1, 3])]
    if cpu_only:
        outputs = [helper.make_tensor_value_info("transposed", TensorProto.FLOAT, [1, channels, 9, 11]),
                   helper.make_tensor_value_info("avgpool", TensorProto.FLOAT, [1, channels, 1, 1])]
    else:
        constants += [constant("fc_w", rng.normal(0, .1, (5, 4)), F), constant("fc_b", [0, .05, -.03, .04, .02], F)]
        nodes += [helper.make_node("GlobalAveragePool", ["avgpool"], ["gap"]),
                  helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
                  helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["logits"], transB=1),
                  helper.make_node("Softmax", ["logits"], ["probability"], axis=1)]
        outputs = [helper.make_tensor_value_info("gap", TensorProto.FLOAT, [1, 4, 1, 1]),
                   helper.make_tensor_value_info("probability", TensorProto.FLOAT, [1, 5])]
    graph = helper.make_graph(nodes, "hybrid_partition", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])], outputs, constants)
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rtl", action="store_true")
    parser.add_argument("--cpu-only", action="store_true", help="exercise a plan with no NPU descriptors and odd channel count")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model, calibration, validation = (args.out / name for name in ("model.onnx", "calibration.npy", "validation.npy"))
    make_graph(model, args.cpu_only)
    rng = np.random.default_rng(53)
    np.save(calibration, rng.uniform(-1, 1, (96, 3, 8, 8)).astype(np.float32))
    np.save(validation, rng.uniform(-1, 1, (3, 3, 8, 8)).astype(np.float32))
    try:
        compile_model(model, calibration, args.out / "unsupported", validation_path=validation, samples=1)
    except ValueError as exc:
        assert "Resize" in str(exc), str(exc)
        assert not (args.out / "unsupported").exists()
    else:
        raise AssertionError("non-hybrid mode must reject the unsupported model")
    result = compile_model(model, calibration, args.out / "package", validation_path=validation,
                           samples=3, hybrid=True, max_error=.15)
    assert result["target"] == DENSE_TARGET
    assert result["format"] == "hybrid_v1" and result["board_plan"]
    if args.cpu_only:
        assert result["npu_count"] == 0 and result["cpu_count"] == 5
    else:
        assert result["npu_count"] > 0 and result["cpu_count"] == 7 and result["stage_count"] > 3
    if args.rtl:
        verify_package(args.out / "package")
    # A legal ONNX operator outside both registries must fail during compilation.
    # It must not be treated as a no-op or sent to an unavailable CPU kernel.
    unsupported = helper.make_graph([helper.make_node("Sin", ["input"], ["output"])], "unregistered_cpu",
                                    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
                                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 8, 8])])
    unregistered = args.out / "unregistered.onnx"
    onnx.save(helper.make_model(unsupported, ir_version=10, opset_imports=[helper.make_opsetid("", 17)]), unregistered)
    try:
        compile_model(unregistered, calibration, args.out / "unregistered_package", samples=1, hybrid=True)
    except ValueError as exc:
        assert "Sin" in str(exc) and "Unsupported operator" in str(exc), str(exc)
        assert not (args.out / "unregistered_package").exists()
    else:
        raise AssertionError("hybrid mode must reject an unregistered CPU operator")
    print("PASS hybrid partition", result["stage_count"], "stages", result["npu_count"], "NPU commands", result["cpu_count"], "CPU ops")


if __name__ == "__main__":
    main()
