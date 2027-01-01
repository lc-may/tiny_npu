"""Check pooling, quantization and bilinear resize constraints."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .pipeline import compile_model
from .verification import verify_package


def save_fixture(model, nodes, size, output_size):
    params = []
    if any(node.op_type == "Resize" for node in nodes):
        params.append(numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "scales"))
    graph = helper.make_graph(
        nodes,
        "pooling_windows",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 4, size, size])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, output_size, output_size])],
        params,
    )
    net = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(net)
    onnx.save(net, model)


def fixture(model, coordinate):
    nodes = [
        helper.make_node("AveragePool", ["image"], ["avg"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("MaxPool", ["avg"], ["mx"], kernel_shape=[3, 3], strides=[2, 2]),
        helper.make_node(
            "Resize", ["mx", "", "scales"], ["out"], mode="linear", coordinate_transformation_mode=coordinate
        ),
    ]
    save_fixture(model, nodes, 16, 6)


def expected_output(op, data):
    """Compute the NHWC INT8 result independently of the compiler and C kernels."""
    if op == "MAX5":
        padded = np.pad(data, ((2, 2), (2, 2), (0, 0)), constant_values=-128)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (5, 5), axis=(0, 1))
        return windows.max(axis=(-2, -1))
    if op == "UP2":
        return data.repeat(2, axis=0).repeat(2, axis=1)

    # Asymmetric 2x resize averages four samples, duplicating exact coordinates
    # and clamping at the last pixel. Round signed ties away from zero.
    size = data.shape[0]
    idx = np.arange(2 * size)
    pair = (idx // 2, np.minimum((idx + 1) // 2, size - 1))
    pixels = data.astype(np.int16)
    total = sum(pixels[y[:, None], x] for y in pair for x in pair)
    return np.sign(total) * ((np.abs(total) + 2) // 4)


def check_single_op(root, op, rtl):
    """Full-size resize exceeds the TNHY NPU limit of 65535 output pixels."""
    model, calibration = root / f"{op}.onnx", root / f"{op}.npy"
    if op == "MAX5":
        size = 12
        node = helper.make_node("MaxPool", ["image"], ["out"], kernel_shape=[5, 5], pads=[2] * 4)
    else:
        size = 224
        node = helper.make_node(
            "Resize",
            ["image", "", "scales"],
            ["out"],
            mode="nearest" if op == "UP2" else "linear",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        )

    data = np.random.default_rng(55).integers(-128, 128, (size, size, 4), dtype=np.int8)
    data[:3, :3, 0] = -128  # Detect accidental zero padding in MAX5.
    data[0, 0, 1] = 127  # Include both extrema for a unit scale and zero-point 0.
    expected = expected_output(op, data)
    save_fixture(model, [node], size, expected.shape[0])
    # At nonzero zero points a half-way result can round differently on
    # the NPU (raw codes) and in the TNHY CPU kernel (centered values).
    offset = 128 if op == "BILINEAR2" else 0
    real = data.astype(np.float32) + offset
    np.save(calibration, real.transpose(2, 0, 1)[None])

    for hybrid in (False, True):
        package = root / op / ("hybrid" if hybrid else "npu")
        result = compile_model(model, calibration, package, hybrid=hybrid, max_error=0.5)
        if hybrid:
            assert (result["npu_count"], result["cpu_count"]) == ((1, 0) if op == "MAX5" else (0, 1))
        else:
            assert result["lowered_operators"] == {op: 1}
        actual = np.fromfile(package / "sample_0000.gold", np.int8).reshape(expected.shape)
        if hybrid and offset:
            centered = expected_output(op, real) - offset
            assert np.max(np.abs(centered - expected)) == 1
            np.testing.assert_array_equal(actual, centered)
        else:
            np.testing.assert_array_equal(actual, expected)
        if rtl:
            verify_package(package)
    print(f"PASS {op} {expected.shape} INT8 output on NPU and TNHY")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rtl", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    calibration = args.out / "inputs.npy"
    np.save(calibration, np.random.default_rng(21).uniform(-1, 1, (5, 4, 16, 16)).astype(np.float32))
    model = args.out / "windows.onnx"
    package = args.out / "package"
    fixture(model, "half_pixel")
    try:
        compile_model(model, calibration, args.out / "rejected")
    except ValueError as exc:
        if "Resize" not in str(exc) and "BILINEAR2" not in str(exc):
            raise
    else:
        raise AssertionError("unexpected half_pixel resize support")
    fixture(model, "asymmetric")
    result = compile_model(model, calibration, package, max_error=0.025)
    assert result["lowered_operators"] == {"AVGPOOL": 1, "MAXPOOL": 1, "BILINEAR2": 1}
    if args.rtl:
        for row in verify_package(package):
            assert row["read_words"] == 256 + 49 + 9 and row["write_words"] == 64 + 9 + 36
    print("PASS ONNX AVGPOOL -> MAXPOOL -> BILINEAR2")
    for op in ("MAX5", "UP2", "BILINEAR2"):
        check_single_op(args.out, op, args.rtl)


if __name__ == "__main__":
    main()
