"""Check the opted-in P2 ONNX target, quantization and legacy resize guards."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .pipeline import WINDOW_TARGET, TARGET, compile_model, verify_package


def fixture(model, coordinate):
    nodes = [
        helper.make_node("AveragePool", ["image"], ["avg"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("MaxPool", ["avg"], ["mx"], kernel_shape=[3, 3], strides=[2, 2]),
        helper.make_node("Resize", ["mx", "", "scales"], ["out"], mode="linear",
                         coordinate_transformation_mode=coordinate),
    ]
    graph = helper.make_graph(nodes, "p2_windows",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 4, 16, 16])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 6, 6])],
        [numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "scales")])
    net = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(net)
    onnx.save(net, model)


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
    for coordinate, target in (("half_pixel", WINDOW_TARGET), ("asymmetric", TARGET)):
        fixture(model, coordinate)
        try:
            compile_model(model, calibration, args.out / "rejected", target=target)
        except ValueError as exc:
            if "Resize" not in str(exc) and "BILINEAR2" not in str(exc):
                raise
        else:
            raise AssertionError(f"unexpected linear resize support for {coordinate} on {target}")
    result = compile_model(model, calibration, package, target=WINDOW_TARGET, max_error=0.025)
    assert result["lowered_operators"] == {"AVGPOOL": 1, "MAXPOOL": 1, "BILINEAR2": 1}
    if args.rtl:
        for row in verify_package(package):
            assert row["read_words"] == 256 + 49 + 9 and row["write_words"] == 64 + 9 + 36
    print("PASS P2 ONNX AVGPOOL -> MAXPOOL -> BILINEAR2")


if __name__ == "__main__":
    main()
