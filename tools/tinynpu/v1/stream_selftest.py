"""Compile and verify a five-operator streaming graph on identical quantized inputs."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .pipeline import compile_model
from .verification import verify_package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rtl", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    calibration = args.out / "inputs.npy"
    # An unchanged range keeps Clip in the input domain. HardSwish then
    # sets the shared domain of both inputs of the channel concatenation.
    data = np.random.default_rng(55).uniform(0, 6, (5, 4, 16, 16)).astype(np.float32)
    np.save(calibration, data)
    nodes = [
        helper.make_node("Clip", ["image", "low", "high"], ["clipped"]),
        helper.make_node("HardSwish", ["clipped"], ["act"]),
        helper.make_node("Concat", ["act", "act"], ["joined"], axis=1),
        helper.make_node(
            "Resize",
            ["joined", "", "scales"],
            ["up"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        ),
        helper.make_node("GlobalAveragePool", ["up"], ["out"]),
    ]
    graph = helper.make_graph(
        nodes,
        "streaming_ops",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 4, 16, 16])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 8, 1, 1])],
        [
            numpy_helper.from_array(np.array(v, np.float32), k)
            for k, v in (("low", 0), ("high", 6), ("scales", [1, 1, 2, 2]))
        ],
    )
    net = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(net)
    model, package = args.out / "stream.onnx", args.out / "package"
    onnx.save(net, model)
    result = compile_model(model, calibration, package, max_error=0.03)
    assert result["lowered_operators"] == {"CLIP": 1, "LUT": 1, "CONCAT": 1, "UP2": 1, "GAP": 1}
    if args.rtl:
        for row in verify_package(package):
            assert row["read_words"] == 256 + 320 + 512 + 512 + 2048
            assert row["write_words"] == 256 + 256 + 512 + 2048 + 2
    print("PASS ONNX CLIP -> LUT -> CONCAT -> UP2 -> GAP")


if __name__ == "__main__":
    main()
