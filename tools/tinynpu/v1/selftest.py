"""Deterministic end-to-end fixture for the ONNX compiler and optional PyTorch export."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .abi import ABI_ID, TARGET
from .frontend import export_torch
from .pipeline import compile_model
from .verification import verify_package


def make_onnx(path: Path) -> None:
    rng = np.random.default_rng(11)

    def array(name, values):
        return numpy_helper.from_array(np.asarray(values, dtype=np.float32), name)

    nodes = [
        helper.make_node("Conv", ["image", "w0", "b0"], ["conv"], pads=[1, 1, 1, 1]),
        helper.make_node(
            "BatchNormalization", ["conv", "gamma", "beta", "mean", "var"], ["bn"], epsilon=1e-5
        ),
        helper.make_node("Relu", ["bn"], ["stem"]),
        helper.make_node("Conv", ["stem", "wd", "bd"], ["dw"], group=4, pads=[1, 1, 1, 1]),
        helper.make_node("Add", ["stem", "dw"], ["residual"]),
        helper.make_node("MaxPool", ["residual"], ["pool"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("GlobalAveragePool", ["pool"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "wf", "bf"], ["logits"], transB=1),
        helper.make_node("Softmax", ["logits"], ["probability"], axis=1),
    ]
    constants = [
        array("w0", rng.normal(0, 0.12, (4, 3, 3, 3))),
        array("b0", [0.12, -0.05, 0, 0.1]),
        array("gamma", [0.8, 1.2, 0.9, 1.1]),
        array("beta", [0.01, 0.1, -0.02, 0]),
        array("mean", [0.05, 0, 0.02, -0.1]),
        array("var", [0.9, 1.1, 0.7, 1.3]),
        array("wd", rng.normal(0, 0.15, (4, 1, 3, 3))),
        array("bd", [0, 0.03, -0.1, 0.02]),
        array("wf", rng.normal(0, 0.2, (5, 4))),
        array("bf", [0.05, -0.1, 0, 0.12, 0.01]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_residual_classifier",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("probability", TensorProto.FLOAT, [1, 5])],
        constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def make_torch(path: Path) -> None:
    import torch
    from torch import nn

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU())
            self.dw = nn.Conv2d(4, 4, 3, padding=1, groups=4)
            self.pool = nn.MaxPool2d(2)
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(4, 5)

        def forward(self, image):
            stem = self.stem(image)
            vector = self.gap(self.pool(stem + self.dw(stem))).flatten(1)
            return torch.softmax(self.fc(vector), dim=1)

    torch.manual_seed(11)
    model = Classifier().eval()
    export_torch(model, torch.zeros(1, 3, 8, 8), path)


def make_mobilenet(path: Path) -> None:
    import torch
    from torchvision.models import mobilenet_v2

    torch.set_num_threads(1)
    torch.manual_seed(2026)
    network = mobilenet_v2(weights=None, width_mult=0.35, num_classes=10)
    model = torch.nn.Sequential(network, torch.nn.Softmax(dim=1)).eval()
    export_torch(model, torch.zeros(1, 3, 96, 96), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--torch", action="store_true", help="use a PyTorch-exported fixture instead of direct ONNX"
    )
    source.add_argument(
        "--mobilenetv2",
        action="store_true",
        help="compare fused and explicit residuals on a randomly initialized MobileNetV2",
    )
    parser.add_argument("--rtl", action="store_true", help="also execute the RTL differential regression")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = args.out / "classifier.onnx"
    if args.mobilenetv2:
        make_mobilenet(model)
        rng = np.random.default_rng(2026)
        calibration_shape, validation_shape = (8, 3, 96, 96), (1, 3, 96, 96)
    else:
        (make_torch if args.torch else make_onnx)(model)
        rng = np.random.default_rng(13)
        calibration_shape, validation_shape = (32, 3, 8, 8), (3, 3, 8, 8)
    calibration, validation = args.out / "calibration.npy", args.out / "validation.npy"
    np.save(calibration, rng.uniform(-1, 1, calibration_shape).astype(np.float32))
    np.save(validation, rng.uniform(-1, 1, validation_shape).astype(np.float32))
    result = compile_model(
        model, calibration, args.out / "package", validation_path=validation, samples=3, max_error=0.06
    )
    assert result["target"] == TARGET and result["abi"] == ABI_ID
    assert result["board_plan"] and result["command_count"] > 0
    if args.rtl:
        verify_package(args.out / "package")
    if args.mobilenetv2:
        explicit = compile_model(
            model,
            calibration,
            args.out / "package_explicit",
            validation_path=validation,
            samples=1,
            max_error=0.06,
            fuse_residuals=False,
        )
        assert explicit["command_count"] > result["command_count"]
        assert (args.out / "package/sample_0000.gold").read_bytes() == (
            args.out / "package_explicit/sample_0000.gold"
        ).read_bytes()
        if args.rtl:
            verify_package(args.out / "package_explicit")
        print(
            "PASS residual fusion output equivalence",
            explicit["command_count"],
            "->",
            result["command_count"],
        )
    print("PASS TinyNPU compiler self-test", result["command_count"], "commands")


if __name__ == "__main__":
    main()
