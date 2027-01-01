"""Compare ONNX convolutions with NumPy and verify the residual scheduler."""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .abi import F_ADD, F_RELU, F_SILU, F_VIEW, F_WINDOW, OP_NAMES
from .backend import compile_ir
from .frontend import calibrate, load_model
from .lower import lower
from .pipeline import compile_model
from .reference import build_reference, quantize_input


def cases():
    """The same 48 Conv/DW shapes and seeds as the TinyNPU vs U55 assessment."""
    for dw in (False, True):
        kernels = (3, 5, 7) if dw else (1, 3, 5, 7)
        shapes = [(k, k) for k in kernels] + ([(3, 1)] if dw else [(1, 3), (3, 1)])
        for kh, kw in shapes:
            values = np.random.default_rng(55).integers(-31, 32, (1 if dw else 16, kh, kw, 16), dtype=np.int8)
            weights = values.transpose(3, 0, 1, 2) if dw else values.transpose(0, 3, 1, 2)
            for pad, sy, sx, d in (
                ("SAME", 1, 1, 1),
                ("SAME", 2, 2, 1),
                ("VALID", 1, 1, 1),
                ("SAME", 1, 1, 2),
                ("SAME", 2, 1, 1),
            ):
                if kh == kw == 1 and (pad == "VALID" or d != 1):
                    continue
                yield dw, weights.astype(np.float32) / 128, pad, sy, sx, d


def fixture(path, dw, weights, pad, sy, sx, d, *, residual=False):
    """Write a batch-one ONNX graph with explicit pads and optional residual + ReLU."""
    kh, kw = weights.shape[2:]
    h, w = [
        (16 + s - 1) // s if pad == "SAME" else (15 - d * (k - 1)) // s + 1 for k, s in ((kh, sy), (kw, sx))
    ]
    py, px = [max(0, (n - 1) * s + 1 + d * (k - 1) - 16) for n, s, k in ((h, sy, kh), (w, sx, kw))]
    pads = [py // 2, px // 2, py - py // 2, px - px // 2]
    nodes = [
        helper.make_node(
            "Conv",
            ["x", "w"],
            ["mid" if residual else "y"],
            strides=[sy, sx],
            kernel_shape=[kh, kw],
            dilations=[d, d],
            group=16 if dw else 1,
            pads=pads,
        )
    ]
    if residual:
        # Both operand orders matter because ADD has separate scales.
        nodes += [
            helper.make_node("Add", ["mid", "x"] if dw else ["x", "mid"], ["sum"]),
            helper.make_node("Relu", ["sum"], ["y"]),
        ]
    graph = helper.make_graph(
        nodes,
        "window",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 16, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, h, w])],
        [numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return pads


def oracle(image, step, dw, weights, pads, sy, sx, d):
    """Integer convolution in the ONNX logical order, independent of descriptor packing."""
    x = np.frombuffer(image, np.int8).reshape(16, 16, 16).astype(np.int64) - step["zx"]
    top, left, bottom, right = pads
    x = np.pad(x, ((top, bottom), (left, right), (0, 0)))
    kh, kw = weights.shape[2:]
    x = np.lib.stride_tricks.sliding_window_view(x, (1 + d * (kh - 1), 1 + d * (kw - 1)), axis=(0, 1))
    x = x[::sy, ::sx, :, ::d, ::d]
    w = weights.astype(np.float64) / step["weight_scales"][:, None, None, None]
    w = np.trunc(w + 0.5 * np.sign(w)).astype(np.int64)
    acc = np.einsum("hwcij,cij->hwc", x, w[:, 0]) if dw else np.einsum("hwcij,ocij->hwo", x, w)
    bias, mul, shift = step["qparams"].T
    product = (acc + bias) * mul
    rounded = (np.abs(product) + (1 << shift) // 2) >> shift
    return np.clip(np.sign(product) * rounded + step["zy"], -128, 127).astype(np.int8)


def check_grid(folder, sample):
    """Check each compiled command against NumPy and retain inputs for RTL replay."""
    runner = folder / "reference_runner"
    build_reference(runner, "cc")
    rows = []
    for index, case in enumerate(cases()):
        dw, weights, pad, sy, sx, d = case
        kh, kw = weights.shape[2:]
        path = folder / f"grid_{index:02d}.onnx"
        pads = fixture(path, *case)
        model = load_model(path)
        ranges = calibrate(model, sample)
        steps, tensors, x, outputs = lower(model, ranges)
        package = compile_ir(steps, tensors, x, outputs)
        (step,) = steps
        cmd = path.with_suffix(".cmd")
        image = quantize_input(sample, tensors[x]["scale"], tensors[x]["zero"])
        cmd.write_bytes(package["commands"])
        cmd.with_suffix(".cmd.params").write_bytes(package["params"])
        cmd.with_suffix(".cmd.rgbx").write_bytes(image)
        assert not package["params2"]
        trace = path.with_suffix(".gold")
        subprocess.run(
            [runner, cmd, cmd.with_suffix(".cmd.params"), "-", cmd.with_suffix(".cmd.rgbx"), trace],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        expected = oracle(image, step, dw, weights, pads, sy, sx, d)
        assert expected.shape == (step["hout"], step["wout"], step["cout"])
        np.testing.assert_array_equal(np.fromfile(trace, np.int8), expected.ravel(), err_msg=path.name)
        rows.append(
            dict(
                case=cmd.name,
                kind="DW" if dw else "Conv",
                kernel=f"{kh}x{kw}",
                pad=pad,
                stride=f"{sy}x{sx}",
                dilation=d,
                op=OP_NAMES[step["code"]],
                window=int(bool(step["flags"] & F_WINDOW)),
                bytes=expected.size,
            )
        )
    assert len(rows) == 48
    with (folder / "conv_grid.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"PASS grid 48/48, {sum(r['window'] for r in rows)} explicit windows, "
        f"{sum(r['bytes'] for r in rows)} bytes matched NumPy"
    )


def check_residuals(folder, sample):
    """Compare the default cost model with an explicitly separate ADD."""
    calibration = folder / "inputs.npy"
    np.save(calibration, sample)
    for case in cases():
        dw, weights, pad, sy, sx, d = case
        if weights.shape[2:] != (7, 7) or (pad, sy, sx, d) != ("SAME", 1, 1, 1):
            continue
        kind = "dw" if dw else "dense"
        model = folder / f"{kind}.onnx"
        fixture(model, *case, residual=True)
        scheduled = folder / f"{kind}_scheduled"
        split = folder / f"{kind}_split"
        actual = compile_model(model, calibration, scheduled)
        baseline = compile_model(model, calibration, split, fuse_residuals=False)
        # A dense 7x7 keeps its weight prefetch when ADD stays separate.
        # DW has no weight prefetch to lose and benefits from fusion.
        assert actual["command_count"] == (1 if dw else 2)
        assert actual["parameterized_window_commands"] == actual["fused_clipping_commands"] == 1
        assert actual["fused_residual_commands"] == int(dw)
        assert baseline["command_count"] == 2 and baseline["fused_residual_commands"] == 0
        assert (scheduled / "sample_0000.gold").read_bytes() == (split / "sample_0000.gold").read_bytes()
        print(
            f"PASS {kind} 7x7 + ADD + ReLU, {actual['command_count']} scheduled vs 2 split, identical INT8 output"
        )


def check_guards(folder, sample):
    """Reject malformed IR and preserve activation order around a residual."""
    model = load_model(folder / "dense.onnx")
    steps, tensors, x, _ = lower(model, calibrate(model, sample))
    step = steps[0]
    bad_cases = [
        (dict(step, flags=step["flags"] | F_VIEW), "flags"),
        (dict(step, window=dict(step["window"], kh=16, kw=16)), "2044"),
        (dict(step, window=dict(step["window"], dx=3)), "dilation"),
        (dict(step, pads=(8, 0, 3, 3)), "padding"),
        (dict(step, flags=step["flags"] | F_SILU), "Q4.4"),
    ]
    for bad, message in bad_cases:
        try:
            compile_ir([bad], tensors, x, [step["y"]])
        except ValueError as exc:
            if message not in str(exc):
                raise
        else:
            raise AssertionError(f"Missing guard: {message}")

    # Use the otherwise profitable DW case to verify that Conv -> ReLU -> Add
    # cannot be reordered to Conv -> Add -> ReLU.
    model = load_model(folder / "dw.onnx")
    conv, add, relu = model.graph.node
    relu.input[0], relu.output[0] = "mid", "sum"
    add.input[0], add.output[0] = "sum", "y"
    del model.graph.node[:]
    model.graph.node.extend([conv, relu, add])
    onnx.checker.check_model(model)
    steps, *_ = lower(model, calibrate(model, sample))
    assert len(steps) == 2 and steps[0]["flags"] == F_WINDOW | F_RELU
    assert not any(step["flags"] & F_ADD for step in steps)
    print("PASS window limits, IR flags, SiLU domain and activation ordering")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/compiler/conv_windows"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not disable self-test assertions with -O")
    args.out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="grid-", dir=args.out.resolve()))
    sample = np.random.default_rng(123).uniform(-6, 6, (1, 16, 16, 16)).astype(np.float32)
    check_grid(folder, sample)
    check_residuals(folder, sample)
    check_guards(folder, sample)
    print(f"Output: {folder}")


if __name__ == "__main__":
    main()
