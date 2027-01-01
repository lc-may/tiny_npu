"""Compile broadcast, gate and NHWC4 tail cases for C, RTL and board replay."""

import argparse
import csv
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .abi import ADD, BASE, EW, EW_MODES, F_RELU, MUL, OP_NAMES
from .backend import compile_ir
from .frontend import calibrate, load_model, shapes
from .lower import lower
from .reference import build_reference, quantize_input


def fixture(path, shape, output, nodes, weights=None):
    def info(name, dims):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    params = [] if weights is None else [numpy_helper.from_array(weights, "w")]
    graph = helper.make_graph(nodes, path.stem, [info("x", shape)], [info("y", output)], params)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return load_model(path)


def grid(folder):
    """Derive RHS from the same runtime input. Inspect the final op separately."""
    shape = (1, 36, 3, 5)
    rng = np.random.default_rng(731)
    data = rng.uniform(-8, 8, shape).astype("f")
    data.reshape(-1)[:256] = (np.arange(-128, 128) + 7) / 16
    for kind in EW_MODES:
        for mask in range(8):
            for reverse in range(2 if kind == "Sub" and mask else 1):
                name = f"ew_{kind.lower()}_{mask}" + ("_left" if reverse else "")
                nodes = [helper.make_node("Neg", ["x"], ["n"])]
                rhs, weights = "n", None
                if mask & 3:
                    kernel = [3 if mask & 1 else 1, 5 if mask & 2 else 1]
                    nodes.append(helper.make_node("AveragePool", [rhs], ["p"], kernel_shape=kernel))
                    rhs = "p"
                if mask & 4:
                    weights = np.full((1, 36, 1, 1), 1 / 36, np.float32)
                    nodes.append(helper.make_node("Conv", [rhs, "w"], ["c"]))
                    rhs = "c"
                operands = [rhs, "x"] if reverse else ["x", rhs]
                clip = bool(mask & 1)
                nodes.append(helper.make_node(kind, operands, ["mid" if clip else "y"]))
                if clip:
                    nodes.append(helper.make_node("Relu", ["mid"], ["y"]))
                model = fixture(folder / (name + ".onnx"), shape, shape, nodes, weights)
                # Three independent, exactly representable quantizers for arithmetic.
                ranges = {k: ((-128 + 7) / 16, (127 + 7) / 16) for k in shapes(model)}
                if kind not in ("Min", "Max"):
                    ranges[rhs] = ((-128 - 11) * 5 / 128, (127 - 11) * 5 / 128)
                    ranges["y"] = ((-128 + 3) / 8, (127 + 3) / 8)
                yield name, model, data, ranges, mask


def gates(folder):
    """Exercise the seven quantized gating and binary graphs."""
    shape = (1, 16, 16, 16)
    data = np.random.default_rng(20261230).uniform(-5, 5, (2, 16, 16, 16)).astype("f")
    # The fourth filter is dw3 in evaluation/npu/u55/probes.py.
    rng = np.random.default_rng(55)
    for dims in ((8, 3, 3, 3), (32, 1, 1, 16), (32, 1, 1, 16), (1, 3, 3, 16)):
        w = rng.integers(-31, 32, dims, dtype="i1")
    dw = w.transpose(3, 0, 1, 2).astype("f") / 128
    for group, kinds in (
        ("channel", ["Add"]),
        ("row", ["Add", "Mul"]),
        ("spatial", ["Mul"]),
        ("same", ["Sub", "Min", "Max"]),
    ):
        for kind in kinds:
            name = ("same_" if group == "same" else f"gate_{group}_") + kind
            weights = None
            if group == "same":
                weights = dw
                nodes = [helper.make_node("Conv", ["x", "w"], ["rhs"], group=16, pads=[1] * 4)]
            elif group == "channel":
                nodes = [helper.make_node("GlobalAveragePool", ["x"], ["a"])]
            elif group == "row":
                nodes = [
                    helper.make_node(
                        "AveragePool",
                        ["x" if i == 0 else f"a{i - 1}"],
                        ["a" if i == 4 else f"a{i}"],
                        kernel_shape=[1, 4],
                    )
                    for i in range(5)
                ]
            else:
                weights = np.full((1, 16, 1, 1), 1 / 16, np.float32)
                nodes = [helper.make_node("Conv", ["x", "w"], ["a"])]
            if group != "same":
                nodes.append(helper.make_node("Sigmoid", ["a"], ["rhs"]))
            nodes.append(helper.make_node(kind, ["x", "rhs"], ["y"]))
            model = fixture(folder / (name + ".onnx"), shape, shape, nodes, weights)
            yield name, model, data[:1], calibrate(model, data), None


def tails(folder):
    """Matched rectangular, RGB and irregular channel tests with independent weights."""
    for name, h, w, ci, co, kh, kw, stride in [
        ("rgb1", 16, 16, 3, 32, 1, 1, 2),
        ("rgb7", 16, 16, 3, 32, 7, 7, 2),
        ("oddci", 16, 16, 5, 16, 3, 3, 1),
        ("oddco", 16, 16, 16, 17, 3, 3, 1),
        ("kws1", 49, 10, 1, 64, 10, 4, 2),
    ]:
        shape = (1, ci, h, w)
        oh, ow = (h + stride - 1) // stride, (w + stride - 1) // stride
        py, px = max(0, (oh - 1) * stride + kh - h), max(0, (ow - 1) * stride + kw - w)
        pads = [py // 2, px // 2, py - py // 2, px - px // 2]
        raw = np.random.default_rng(55).integers(-31, 32, (co, kh, kw, ci), dtype="i1")
        weights = raw.transpose(0, 3, 1, 2).astype("f") / 128
        nodes = [helper.make_node("Conv", ["x", "w"], ["y"], strides=[stride] * 2, pads=pads)]
        model = fixture(folder / (name + ".onnx"), shape, (1, co, oh, ow), nodes, weights)
        data = np.random.default_rng(123).uniform(-6, 6, shape).astype("f")
        yield name, model, data, calibrate(model, data), None


def scale(value, mul, shift):
    product = value * mul
    return np.sign(product) * ((np.abs(product) + (1 << shift) // 2) >> shift)


def check_tail(raw, model, step, image):
    """Compute in logical OIHW order, ignoring storage padding."""
    w = numpy_helper.to_array(model.graph.initializer[0])
    co, ci, kh, kw = w.shape
    x = np.frombuffer(image, "i1").reshape(step["hin"], step["win"], -1)[..., :ci]
    top, bottom, left, right = step["pads"]
    x = np.pad(x.astype("i8") - step["zx"], ((top, bottom), (left, right), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(0, 1))
    stride = step["stride"]
    w = w / step["weight_scales"][:co, None, None, None]
    w = np.trunc(w + 0.5 * np.sign(w)).astype("i8")
    acc = np.einsum("hwcij,ocij->hwo", windows[::stride, ::stride], w)
    bias, mul, shift = step["qparams"][:co].T
    expected = np.clip(scale(acc + bias, mul, shift) + step["zy"], -128, 127)
    np.testing.assert_array_equal(expected, raw["y"])


def check_binary(raw, model, step, tensors):
    """Broadcast the logical operands in ONNX order, before any LUT rewrites."""
    (node,) = [n for n in model.graph.node if n.op_type in EW_MODES]
    a, b = node.input
    x, r = raw[a], raw[b]
    tx, tr, ty = tensors[a], tensors[b], tensors["y"]
    zx, zr, zy = tx["zero"], tr["zero"], ty["zero"]
    lm, ls, rm, rs = step["scales"]
    if node.op_type in ("Min", "Max"):
        # Compare real inputs first. Monotone output quantization must commute.
        xv, rv = (x - zx) * tx["scale"], (r - zr) * tr["scale"]
        v = (np.minimum if node.op_type == "Min" else np.maximum)(xv, rv) / ty["scale"]
        expected = np.sign(v) * np.floor(np.abs(v) + 0.5)
    elif node.op_type == "Mul":
        expected = scale((x - zx) * (r - zr), lm, ls)
    else:
        if x.shape != raw["y"].shape:
            lm, ls, rm, rs = rm, rs, lm, ls
        expected = scale(x - zx, lm, ls)
        expected = expected + (-1 if node.op_type == "Sub" else 1) * scale(r - zr, rm, rs)
    expected = np.clip(expected + zy, -128, 127)
    if model.graph.node[-1].op_type == "Relu":
        assert step["flags"] & F_RELU
        expected = np.maximum(expected, zy)
    np.testing.assert_array_equal(expected, raw["y"])


def run(folder, runner, name, model, data, ranges, mask):
    steps, tensors, x, outputs = lower(model, ranges)
    pack = compile_ir(steps, tensors, x, outputs)
    assert not pack["params2"]
    if mask is not None:
        last = steps[-1]
        assert last["code"] in (ADD, MUL, EW) and last["pads"][0] >> 3 == mask
    image = quantize_input(data, tensors[x]["scale"], tensors[x]["zero"])
    cmd = folder / (name + ".cmd")
    cmd.write_bytes(pack["commands"])
    cmd.with_suffix(".cmd.params").write_bytes(pack["params"])
    cmd.with_suffix(".cmd.rgbx").write_bytes(image)
    path = cmd.with_suffix(".reference.tensors")
    proc = subprocess.run(
        [runner, cmd, cmd.with_suffix(".cmd.params"), "-", cmd.with_suffix(".cmd.rgbx"), path],
        check=True,
        capture_output=True,
        env=dict(os.environ, TN_MODEL_STATS="1"),
    )
    status, index, reads, writes = map(int, proc.stderr.split())
    trace = path.read_bytes()
    assert status == 2 and index + 1 == len(steps) and len(trace) == writes * 4
    (out,) = pack["outputs"]
    offset = out["address"] - BASE
    gold = proc.stdout[offset : offset + out["bytes"]]
    assert trace.endswith(gold)
    cmd.with_suffix(".gold").write_bytes(gold)
    raw, pos = {}, 0
    for key in [x] + [s["y"] for s in steps]:
        _, c, h, w = tensors[key]["shape"]
        n = h * w * ((c + 3) // 4 * 4)
        buf = image if key == x else trace[pos : pos + n]
        raw[key] = np.frombuffer(buf, "i1").reshape(h, w, -1)[..., :c].astype("i8")
        if key != x:
            pos += n
    assert pos == len(trace)
    if model.graph.node[0].op_type == "Conv" and len(steps) == 1:
        check_tail(raw, model, steps[0], image)
        if data.shape[1] % 4:
            # Physical pads may be nonzero after an upstream LUT. Poison
            # every unused lane and require the same logical convolution.
            poison = np.frombuffer(image, "i1").reshape(*data.shape[2:], -1).copy()
            poison[..., data.shape[1] :] = -128 if tensors[x]["zero"] != -128 else 127
            with tempfile.TemporaryDirectory() as tmp:
                src, dst = Path(tmp) / "image", Path(tmp) / "trace"
                src.write_bytes(poison.tobytes())
                subprocess.run(
                    [runner, cmd, cmd.with_suffix(".cmd.params"), "-", src, dst],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                assert dst.read_bytes() == trace
    else:
        check_binary(raw, model, steps[-1], tensors)
        if name.endswith("_left"):
            assert np.unique(raw["x"]).size == 256
            assert steps[-2]["table"] == bytes(range(255, -1, -1))
            assert steps[-2]["zy"] == -1 - tensors[x]["zero"]
    return dict(
        case=name,
        command_count=len(steps),
        ops=" ".join(OP_NAMES[s["code"]] for s in steps),
        params_B=len(pack["params"]),
        read_words=reads,
        write_words=writes,
        out_B=len(gold),
    )


def check_wide_add(folder, runner):
    """Each scaled input fits INT32, while a pair of maxima needs a wider sum."""
    data = np.array([0, 1, 1, 0], dtype="f").reshape(1, 4, 1, 1)
    nodes = [
        helper.make_node("Add", ["x", "x"], ["sum"]),
        helper.make_node("Clip", ["sum", "", "w"], ["y"]),
    ]
    # Keep the guard separate from the board benchmark set.
    guards = folder / "guards"
    guards.mkdir(exist_ok=True)
    model = fixture(guards / "wide_add.onnx", data.shape, data.shape, nodes, np.array(1.8e-7, dtype="f"))
    result = run(guards, runner, "wide_add", model, data, calibrate(model, data), 0)
    assert result["ops"] == "ADD"
    assert (guards / "wide_add.gold").read_bytes() == bytes([128, 127, 127, 128])


def check_guards(folder):
    def reject(name, reason, **changes):
        model = load_model(folder / (name + ".onnx"))
        ranges = {key: (-8.0, 127.0 / 16) for key in shapes(model)}
        steps, tensors, x, outputs = lower(model, ranges)
        step = steps[-1]
        if changes.pop("bad_lane", False):
            step["weights"][0, 5] = 1
        if changes.pop("bad_domain", False):
            tensors[step["rhs"]]["scale"] *= 2
        step.update(changes)
        try:
            compile_ir(steps, tensors, x, outputs)
        except ValueError as exc:
            if reason not in str(exc):
                raise
        else:
            raise AssertionError(f"Missing descriptor guard: {reason}")

    reject("ew_add_1", "broadcast flags", pads=(16, 0, 0, 0))
    reject("ew_add_1", "reserved bits", pads=(64, 0, 0, 0))
    reject("ew_sub_2", "shifts", scales=(1, 32, 1, 0))
    reject("ew_sub_2", "overflow", scales=(2**31 - 1, 0, 1, 0))
    reject("ew_mul_7", "reserved scales", scales=(1, 0, 0, 1))
    reject("ew_min_4", "identical quantization", bad_domain=True)
    reject("ew_max_2", "unit scaling", scales=(1, 1, 0, 0))
    reject("oddci", "padded input lane", bad_lane=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/compiler/elementwise"))
    folder = parser.parse_args().out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    runner = folder / "reference_runner"
    build_reference(runner, "cc")
    rows = []
    for group in (gates, grid, tails):
        rows.extend(run(folder, runner, *args) for args in group(folder))
    assert len(rows) == 59
    check_guards(folder)
    check_wide_add(folder, runner)
    with (folder / "ew.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("PASS 7 PTQ graphs, 40 binary masks, 7 reversed SUB, 5 channel tails and wide ADD")


if __name__ == "__main__":
    main()
