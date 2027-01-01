"""Build the shape-alias ONNX suite with python -B -m dv.npu.v2.shapes."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from tools.tinynpu.v2.codegen import ABI_ID, TARGET, compile_model, inspect_package
from tools.tinynpu.v2.graph.shapes import rewrite_shapes
from . import pruned, suite


def model(nodes, source, target, constants=(), opset=17, inputs=()):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, source)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, target)
    graph = helper.make_graph(nodes, "shape_alias", [x, *inputs], [y], constants)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10)


def axes(values):
    return numpy_helper.from_array(np.asarray(values, dtype=np.int64), "axes")


def examples():
    node = helper.make_node
    weights = np.linspace(-0.3, 0.4, 20, dtype=np.float32).reshape(5, 4)
    matrix = numpy_helper.from_array(weights, "w")
    gap = node("GlobalAveragePool", ["x"], ["pooled"])
    fc = node("Gemm", ["flat", "w"], ["y"], transB=1)
    yield (
        "squeeze_fc",
        2,
        model(
            [gap, node("Squeeze", ["pooled", "axes"], ["flat"]), fc],
            [1, 4, 3, 5],
            [1, 5],
            [matrix, axes([-1, -2])],
        ),
    )
    yield (
        "squeeze_chain",
        2,
        model(
            [
                gap,
                node("Squeeze", ["pooled"], ["mid"], axes=[2]),
                node("Squeeze", ["mid"], ["flat"], axes=[-1]),
                fc,
            ],
            [1, 4, 2, 3],
            [1, 5],
            [matrix],
            opset=11,
        ),
    )
    yield (
        "expand_pw",
        1,
        model(
            [
                node("Constant", [], ["axes"], value=axes([3, 2])),
                node("Unsqueeze", ["x", "axes"], ["expanded"]),
                node("Conv", ["expanded", "w"], ["y"]),
            ],
            [1, 4],
            [1, 5, 1, 1],
            [numpy_helper.from_array(weights[:, :, None, None], "w")],
        ),
    )
    yield (
        "expand_output",
        1,
        model(
            [node("Gemm", ["x", "w"], ["flat"], transB=1), node("Unsqueeze", ["flat", "axes"], ["y"])],
            [1, 4],
            [1, 5, 1, 1],
            [matrix, axes([-2, -1])],
        ),
    )
    yield (
        "spatial_roundtrip",
        1,
        model(
            [
                node("Unsqueeze", ["x", "axes"], ["five"]),
                node("Squeeze", ["five", "axes"], ["four"]),
                node("GlobalAveragePool", ["four"], ["y"]),
            ],
            [1, 4, 3, 5],
            [1, 4, 1, 1],
            [axes([2])],
        ),
    )


def rejection_tests():
    def reject(label, graph):
        try:
            rewrite_shapes(graph)
        except ValueError:
            return
        raise AssertionError(f"Accepted invalid shape alias: {label}")

    expand = helper.make_node("Unsqueeze", ["x", "axes"], ["y"])
    squeeze = helper.make_node("Squeeze", ["x", "axes"], ["y"])
    runtime = helper.make_tensor_value_info("axes", TensorProto.INT64, [2])
    reject("runtime axes", model([expand], [1, 4], [1, 4, 1, 1], inputs=[runtime]))
    reject("dynamic batch", model([expand], ["N", 4], ["N", 4, 1, 1], [axes([2, 3])]))
    reject("duplicate axes", model([expand], [1, 4], [1, 4, 1, 1], [axes([2, -2])]))
    reject("out of range", model([expand], [1, 4], [1, 4, 1, 1], [axes([2, 4])]))
    reject("non-singleton", model([squeeze], [1, 4, 2, 1], [1, 4], [axes([2, 3])]))
    reject("wrong layout", model([expand], [1, 4], [1, 1, 1, 4], [axes([1, 2])]))
    reject("visible rank 3", model([expand], [1, 4], [1, 4, 1], [axes([2])]))
    reject("wrong declared shape", model([expand], [1, 4], [1, 5, 1, 1], [axes([2, 3])]))


def prepare(name):
    if not suite.checked_name(name).startswith("v2_"):
        raise ValueError("Choose a new v2_ suite name")
    dst = suite.P1 / name
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    rejection_tests()
    rng = np.random.default_rng(563)
    cases = []
    suite.P1.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as build, tempfile.TemporaryDirectory(dir=suite.P1) as tmp:
        reference = pruned.build_reference(build)
        root = Path(tmp)
        for label, expected, graph in examples():
            source = root / (label + ".onnx")
            data = root / (label + ".npy")
            package = root / label
            onnx.save(graph, str(source))
            shape = [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim]
            np.save(data, rng.normal(size=(3, *shape[1:])).astype(np.float32))
            compile_model(source, data, package, samples=3)
            meta = inspect_package(package)
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            if meta["command_count"] != expected or meta["onnx_sha256"] != source_hash:
                raise ValueError(f"{label}: unexpected command count or source graph")
            plan = json.loads((package / "plan.json").read_text())
            for case in plan["cases"]:
                stem = case["name"]
                key = label + "__" + stem
                item = dict(case, name=key)
                packets = {}
                for kind in ("cmd", "image", "params"):
                    part = case.get(kind) or plan.get(kind)
                    if part:
                        packets[kind] = suite.contents(package, part)
                        item[kind] = suite.packet(root, key + "." + kind, part["offset"], packets[kind])
                trace, result = pruned.replay(
                    reference, packets["cmd"], packets.get("params", b""), packets["image"]
                )
                gold = (package / (stem + ".gold")).read_bytes()
                if trace[-1] != gold:
                    raise ValueError(f"{key}: v2 C output differs from integer reference")
                item.update(read_words=result.reads, write_words=result.writes)
                (root / (key + ".gold")).write_bytes(gold)
                suite.bind(root, {}, item)
                cases.append(item)
            print(f"ONNX + C PASS {label} ({expected} launches)")
        plan = dict(target=TARGET, abi=ABI_ID, cases=cases)
        (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        root.rename(dst)
    print(f"Ready for BL4 DV and FPGA: {name} ({len(cases)} cases)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", default="v2_shapes")
    prepare(parser.parse_args().suite)
