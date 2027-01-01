"""Exhaust signed INT8 pairs and replay ResNet8's global AveragePool2D.

The whole-network variant uses the original upstream arithmetic, so only the
standalone operators use LiteRT directly as golden outputs. The modified graph
is checked independently against the unfused NumPy gap_raw replay.
"""

import argparse
import json
from pathlib import Path
import tempfile

from ai_edge_litert.interpreter import Interpreter, OpResolverType
import numpy as np
from ethosu.vela.tflite.Padding import Padding

from evaluation.npu.v2.design.ped_tflite import Graph
from evaluation.npu.v2.design.rounding import program, replay, rounded
from sdk.app.u55_models.tools.audit import graph
from tools.tinynpu.v1.abi import A, B, BASE, DESC_FIELDS, GAP
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.graph.reductions import compile_reduction
from tools.tinynpu.v2.isa import decode, encode
from . import pruned, suite


KIND = "AVERAGE_POOL_2D"


def interpreter(data):
    net = Interpreter(
        model_content=data,
        experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
    )
    net.allocate_tensors()
    return net


def pairs():
    g = Graph()
    x = g.tensor("x", (1, 1, 2, 1024), 0.125, zp=-128)
    y = g.emit(
        KIND,
        [x],
        "y",
        (1, 1, 1, 1024),
        0.125,
        "Pool2DOptions",
        zp=-128,
        Padding=Padding.VALID,
        FilterHeight=1,
        FilterWidth=2,
        StrideH=1,
        StrideW=1,
    )
    net = interpreter(g.finish([y]))
    stream, _ = compile_reduction(KIND, (1, 2, 1024), zero=-128)
    for i in range(64):
        index = np.arange(i * 1024, (i + 1) * 1024)
        data = np.stack((index >> 8, index & 255)).astype(np.int8)
        net.set_tensor(x, data.reshape(1, 1, 2, 1024))
        net.invoke()
        expected = net.get_tensor(y).ravel()
        np.testing.assert_array_equal(expected, rounded(data.sum(axis=0), 2))
        yield f"avg_pair_{i:02d}", stream, b"", data.tobytes(), expected.tobytes()


def resnet():
    data, _, _, steps = program("resnet8")
    net = interpreter(data)
    _, g, ops = graph(data)
    (pool,) = (op for kind, op in ops if kind == KIND)
    src, dst = pool.Inputs(0), pool.Outputs(0)
    tx, ty = (g.Tensors(i) for i in (src, dst))
    qx, qy = tx.Quantization(), ty.Quantization()
    zero = qx.ZeroPoint(0)
    if (
        tuple(tx.ShapeAsNumpy()) != (1, 8, 8, 64)
        or tuple(ty.ShapeAsNumpy()) != (1, 1, 1, 64)
        or zero != -128
        or zero != qy.ZeroPoint(0)
        or qx.Scale(0) != qy.Scale(0)
    ):
        raise ValueError("Unexpected ResNet8 pooling domain")
    stream, _ = compile_reduction(KIND, (8, 8, 64), zero=zero)
    folder = suite.P1 / "v2_benchmark"
    plan = json.loads((folder / "plan.json").read_text())
    cases = [c for c in plan["cases"] if c["name"].startswith("resnet8__")]
    if len(cases) != 3:
        raise ValueError("Expected three public ResNet8 samples")
    for case in cases:
        key = case["name"].split("__")[1]
        image = suite.contents(folder, case["image"])
        rgbx = np.frombuffer(image, np.int8).reshape(32, 32, 4)
        net.set_tensor(net.get_input_details()[0]["index"], np.ascontiguousarray(rgbx[None, :, :, :3]))
        net.invoke()
        values, expected = net.get_tensor(src), net.get_tensor(dst)
        np.testing.assert_array_equal(expected.ravel(), rounded(values.sum(axis=(0, 1, 2)), 64))
        yield "avg_layer_" + key, stream, b"", values.tobytes(), expected.tobytes()

        # Replace just GAP. Preserve FC's input domain and all other descriptors.
        ds = list(DESC_FIELDS.iter_unpack(decode(suite.contents(folder, case["cmd"]))))
        (idx,) = (i for i, d in enumerate(ds) if d[0] & 255 == GAP)
        d = ds[idx]
        replacement, _ = compile_reduction(KIND, d[6:9], zero=zero, x=d[1], y=d[3])
        ds[idx] = DESC_FIELDS.unpack(decode(replacement))
        if ds[idx][:16] != d[:16] or ds[idx][20:] != d[20:] or ds[-1][3] != B:
            raise ValueError("Expected an offset-only rewrite")
        cmd = encode(b"".join(DESC_FIELDS.pack(*row) for row in ds))
        params = suite.contents(folder, case.get("params") or case["resident"]["params"])
        gold = list(replay(steps, rgbx, "gap_raw"))[-1].tobytes()
        yield "avg_net_" + key, cmd, params, image, gold


def prepare(name):
    dst = suite.P1 / suite.checked_name(name)
    if not name.startswith("v2_") or dst.exists() or dst.is_symlink():
        raise ValueError("Choose a new v2_ suite name")
    for options in (dict(axes=0), dict(output_zero=1), dict(shift=1), dict(multiplier=0)):
        try:
            compile_reduction(KIND, (8, 8, 64), **options)
        except ValueError:
            continue
        raise ValueError(f"Expected rejection of {options}")
    plan = dict(target=TARGET, abi=ABI_ID, cases=[])
    with tempfile.TemporaryDirectory() as build, tempfile.TemporaryDirectory(dir=suite.P1) as tmp:
        reference = pruned.build_reference(build)
        root = Path(tmp)
        for source in (pairs, resnet):
            for key, cmd, params, data, gold in source():
                trace, result = pruned.replay(reference, cmd, params, data)
                if trace[-1] != gold:
                    raise ValueError(f"{key}: C model mismatch")
                item = dict(
                    name=key,
                    count=len(trace),
                    words=len(cmd) // 4,
                    cmd=suite.packet(root, key + ".cmd", suite.LIST, cmd),
                    image=suite.packet(root, key + ".image", A - BASE, data),
                    heads=[dict(address=B, bytes=len(gold), stride=0)],
                    read_words=result.reads,
                    write_words=result.writes,
                )
                if params:
                    item["params"] = suite.packet(root, key + ".params", 0, params)
                (root / (key + ".gold")).write_bytes(gold)
                suite.bind(root, plan, item)
                plan["cases"].append(item)
        (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        root.rename(dst)
    print(f"C PASS {len(plan['cases'])} cases including 65536 pairs, 3 ResNet8 pools and 3 full graphs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", default="v2_avgpool")
    prepare(parser.parse_args().suite)
