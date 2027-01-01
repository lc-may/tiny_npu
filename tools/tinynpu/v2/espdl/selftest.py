"""Exercise ESP-DL packing, split output reconstruction and optional real-model CLI runs."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from ..codegen import inspect_package
from . import package, weights
from .reader import Graph, Node, load


def _reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted invalid data")


def _filters():
    """Enumerate bytes in exporter order independently of the decoder's reshape."""
    rng = np.random.default_rng(42)
    for op in ("Conv", "DW", "Gemm", "MatMul"):
        for outputs in (3, 15, 16, 19, 32, 35):
            dw = op == "DW"
            group = outputs if dw else 1
            h, w = (2, 3) if op in ("Conv", "DW") else (1, 1)
            ci = 1 if dw else 5
            source = rng.integers(-128, 128, (outputs, h, w, ci), dtype=np.int8)
            stream = []
            for first in range(0, outputs, 16):
                block = source[first : first + 16].reshape(-1, h * w * ci)
                if len(block) == 16 or dw:
                    for k in range(block.shape[1]):
                        stream.extend(block[:, k])
                else:
                    for row in block:
                        stream.extend(row)
            shape = (h, w, outputs, ci) if dw else (h, w, ci, outputs)
            if op == "MatMul":
                shape = (ci, outputs)
            graph = Graph(
                shapes={"x": (1, ci * group), "y": (1, outputs)},
                dtypes={"x": "int8", "y": "int8"},
                constants={"w": np.array(stream).reshape(shape), "b": np.arange(outputs, dtype=np.int32)},
                exponents={"x": (-3,), "w": (-7,) * outputs, "b": (-10,) * outputs},
            )
            node = Node("Conv" if dw else op, "test", ["x", "w"], ["y"], {"group": group, "quant_type": "S8"})
            decode = getattr(weights, node.op.lower())
            if op == "MatMul":
                np.testing.assert_array_equal(decode(graph, node), source[:, 0, 0])
                continue
            np.testing.assert_array_equal(decode(graph, node)[1], np.zeros(outputs, dtype=np.int32))
            node.inputs.append("b")
            result = decode(graph, node)
            np.testing.assert_array_equal(result[0], source if node.op == "Conv" else source[:, 0, 0])
            np.testing.assert_array_equal(result[1], graph.constants["b"])
            graph.exponents["b"] = (-9,)
            _reject(decode, graph, node)


def _split():
    """Six OCR shards including a 506-of-508 channel tail, in permuted order."""
    expected = np.random.default_rng(17).integers(-128, 128, (1, 40, 6906), dtype=np.int8)
    pieces = []
    for start in (6400, 2560, 0, 3840, 5120, 1280):
        values = expected[..., start : start + 1280]
        width = values.shape[-1]
        data = np.pad(values, ((0, 0), (0, 0), (0, -width % 4)), constant_values=-111)
        head = dict(
            name="Add.107",
            shape=expected.shape,
            physical_shape=data.shape,
            channels=width,
            offset=start,
            bytes=data.nbytes,
        )
        pieces.append((head, data.tobytes()))
    heads = [head for head, _ in pieces]
    raw = b"".join(data for _, data in pieces)
    manifest = dict(outputs=heads)
    actual = package.unpack_outputs(manifest, raw)
    np.testing.assert_array_equal(actual["Add.107"], expected)
    _reject(package.unpack_outputs, manifest, raw[:-1])
    _reject(package.unpack_outputs, manifest, raw + b"\0")
    for start in (6399, 6401):
        invalid = [dict(heads[0], offset=start), *heads[1:]]
        _reject(package.unpack_outputs, dict(outputs=invalid), raw)
    _reject(package.unpack_outputs, dict(outputs=heads[1:]), raw[heads[0]["bytes"] :])


def _cli(upstream, tmp):
    # Exercise both single-model headers and the .dl suffix with one real
    # unencrypted FlatBuffer. Do not rely on a specific filename extension.
    source = upstream / "models/human_face_detect/models/s3/human_face_detect_mnp_s8_v1.espdl"
    raw = source.read_bytes()
    assert raw[:4] == b"EDL2"
    dl = tmp / "input.dl"
    for bad in (b"unknown", raw[:-32], raw[:4] + b"\1\0\0\0" + raw[8:]):
        dl.write_bytes(bad)
        _reject(load, dl)
    dl.write_bytes(b"EDL1" + raw[4:12] + raw[16:])
    assert load(dl).metadata["container"] == "EDL1"
    cases = (
        ("human_face_detect/models/p4/human_face_detect_mnp_s8_v1.espdl", "example"),
        ("human_face_detect/models/s3/human_face_detect_mnp_s8_v1.espdl", "zeros"),
        ("pp_ocr_v6/models/p4/pp_ocr_v6_rec_s8.espdl", "npy"),
    )
    for relative, mode in cases:
        path = upstream / "models" / relative
        folder = tmp / mode
        args = [sys.executable, "-B", "-m", "tools.tinynpu.v2"]
        if mode == "zeros":
            args[-1] += ".espdl"
            path = dl
            args.extend(["--target", "s3"])
        else:
            args.append("espdl")
        args.extend([path, "--out", folder])
        if mode == "example":
            args.extend(["--example-root", upstream])
        if mode == "npy":
            graph = load(path)
            shape = graph.shapes[graph.inputs[0]]
            feed = np.random.default_rng(17).integers(-128, 128, shape, dtype=np.int8)
            np.save(tmp / "feed.npy", feed)
            args.extend(["--input", tmp / "feed.npy"])
        subprocess.run(args, check=True)
        info = inspect_package(folder)
        if mode == "zeros":
            original = package.compile_file(source, tmp / "original")
            assert original["artifact_sha256"]["model.cmd"] == info["artifact_sha256"]["model.cmd"]
            assert original["artifact_sha256"]["model.params"] == info["artifact_sha256"]["model.params"]
            assert original["artifact_sha256"]["sample_0.gold"] == info["artifact_sha256"]["sample_0.gold"]
        gold = folder / "sample_0.gold"
        heads = package.unpack_outputs(info, gold.read_bytes())
        for name, array in heads.items():
            if sha256(array.tobytes()).hexdigest() != info["espdl"]["outputs"][name]["tiny_sha256"]:
                raise AssertionError(f"{name}: reconstructed output mismatch")
        if mode == "npy" and (len(info["outputs"]) != 6 or heads["Add.107"].shape != (1, 40, 6906)):
            raise AssertionError("Expected six OCR shards for one logical output")
        if sum(s["bytes"] for s in info["steps"]) != (folder / "sample_0.reference.tensors").stat().st_size:
            raise AssertionError("Invalid trace boundaries")
        # Only corrupt the temporary test copy.
        gold.write_bytes(gold.read_bytes()[:-1])
        _reject(inspect_package, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream", type=Path, help="also test three native models in a local ESP-DL checkout"
    )
    args = parser.parse_args()
    _filters()
    _split()
    if args.upstream:
        with tempfile.TemporaryDirectory(prefix="tn2-espdl-test-") as tmp:
            _cli(args.upstream, Path(tmp))
    print("ESP-DL self-test passed")


if __name__ == "__main__":
    main()
