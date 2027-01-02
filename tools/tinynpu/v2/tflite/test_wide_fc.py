"""Check wide FC rows, asymmetric inputs, and the center-pixel gather in v2 C."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import compiler
from .elementwise import _Model
from .package import _compare, compile_file, infer


def _fixture(shape, rows):
    k = int(np.prod(shape)) // rows
    b = _Model()
    x = b.tensor(shape, (1 / 16, -9))
    target = (1, rows, k) if rows > 1 else (1, k)
    dims = b.tensor((len(target),), None, np.array(target, dtype="<i4"))
    flat = b.tensor(target, (1 / 16, -9))
    # Dense weights exercise every input and the last four entries. The
    # first output detects accidental truncation at a zero-padded tile edge.
    weights = np.random.default_rng(7).integers(-3, 4, (10, k), dtype="i1")
    weights[0, :] = 0
    weights[0, -1] = 127
    kernel = b.tensor(weights.shape, (1 / 64, 0), weights)
    output = b.tensor((*target[:-1], 10), (0.25, 11))
    b.op("RESHAPE", [x, dims], flat, "ReshapeOptions", version=1)
    b.op("FULLY_CONNECTED", [flat, kernel], output, "FullyConnectedOptions", version=4, KeepNumDims=rows > 1)
    return b.finish([x], output), output


class WideFCTest(unittest.TestCase):
    def test_c_replay(self):
        for shape, rows in (
            ((1, 8, 7, 64), 1),
            ((1, 4, 4, 128), 1),
            ((1, 4, 128, 24), 4),
            ((1, 3, 3, 160), 1),
        ):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as folder:
                data, output = _fixture(shape, rows)
                root = Path(folder)
                model, sample, package = root / "fc.tflite", root / "x.npy", root / "out"
                model.write_bytes(data)
                x = np.random.default_rng(11).integers(-128, 128, shape, dtype="i1")
                np.save(sample, x)
                info = compile_file(model, package, sample, max_error=0)
                self.assertEqual(info["format"], "npu_v2")
                flags = info["tflite"]["flags"]
                self.assertEqual(flags["wide_fc"], 1)
                self.assertEqual(flags["fc_single"], 1)
                self.assertEqual(
                    flags["layout_moves"],
                    1 if shape[1:3] == (3, 3) else 2 + (int(np.prod(shape)) // rows + 1279) // 1280,
                )
                x = np.bitwise_not(x)
                error = _compare(data, x, infer(package, x))[str(output)]["different"]
                self.assertEqual(error, 0)

    def test_reject_invalid_layout(self):
        for shape, message in (((1, 8, 7, 63), "interleaved"), ((1, 12, 12, 128), "geometry")):
            with self.subTest(shape=shape):
                data, _ = _fixture(shape, 1)
                with self.assertRaisesRegex(ValueError, message):
                    compiler.lower(*compiler.graph(data), {})


if __name__ == "__main__":
    unittest.main()
