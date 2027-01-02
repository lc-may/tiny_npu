"""Offline v2 C and LiteRT checks for pooling pyramids, joins and MEAN."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import compiler
from .elementwise import _Model
from .package import _compare, compile_file, infer


DOMAIN = (1 / 32, -11)


def _pool(b, x, shape, size):
    y = b.tensor(shape, DOMAIN)
    b.op(
        "MAX_POOL_2D",
        [x],
        y,
        "Pool2DOptions",
        Padding=0,
        StrideH=1,
        StrideW=1,
        FilterHeight=size,
        FilterWidth=size,
    )
    return y


def _join(b, inputs, shape, axis=-1):
    y = b.tensor(shape, DOMAIN)
    b.op("CONCATENATION", inputs, y, "ConcatenationOptions", Axis=axis)
    return y


class RoutingTest(unittest.TestCase):
    def check_replay(self, b, shape, output):
        data = b.finish([0], output)
        x = np.random.default_rng(103).integers(-128, 128, shape, dtype="i1")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, sample, package = root / "graph.tflite", root / "x.npy", root / "out"
            source.write_bytes(data)
            np.save(sample, x)
            info = compile_file(source, package, sample, max_error=0)
            self.assertEqual(info["format"], "npu_v2")
            fresh = np.bitwise_not(x)
            diff = _compare(data, fresh, infer(package, fresh))
            self.assertEqual(diff[str(output)]["different"], 0)
            return info["lowered_operators"], info["tflite"]["flags"]

    def test_pool_pyramid_reuses_stages(self):
        # The reverse order requests two already-materialized intermediate
        # results. Concatenating all three makes the alias order observable.
        for order in ((5, 9, 13), (13, 9, 5)):
            with self.subTest(order=order):
                b = _Model()
                shape = (1, 11, 15, 4)
                x = b.tensor(shape, DOMAIN)
                pooled = [_pool(b, x, shape, size) for size in order]
                output = _join(b, [x, *pooled], (1, 11, 15, 16))
                ops, flags = self.check_replay(b, shape, output)
                self.assertEqual(ops, {"MAXPOOL": 3, "CONCAT": 3})
                self.assertEqual(flags["large_maxpool"], 2)
                self.assertEqual(flags["multi_concat"], 1)
                self.assertNotIn("compact_concat", flags)

    def test_cached_pool_as_graph_output_and_operand(self):
        for shape in ((1, 12, 12, 4), (1, 1, 1, 4)):
            b = _Model()
            x = b.tensor(shape, DOMAIN)
            _pool(b, x, shape, 9)
            small = _pool(b, x, shape, 5)
            result = _pool(b, small, shape, 3) if shape[1] > 1 else small
            self.check_replay(b, shape, result)

    def test_unaligned_channel_joins(self):
        # Joining 3, 6 and 3 logical channels leaves padding at two
        # interior boundaries. The 6-channel input was itself compacted.
        b = _Model()
        shape = (1, 4, 7, 3)
        x = b.tensor(shape, DOMAIN)
        other = _pool(b, x, shape, 3)
        pair = _join(b, [other, x], (1, 4, 7, 6))
        output = _join(b, [x, pair, other], (1, 4, 7, 12), axis=3)
        ops, flags = self.check_replay(b, shape, output)
        self.assertEqual(ops, {"MAXPOOL": 1, "CONCAT": 3, "PW": 2})
        self.assertEqual(flags["compact_concat"], 2)
        self.assertEqual(flags["multi_concat"], 1)

    def test_global_mean_transpose_pw(self):
        b = _Model()
        shape = (1, 9, 13, 17)
        x = b.tensor(shape, DOMAIN)
        axes = b.tensor((2,), None, np.array([1, 2], dtype="<i4"))
        output = b.tensor((1, 17), (1 / 16, 3))
        b.op("MEAN", [x, axes], output, "ReducerOptions", KeepDims=False)
        ops, flags = self.check_replay(b, shape, output)
        self.assertEqual(ops, {"MOVE": 1, "PW": 1})
        self.assertEqual(flags["mean_move_pw"], 1)

    def test_reject_wrong_pool_radius(self):
        b = _Model()
        shape = (1, 9, 9, 4)
        x = b.tensor(shape, DOMAIN)
        output = _pool(b, x, shape, 7)
        with self.assertRaisesRegex(ValueError, "pooling pyramid"):
            compiler.lower(*compiler.graph(b.finish([x], output)), {})


if __name__ == "__main__":
    unittest.main()
