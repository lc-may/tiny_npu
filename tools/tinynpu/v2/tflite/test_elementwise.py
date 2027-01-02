"""Offline C replay and LiteRT checks for v2 INT8 lookup and pooling commands."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import compiler
from .elementwise import _Model, _mul_scale, _table
from .package import _compare, compile_file, infer


def _pool(b, kind, x, y, k, same=False):
    b.op(
        kind,
        [x],
        y,
        "Pool2DOptions",
        Padding=int(not same),
        FilterHeight=k,
        FilterWidth=k,
        StrideH=2,
        StrideW=2,
    )


class ElementwiseTest(unittest.TestCase):
    def check_model(self, b, value, output):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            raw = b.finish([0], output)
            path, sample, package = root / "graph.tflite", root / "input.npy", root / "out"
            path.write_bytes(raw)
            np.save(sample, value)
            info = compile_file(path, package, sample, max_error=0)
            self.assertEqual(info["format"], "npu_v2")
            new = np.bitwise_not(value)
            metrics = _compare(raw, new, infer(package, new))
            self.assertEqual(metrics[str(output)]["different"], 0)
            return info["tflite"]["flags"]

    def test_swish_and_leaky(self):
        x = np.arange(256, dtype="u1").view("i1").reshape(1, 8, 8, 4)
        b = _Model()
        source = b.tensor(x.shape, (0.046875, 8))
        sigmoid = b.tensor(x.shape, (1 / 256, -128))
        swish = b.tensor(x.shape, (0.028, -27))
        output = b.tensor(x.shape, (0.013, -12))
        b.op("LOGISTIC", [source], sigmoid)
        b.op("MUL", [sigmoid, source], swish, "MulOptions")
        b.op("LEAKY_RELU", [swish], output, "LeakyReluOptions", Alpha=0.2)
        flags = self.check_model(b, x, output)
        self.assertEqual(flags["swish_lut"], 1)
        self.assertEqual(flags["leaky_lut"], 1)

    def test_joint_add16(self):
        from ..graph.add16 import ADD16, _ONE, _operand, _round
        from .add_fallback import joint_scales

        # A pair of residual paths for which fixing either nearest multiplier
        # leaves one or more rounding differences.
        left = (0.18118982017040253, 7)
        right = (0.33018606901168823, 25)
        out = (0.32832348346710205, 26)
        args = (*[d[0] for d in (left, right, out)], *[d[1] for d in (left, right, out)])
        with self.assertRaises(ValueError):
            compiler.add16_scales(*args)
        lm, ls, rm, rs = joint_scales(*args)
        codes = np.arange(256, dtype="u1").view("i1").astype("i8")
        acc = _operand(codes[:, None] - left[1], lm, ls) + _operand(
            codes[None, :] - right[1], rm, rs & ~ADD16
        )
        np.testing.assert_array_equal(
            np.clip(_round(acc, _ONE) + out[1], -128, 127), _table("ADD", left, out, right)
        )

    def test_requantize_ties(self):
        b = _Model()
        x = np.arange(256, dtype="u1").view("i1").reshape(1, 8, 8, 4)
        source = b.tensor(x.shape, (0.5, 0))
        output = b.tensor(x.shape, (1.0, 0))
        b.op("QUANTIZE", [source], output, version=2)
        self.check_model(b, x, output)

    def test_affine_channels(self):
        for ci in (3, 12, 16, 19, 64):
            with self.subTest(channels=ci):
                b = _Model()
                codes = np.arange(256, dtype="u1").view("i1").reshape(1, 16, 16, 1)
                x = np.repeat(codes, ci, axis=-1)
                source = b.tensor(x.shape, (0.034, -5))
                scale = b.tensor((1, 1, 1, ci), (0.125, 1), (np.arange(ci, dtype="i1") * 7 - 11))
                mul = b.tensor(x.shape, (0.075, 2))
                bias = b.tensor((ci,), (0.25, -12), np.arange(ci, dtype="i1") * 3 - 16)
                output = b.tensor(x.shape, (0.0872, -73))
                b.op("MUL", [scale, source], mul, "MulOptions")
                b.op("ADD", [bias, mul], output, "AddOptions", FusedActivationFunction=1)
                flags = self.check_model(b, x, output)
                self.assertEqual(flags["affine_fused"], 1)

    def test_scalar_and_square(self):
        x = np.arange(256, dtype="u1").view("i1").reshape(1, 64, 4)
        b = _Model()
        source = b.tensor(x.shape, (0.03125, -7))
        scalar = b.tensor((), (0.37, 9), np.array(5, "i1"))
        mul = b.tensor(x.shape, (0.081, 15))
        output = b.tensor(x.shape, (0.125, -117))
        b.op("MUL", [source, scalar], mul, "MulOptions")
        b.op("MUL", [mul, mul], output, "MulOptions")
        flags = self.check_model(b, x, output)
        self.assertEqual(flags["constant_lut"], 1)
        self.assertEqual(flags["square_lut"], 1)

    def test_pool_border(self):
        for kind, z in (("MAX_POOL_2D", -128), ("MAX_POOL_2D", -3), ("AVERAGE_POOL_2D", -8)):
            with self.subTest(kind=kind, z=z):
                domain = (0.125, z)
                b = _Model()
                x = np.arange(-112, -32, dtype="i1").reshape(1, 5, 4, 4)
                source = b.tensor(x.shape, domain)
                spec = b.tensor((4, 2), None, np.array([[0, 0], [0, 1], [1, 1], [0, 0]], "<i4"))
                pad = b.tensor((1, 6, 6, 4), domain)
                output = b.tensor((1, 2, 2, 4), domain)
                b.op("PAD", [source, spec], pad, "PadOptions")
                _pool(b, kind, pad, output, 3)
                flags = self.check_model(b, x, output)
                self.assertEqual(flags["maxpool_pad_fused" if z == -128 else "pool_pad_dw"], 1)

    def test_local_average(self):
        for same in (True, False):
            with self.subTest(same=same):
                b = _Model()
                domain = (0.1, -32)
                x = np.arange(-50, 50, dtype="i1").reshape(1, 5, 5, 4)
                source = b.tensor(x.shape, domain)
                output = b.tensor((1, 3, 3, 4) if same else (1, 2, 2, 4), domain)
                _pool(b, "AVERAGE_POOL_2D", source, output, 2, same)
                self.assertEqual(self.check_model(b, x, output)["local_avgpool"], 1)

    def test_dynamic_channel_mul(self):
        b = _Model()
        domain = (0.125, -4)
        x = np.arange(-32, 32, dtype="i1").reshape(1, 4, 4, 4)
        source = b.tensor(x.shape, domain)
        pooled = b.tensor((1, 1, 1, 4), domain)
        output = b.tensor(x.shape, (1 / 64, 1))
        _pool(b, "MAX_POOL_2D", source, pooled, 4)
        b.op("MUL", [pooled, source], output, "MulOptions")
        self.assertEqual(self.check_model(b, x, output)["verified_mul"], 1)

    def test_all_mul_pairs(self):
        x, r, y = (0.125, -4), (0.125, 3), (1 / 64, 1)
        m, shift = _mul_scale(x, r, y, 0)
        codes = np.arange(256, dtype="u1").view("i1").astype("i8")
        p = (codes[:, None] - x[1]) * (codes - r[1]) * m
        signed = np.sign(p) * ((np.abs(p) + (1 << shift) // 2) >> shift)
        expected = np.clip(signed + y[1], -128, 127).astype("i1")
        np.testing.assert_array_equal(expected, _table("MUL", x, y, r))
        # LiteRT's two shifts round p=7 and p=-7 differently at 1/16.
        # A single symmetric hardware multiplier cannot satisfy both.
        self.assertIsNone(_mul_scale(x, r, (0.25, 1), 0))

    def test_invalid_channel_broadcast(self):
        b = _Model()
        domain = (0.25, -7)
        x = b.tensor((1, 4, 4, 4), domain)
        const = b.tensor((1, 4, 1, 1), domain, np.arange(4, dtype="i1"))
        output = b.tensor((1, 4, 4, 4), domain)
        b.op("ADD", [const, x], output, "AddOptions")
        with self.assertRaisesRegex(ValueError, "channel-wise constant"):
            compiler.lower(*compiler.graph(b.finish([x], output)), {})


if __name__ == "__main__":
    unittest.main()
