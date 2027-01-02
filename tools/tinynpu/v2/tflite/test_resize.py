"""Offline checks of half-pixel bilinear interpolation and edge replication."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import compiler
from .elementwise import _Model
from .package import _compare, compile_file, infer


def _fixture(shape, zero, *, align=False, half=True, output_zero=None):
    b = _Model()
    _, h, w, ch = shape
    x = b.tensor(shape, (0.15, zero))
    size = b.tensor((2,), None, np.array([2 * h, 2 * w], dtype="<i4"))
    y = b.tensor((1, 2 * h, 2 * w, ch), (0.15, zero if output_zero is None else output_zero))
    b.op(
        "RESIZE_BILINEAR",
        [x, size],
        y,
        "ResizeBilinearOptions",
        version=3,
        HalfPixelCenters=half,
        AlignCorners=align,
    )
    return b.finish([x], y), y


class ResizeTest(unittest.TestCase):
    def check_replay(self, x, zero, *, half=True):
        data, output = _fixture(x.shape, zero, half=half)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, sample, package = root / "resize.tflite", root / "x.npy", root / "out"
            source.write_bytes(data)
            np.save(sample, x)
            info = compile_file(source, package, sample, max_error=0)
            self.assertEqual(info["format"], "npu_v2")
            self.assertEqual(info["tflite"]["flags"].get("half_pixel_dw", 0), int(half))
            fresh = np.bitwise_not(x)
            self.assertEqual(_compare(data, fresh, infer(package, fresh))[str(output)]["different"], 0)
            return infer(package, x)[output]

    def test_all_signed_sums(self):
        # Encode each possible numerator 9*a+3*b+3*c+d into an independent
        # 2x2 patch. Position (1,1) of its 4x4 output has exactly these taps.
        sums = np.arange(-2048, 2033)
        remaining = sums + 2048
        codes = np.zeros((4, 4096), dtype="i1")
        for row, weight in zip(codes, (9, 3, 3, 1)):
            part = np.minimum(remaining // weight, 255)
            remaining -= weight * part
            row[: len(sums)] = part - 128
        self.assertFalse(remaining.any())
        x = codes.reshape(2, 2, 8, 8, 64).transpose(2, 0, 3, 1, 4).reshape(1, 16, 16, 64)
        y = self.check_replay(x, -128)[0, 1::4, 1::4, :].ravel()
        np.testing.assert_array_equal(y[: len(sums)], np.sign(sums) * ((np.abs(sums) + 8) // 16))

    def test_edges_and_channels(self):
        rng = np.random.default_rng(901)
        for h, w, ch, zero in ((1, 1, 3, 5), (6, 6, 64, -9), (13, 13, 128, -128), (32, 32, 24, 24)):
            with self.subTest(h=h, w=w):
                x = rng.integers(-128, 128, (1, h, w, ch), dtype="i1")
                y = self.check_replay(x, zero)
                np.testing.assert_array_equal(y[:, 0, 0], x[:, 0, 0])
                np.testing.assert_array_equal(y[:, -1, -1], x[:, -1, -1])

    def test_asymmetric_still_native(self):
        x = np.arange(-24, 24, dtype="i1").reshape(1, 3, 4, 4)
        self.check_replay(x, -9, half=False)

    def test_reject_wrong_domain_or_geometry(self):
        for options in (dict(align=True), dict(output_zero=3)):
            with self.subTest(options=options):
                data, _ = _fixture((1, 4, 4, 4), -9, **options)
                with self.assertRaises(ValueError):
                    compiler.lower(*compiler.graph(data), {})


if __name__ == "__main__":
    unittest.main()
