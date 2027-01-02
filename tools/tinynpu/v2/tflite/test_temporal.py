"""Check even and dilated temporal kernels, channel padding and row boundaries."""

import unittest

import numpy as np

from ..cmodel.replay import replay
from . import compiler, package
from .elementwise import _Model


def _bias(b, values):
    quant = b.make("QuantizationParameters", Scale=b.array([1 / 256], "<f4"), ZeroPoint=b.array([0], "<i8"))
    b.buffers.append(b.make("Buffer", Data=b.b.CreateByteVector(values.tobytes())))
    b.tensors.append(
        b.make(
            "Tensor",
            Type=compiler.TensorType.INT32,
            Buffer=len(b.buffers) - 1,
            Shape=b.array(values.shape),
            Quantization=quant,
        )
    )
    return len(b.tensors) - 1


def _fixture(rows, width, channels=(6, 4)):
    rng = np.random.default_rng(912)
    b = _Model()
    x = src = b.tensor((1, rows, width, 1), (1 / 16, -17))
    cin = 1
    for i, cout in enumerate(channels):
        k = 8 if i == 0 else 5
        kernel = rng.integers(-3, 4, size=(cout, 1, k, cin), dtype="i1")
        w = b.tensor(kernel.shape, (1 / 16, 0), kernel)
        y = b.tensor((1, rows, width, cout), (1 / 16, 27))
        bias = _bias(b, rng.integers(-64, 64, cout, dtype="<i4"))
        b.op(
            "CONV_2D",
            [x, w, bias],
            y,
            "Conv2DOptions",
            version=3,
            Padding=compiler.Padding.SAME,
            StrideW=1,
            StrideH=1,
            DilationWFactor=i + 1,
            FusedActivationFunction=compiler.ActivationFunctionType.RELU if i == 0 else 0,
        )
        x, cin = y, cout
    return b.finish([src], x), x


class TemporalTest(unittest.TestCase):
    def test_c_replay(self):
        for rows, width in ((1, 256), (4, 512), (3, 896)):
            with self.subTest(rows=rows, width=width):
                data, output = _fixture(rows, width)
                m, g, nodes = compiler.graph(data)
                row = {}
                p = compiler.lower(m, g, nodes, row)
                self.assertEqual(row["flags"]["temporal_convs"], 2)
                self.assertEqual([(s["cin"], s["cout"]) for s in p.steps], [(16, 24), (24, 16)])
                src = package._wire(g, p.image)
                dst = package._wire(g, output)
                x = np.random.default_rng(8).integers(-128, 128, src["shape"], dtype="i1")
                _, outputs, _ = replay(p, package._pack(x, src))
                actual = package._unpack(outputs[0], dst)
                result = package._compare(data, x, {output: actual})
                self.assertEqual(result[str(output)]["different"], 0)

    def test_reject_unpacked_output_and_partial_groups(self):
        for width, channels in ((512, (6,)), (513, (6, 4)), (900, (6, 4))):
            with self.subTest(width=width, channels=channels), self.assertRaises(ValueError):
                raw, _ = _fixture(1, width, channels)
                compiler.lower(*compiler.graph(raw), {})


if __name__ == "__main__":
    unittest.main()
