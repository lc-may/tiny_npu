"""Synthetic TFLite tests for channel-first regions and spatial reflection."""

import unittest

import numpy as np
from ethosu.vela.tflite.MirrorPadMode import MirrorPadMode

from . import compiler, layout, package
from .elementwise import _Model


def _fixture(hwc, pads, mode, *, folded=False, bad=None):
    model = _Model()
    domain = (0.125, 0)
    dims = (1, *hwc)
    image = x = model.tensor(dims, domain)

    def const(data):
        data = np.array(data, dtype="<i4")
        return model.tensor(data.shape, None, data)

    def mirror(src, spec):
        shape = tuple(np.array(dims) + np.sum(spec, axis=1))
        y = model.tensor(shape, domain)
        model.op("MIRROR_PAD", [src, const(spec)], y, "MirrorPadOptions", Mode=mode)
        return y, shape

    top, bottom, left, right = pads
    spec = [(0, 0), (top, bottom), (left, right), (0, 0)]
    if folded:
        order = (0, 3, 1, 2)
        dims = tuple(dims[j] for j in order)
        spec = [spec[j] for j in order]
        first = model.tensor(dims, domain)
        model.op("TRANSPOSE", [image, const(order)], first)
        # A mirror with no padding gives the residual a distinct buffer.
        branch, _ = mirror(first, [(0, 0)] * 4)
        x = model.tensor(dims, domain)
        model.op("ADD", [branch, image if bad == "mixed" else first], x, "AddOptions")
        if bad == "consumer":
            extra = model.tensor(dims, domain)
            model.op("RELU", [first], extra)
    y, shape = mirror(x, spec)
    if folded:
        order = (0, 3, 2, 1) if bad == "perm" else (0, 2, 3, 1)
        out = model.tensor(tuple(shape[j] for j in order), (0.25, 0) if bad == "scale" else domain)
        model.op("TRANSPOSE", [y, const(order)], out)
        if bad != "expose":
            y = out
    return model.finish([image], y)


class LayoutTest(unittest.TestCase):
    def _compare(self, hwc, pads, mode, folded=False):
        data = _fixture(hwc, pads, mode, folded=folded)
        graph = compiler.graph(data)
        g = graph[1]
        row = {}
        program = compiler.lower(*graph, row)
        self.assertFalse(row["cpu"])
        self.assertEqual(row["flags"].get("transpose_folded", 0), 2 if folded else 0)
        self.assertEqual(row["flags"]["mirror_pad"], 2 if folded else 1)
        self.assertEqual(program.head, g.Outputs(0))
        sample = np.random.default_rng(42).integers(-128, 128, size=(1, *hwc), dtype="i1")
        physical = package._pack(sample, package._wire(g, g.Inputs(0)))
        _, raw, _ = package._replay(program, physical)
        actual = package._unpack(raw[0], package._wire(g, program.head))
        comparison = package._compare(data, sample, {program.head: actual})
        self.assertEqual(comparison[str(program.head)]["different"], 0)

    def test_reflected_rectangles(self):
        for hwc in ((4, 7, 3), (5, 6, 7), (6, 140, 12)):
            with self.subTest(hwc=hwc):
                self._compare(hwc, (1, 3, 2, 4), MirrorPadMode.REFLECT)

    def test_symmetric_repeats_edge(self):
        self._compare((1, 3, 6), (1, 1, 3, 0), MirrorPadMode.SYMMETRIC)

    def test_row_pitch_above_signed_16_bits(self):
        self._compare((2, 160, 832), (1, 0, 0, 1), MirrorPadMode.REFLECT)

    def test_residual_and_output_layout(self):
        self._compare((5, 7, 6), (1, 2, 0, 3), MirrorPadMode.REFLECT, folded=True)

    def test_reject_unsafe_transposes_even_when_shapes_match(self):
        for bad in ("perm", "scale", "expose", "mixed", "consumer"):
            data = _fixture((4, 4, 4), (1, 1, 1, 1), MirrorPadMode.REFLECT, folded=True, bad=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                layout.normalize_layout(*compiler.graph(data))

    def test_reject_out_of_range_padding(self):
        for pads in ((4, 0, 0, 0), (0, 0, -1, 0), (0, 0, 0, 7)):
            with self.subTest(pads=pads), self.assertRaises(ValueError):
                layout.mirror_moves(4, 7, 3, pads, MirrorPadMode.REFLECT)


if __name__ == "__main__":
    unittest.main()
