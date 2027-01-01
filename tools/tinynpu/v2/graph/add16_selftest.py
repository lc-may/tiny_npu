"""Run python -B -m tools.tinynpu.v2.graph.add16_selftest from the repository root."""

import unittest

import numpy as np

from ...v1.abi import A, B, C, ADD, DESC, npu_header
from ..isa import decode
from .add16 import add16_scales, compile_add16


class Add16Test(unittest.TestCase):
    # INT8 ADD with zero points 0, 1x1x4, unit input scales.
    desc = DESC.pack(npu_header(ADD), A, C, B, 0, 0, 0x10001, 0x40004, 0x10001, 0, 0, 0x7F80, 1, 0, 1, 0)

    def test_decimal_half_tie(self):
        # Keeping binary64 literals gave -93 for (57,-89). LiteRT reads
        # the binary32 scales and gives -92. This search must fail closed.
        scales = (0.15, 0.2, 0.1)
        for domain in (scales, tuple(map(np.float32, scales))):
            with self.subTest(domain=domain), self.assertRaisesRegex(ValueError, "No verified ADD16"):
                compile_add16(self.desc, {0: domain})

    def test_decimal_and_stored_scales_agree(self):
        scales = (0.1, 0.2, 0.3)
        stored = tuple(map(np.float32, scales))
        stream = compile_add16(self.desc, {0: scales})
        self.assertEqual(stream, compile_add16(self.desc, {0: stored}))
        self.assertEqual(DESC.unpack(decode(stream))[12:], (1431655730, 16, 1431655730, 47))

    def test_invalid_binary32_scales(self):
        for s in (0.0, -1.0, 1e-50, 1e39, float("nan"), float("inf")):
            with self.subTest(scale=s), self.assertRaisesRegex(ValueError, "binary32"):
                add16_scales(s, s, s, 0, 0, 0)


if __name__ == "__main__":
    unittest.main()
