"""Memory safety and command bounds for skip-tensor placement."""

import unittest

from ...v1 import abi
from ...v1.memory import allocate, slot_capacities
from ..isa import MAX_LAUNCHES, decode, encode
from .placement import schedule


def _graph(shape=(1, 3, 199, 197)):
    # Three nested skips leave five large tensors live at the deepest point.
    edges = [(0, None), (1, None), (2, None), (3, None), (4, None), (5, 3), (6, 2), (7, 1)]
    steps = [
        dict(code=abi.CLIP if rhs is None else abi.ADD, x=x, rhs=rhs, y=i + 1)
        for i, (x, rhs) in enumerate(edges)
    ]
    tensors = {i: dict(shape=shape) for i in range(len(steps) + 1)}
    return steps, tensors


class PlacementTest(unittest.TestCase):
    def _check_memory(self, steps, tensors, heads, bank2):
        """Replay physical writes and inspect each operand before it is read."""
        addresses, outputs, moves = schedule(steps, tensors, 0, heads, bank2)
        self.assertEqual(len(addresses), len(steps))
        self.assertEqual(set(outputs), set(heads))
        capacities = slot_capacities(bank2)
        ram = bytearray(abi.SDRAM_SIZE)
        expected = {k: bytes([k + 1]) * abi.tensor_bytes(t) for k, t in tensors.items()}

        def slot(base, length, offset=0):
            self.assertLessEqual(offset + length, capacities[base])
            start = base - abi.BASE + offset
            return memoryview(ram)[start : start + length]

        slot(abi.A, len(expected[0]))[:] = expected[0]
        for i, (step, (x, rhs, y)) in enumerate(zip(steps, addresses, strict=True)):
            for raw in moves.get(i, ()):
                d = abi.DESC.unpack(raw)
                self.assertEqual(
                    (d[0], d[13], d[14], d[15]), (abi.npu_header(abi.SOFTMAX), 0x10001, 0x10001, 0x5357)
                )
                self.assertNotEqual(d[1], d[3])
                src = (d[2] & 0xFFFF) | ((d[10] & 0x70) << 12)
                dst = (d[2] >> 16) | ((d[10] & 0x700) << 8)
                size = (d[6] >> 16) * (d[7] & 0xFFFF)
                slot(d[3], size, dst * 4)[:] = slot(d[1], size, src * 4)
            for key, base in [(step["x"], x), (step["rhs"], rhs)]:
                if key is not None:
                    self.assertNotEqual(base, y)
                    self.assertEqual(slot(base, len(expected[key])), expected[key], f"Stale tensor {key}")
            data = expected[step["y"]]
            slot(y, len(data))[:] = data
        for key, base in outputs.items():
            self.assertEqual(slot(base, len(expected[key])), expected[key])
        return moves

    def test_nested_skips_and_unaligned_row_count(self):
        steps, tensors = _graph()
        with self.assertRaisesRegex(ValueError, "no free slot"):
            allocate(steps, tensors, 0, [8], False)
        moves = self._check_memory(steps, tensors, [8], False)
        self.assertEqual(set(moves), {2, 3, 6, 7})
        binary = b"".join(d for group in moves.values() for d in group)
        self.assertEqual(decode(encode(binary)), binary)

    def test_bank2_reserves_slot_c_tail(self):
        steps, tensors = _graph((1, 4, 140, 130))
        self.assertTrue(self._check_memory(steps, tensors, [8], True))
        steps, tensors = _graph()
        with self.assertRaisesRegex(ValueError, "no free slot"):
            schedule(steps, tensors, 0, [8], True)

    def test_multiple_outputs_pinned(self):
        steps, tensors = _graph((1, 4, 16, 16))
        self.assertFalse(self._check_memory(steps, tensors, [0, 3, 8], False))
        steps, tensors = _graph()
        with self.assertRaisesRegex(ValueError, "no free slot"):
            schedule(steps, tensors, 0, [1, 2, 3, 8], False)

    def test_launch_budget(self):
        steps, tensors = _graph()
        for i in range(len(steps), MAX_LAUNCHES):
            steps.append(dict(code=abi.CLIP, x=i, rhs=None, y=i + 1))
            tensors[i + 1] = tensors[0]
        with self.assertRaisesRegex(ValueError, "no free slot"):
            schedule(steps, tensors, 0, [MAX_LAUNCHES], False)

    def test_reject_special_commands_and_invalid_graphs(self):
        for update in (
            dict(copies=[]),
            dict(code=abi.SOFTMAX, scales=(0, 0, 0, 0x5357)),
            dict(flags=abi.F_VIEW),
            dict(device="cpu"),
            dict(y=0),
            dict(x=7),
        ):
            steps, tensors = _graph()
            steps[0].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                schedule(steps, tensors, 0, [8], False)


if __name__ == "__main__":
    unittest.main()
