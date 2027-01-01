"""Self-contained P1 invariants. No board, optional packages or work/ directory."""

from dataclasses import replace
import struct
import unittest

from .baseline import reference
from .resources import Config, bank_cost, dot_demand, transfer
from .schedule import choose, output_traffic, schedule, single_use
from .workload import ARCHIVE, decode, replay


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = replay(ARCHIVE / "workload.csv")

    def test_explicit_window_and_header_rejection(self):
        words = [0]*16
        words[0] = 0x0101100e
        words[1], words[3] = 0x30390000, 0x304d0000
        words[6:10] = [25+(6<<16), 4+(64<<16), 25+(5<<16), 0x0202]
        words[11] = 0x41 << 16
        a, = decode("kws", struct.pack("<16I", *words))
        self.assertEqual((a.kh, a.kw, a.k), (5, 2, 40))
        self.assertEqual(a.v20_cmd_B, 4*(2+7))  # D1, D3, D6..D9, D11, LAUNCH, END
        for invalid in (0x0201100e, 0x0101180e, 0x01010017):
            words[0] = invalid
            with self.assertRaises(ValueError):
                list(decode("kws", struct.pack("<16I", *words)))

    def test_bl4(self):
        self.assertEqual(transfer(128).ticks, 32+6)
        self.assertEqual(transfer(132, True).ticks, 33+14)
        self.assertEqual(transfer(16, False, 4, 8).ticks, 4+6+3)
        self.assertEqual(transfer(16, False, 4, 1024).grants, 4)
        self.assertGreater(transfer(4096).cycles(4), transfer(4096).cycles())

    def test_grant_boundaries(self):
        # Compare the analytical service count to a word-at-a-time walk
        # through the column, burst command and page_beat transitions.
        for start in (0, 3, 29, 223, 254, 255):
            for stride in (1, 2, 7, 64, 255, 256, 320):
                for count in (1, 2, 32, 33, 65, 259):
                    grants = gaps = run = 0
                    command = False
                    for i in range(count):
                        column = (start+i*stride) % 256
                        if not run:
                            grants += 1
                            command = True
                        run += 1
                        sequential = stride == 1
                        wrap = column % 4 == 3
                        if column+stride >= 256 or run == 32:
                            run = 0
                        elif i+1 < count and (not sequential or (wrap and command)):
                            gaps += 1
                        command = wrap or not sequential
                    got = transfer(count*4, False, 4, stride*4, start*4)
                    self.assertEqual((got.grants, got.ticks), (grants, count+gaps+6*grants))
        # A 64-channel output stripe holds only 16 positions per 1 KiB half.
        bus, stripes = output_traffic(0, 33, 32, 64, 64, 1024, True)
        self.assertEqual((stripes, bus.words), (3, 33*16))

    def test_ports(self):
        self.assertEqual(bank_cost(7, 13, 2, 3, 1, 1, False), (6, 5))
        for width in (5, 7, 8, 9, 112):
            for sx in (1, 2):
                for dx in (1, 2):
                    _, stall = bank_cost(width, sx*width, sx, 3, dx, 1, True)
                    self.assertEqual(stall, 0)
        fc = self.graph["mbv2"][-2]
        self.assertLessEqual(fc.macs, 8 * dot_demand(fc, Config())[0])
        dw = self.graph["mbv2"][1]
        self.assertLessEqual(dw.macs, 16 * dot_demand(dw, Config())[0])

    def test_no_fictitious_reuse(self):
        graph = self.graph["vww"]
        self.assertTrue(single_use(graph, 1))
        alias = [graph[1], graph[2], replace(graph[3], rhs=graph[1].y)]
        self.assertFalse(single_use(alias, 0))
        self.assertIsNone(choose(graph[1], Config(), local_out=True))
        # 1280 inputs require 5168 B per OC4 including scales.
        self.assertIsNone(choose(self.graph["mbv2"][-2], Config(weights=4096)))
        with self.assertRaises(ValueError):
            Config(control=1025)

    def test_end_to_end(self):
        for model, layers in self.graph.items():
            with self.subTest(model=model):
                plans = schedule(layers)
                serial = schedule(layers, Config(overlap=False))
                self.assertLessEqual(sum(p["est_cycles"] for p in plans),
                                     sum(p["est_cycles"] for p in serial))
                for i, (a, p) in enumerate(zip(layers, plans)):
                    self.assertEqual(reference(a)["v1_write_B"], a.y_bytes)
                    self.assertLessEqual(p["reserved_act_B"], 16384)
                    self.assertLessEqual(p["reserved_weight_B"], 8192)
                    self.assertGreaterEqual(p["est_cycles"], p["floor_cycles"])
                    data = sum(p[k] for k in ("x_B", "wq_B", "rhs_B", "y_B"))
                    self.assertGreaterEqual(p["dma_cycles"], data//4 + 6*p["grants"])
                    self.assertGreaterEqual(p["est_cycles"], p["dma_cycles"]+p["setup_cycles"])
                    if a.op == "GAP":
                        self.assertGreaterEqual(p["reserved_act_B"], 4*a.co)
                    if not a.vector:
                        self.assertLessEqual(p["oc"]*4, p["reserved_out_B"]//2)
                    self.assertGreaterEqual(p["dot_cycles"]*32, a.macs)
                    if p["local_out"]:
                        self.assertTrue(single_use(layers, i))
                        self.assertEqual((p["y_B"], plans[i+1]["x_B"]), (0, 0))
                    elif not a.vector:
                        self.assertEqual(p["y_B"], a.y_bytes)
                    if p["local_in"]:
                        self.assertGreater(i, 0)
                        self.assertTrue(plans[i-1]["local_out"])


if __name__ == "__main__":
    unittest.main()
