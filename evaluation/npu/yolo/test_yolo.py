"""Topology, lifetimes and analytic logit tests independent of the RTL."""
import struct
import unittest
from collections import Counter

from compile_yolo import Detector, OPS, SIZES, SLOTS
from decode import dfl, iou, nms, proposals
from pack_weights import interleave


class YoloTests(unittest.TestCase):
    def test_fused_silu(self):
        for version in (5, 8, 11):
            for fused3 in (False, True):
                args = (version, 224, .35, 1, fused3, True)
                _, before = Detector(*args).pack()
                blob, after = Detector(*args, fuse_silu=True).pack()
                names = {n["name"] for n in before["nodes"] if n["op"] == "SILU"}
                self.assertEqual(len(before["nodes"])-len(after["nodes"]), len(names))
                self.assertEqual(before["mac"], after["mac"])
                self.assertEqual(before["params"], after["params"])
                for node, d in zip(after["nodes"], struct.iter_unpack("<16I", blob)):
                    self.assertNotEqual(node["op"], "SILU")
                    self.assertNotEqual(node["ya"], SLOTS[0])
                    active = node["name"]+".silu" in names
                    self.assertEqual(node["post"] == "SILU", active)
                    self.assertEqual(bool(d[0] & (1 << 10)), active)
                    if active:
                        self.assertIn(node["op"], ("PW", "DW", "DENSE3"))
                        self.assertEqual(d[0] & 0x300 | d[10] & 0xff00ff00, 0)

    def test_fused_windows(self):
        for version in (5, 8, 11):
            for size, alpha, classes in ((96, .35, 80), (224, .35, 1)):
                _, a = Detector(version, size, alpha, classes).pack()
                _, b = Detector(version, size, alpha, classes, fused3=True, pin_input=True).pack()
                def params(m):
                    return [(n["name"], n["w"], n["q"]) for n in m["nodes"] if n["w"]]
                self.assertEqual(params(a), params(b))
                self.assertEqual(a["mac"], b["mac"])
                wc = sum(n["op"] == "IM2COL3" for n in a["nodes"])
                self.assertEqual(len(a["nodes"])-len(b["nodes"]), wc)
                self.assertEqual(sum(n["op"] == "DENSE3" for n in b["nodes"]), wc)
                self.assertFalse(any(n["ya"] == SLOTS[0] for n in b["nodes"]))

    def test_oc4(self):
        self.assertEqual(interleave(bytes(range(16)), 8, 2),
                         bytes([0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15]))

    def test_graphs(self):
        for size, alpha, nc in ((32, .35, 1), (96, .35, 7), (160, .5, 20), (224, 1, 80)):
            for version in (5, 8, 11):
                net = Detector(version, size, alpha, nc)
                blob, meta = net.pack()
                mem = {SLOTS[0]: 0}
                counts = Counter()
                for n, d in zip(net.nodes, struct.iter_unpack("<16I", blob)):
                    self.assertEqual(d[0]&255, OPS[n["op"]])
                    self.assertEqual(mem[d[1]], n["x"])
                    if n["rhs"] is not None:
                        self.assertEqual(mem[d[2]], n["rhs"])
                    self.assertNotIn(d[3], d[1:3])
                    self.assertLessEqual(n["bytes"], SIZES[d[3]])
                    mem[d[3]] = n["y"]
                    if not n["name"].startswith("mb."):
                        counts[n["op"]] += 1
                self.assertEqual([mem[r["address"]] for r in meta["heads"]], net.outputs)
                self.assertEqual(counts["UP2"], 2)
                self.assertEqual(counts["MAX5"], 3)
                self.assertEqual(counts["SLICE"], 0 if version == 5 else 8)
                self.assertEqual(counts["DW"], 6 if version == 11 else 0)
                self.assertGreater(counts["IM2COL3"], 2)
                self.assertEqual([h["h"] for h in meta["heads"]], [size//s for s in (8,16,32)])
        for args in ((9, 96, .35, 1), (5, 48, .35, 1), (8, 96, .35, 0)):
            with self.assertRaises(ValueError):
                Detector(*args)

    def test_v5(self):
        head = dict(channels=20, stride=8, h=1, scale=1/16, anchors=[[2, 4]]*3)
        raw = bytes(18)+bytes([127, 127])
        found = list(proposals(5, 1, head, raw, .25))
        self.assertEqual(len(found), 3)
        self.assertEqual(found[0]["xyxy"], [3, 2, 5, 6])
        self.assertEqual(found[0]["score"], .25)
        self.assertFalse(list(proposals(5, 1, head, raw, .251)))

    def test_dfl(self):
        self.assertEqual(dfl([0]*16), 7.5)
        head = dict(channels=68, stride=8, h=5, scale=1)
        raw = bytearray([128]*(5*5*68))
        p = 12*68
        for i, k in enumerate([1, 2, 0, 1]):
            raw[p+16*i+k] = 127
        raw[p+65] = 0
        raw[p+67] = 127  # class padding must not win
        for version in (8, 11):
            found = list(proposals(version, 2, head, raw, .5))
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["xyxy"], [12, 4, 20, 28])
            self.assertEqual(found[0]["cls"], 1)
            self.assertEqual(found[0]["score"], .5)
            with self.assertRaises(ValueError):
                list(proposals(version, 2, head, raw[:-4], .5))

    def test_nms(self):
        a = dict(cls=0, score=.8, xyxy=[0, 0, 3, 3])
        b = dict(a, score=.6)
        c = dict(b, cls=1)
        self.assertEqual(iou(a["xyxy"], b["xyxy"]), 1)
        self.assertEqual(iou(a["xyxy"], [1, 0, 4, 3]), .5)
        self.assertEqual(nms([b, a, c], .45, 100), [a, c])
        self.assertEqual(nms([b, a, c], .45, 1), [a])


if __name__ == "__main__":
    unittest.main()
