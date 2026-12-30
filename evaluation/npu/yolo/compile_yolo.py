"""Compile custom MBV2 + YOLO detectors to TinyNPU descriptors, batch 1."""
import argparse
import json
import struct
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "operators"))
from program import BASE, LIST, SLOTS, OP, graph, lower, pack8

WORK = HERE.parents[2] / "work/yolo"
OPS = dict(OP, UP2=8, CONCAT=9, SLICE=10, MAX5=11, IM2COL3=12, SILU=13, DENSE3=14)
SCRATCH = LIST + 65536
SIZES = {SCRATCH + i*65536: 65536 for i in range(10)}
SIZES.update({a: 0x140000 for a in SLOTS})
ANCHORS = [[(10, 13), (16, 30), (33, 23)], [(30, 61), (62, 45), (59, 119)],
           [(116, 90), (156, 198), (373, 326)]]


def aligned(c):
    return (c+3)//4*4


class Detector:
    """Tensor IDs are single assignment. Address assignment follows graph construction."""
    def __init__(self, version, size, alpha, classes, fused3=False, pin_input=False, fuse_silu=False):
        self.fuse_silu = fuse_silu
        self.fused3, self.pin_input = fused3, pin_input
        if version not in (5, 8, 11) or not 1 <= classes <= 80:
            raise ValueError("Expected version 5/8/11 and 1..80 classes")
        if size not in range(32, 225, 32) or not 0.35 <= alpha <= 1:
            raise ValueError("Expected size 32..224 multiple of 32, alpha 0.35..1")
        self.version, self.size, self.classes, self.alpha = version, size, classes, alpha
        self.nodes, self.shape = [], {0: (size, 3)}
        self.next_weight = BASE
        ids = {0: 0}
        features = []
        for n in lower(graph((size, alpha, 1000)), "fused"):
            if n["name"] == "head":
                break
            t = self.emit("mb."+n["name"], n["op"], ids[n["x"]], n["co"],
                          ids.get(n["rhs"]), n["step"], n["post"])
            ids[n["y"]] = t
            if n["name"] in ("s3.3.project", "s5.3.project", "s7.1.project"):
                features.append(t)
        assert len(self.nodes) == 51
        assert [self.shape[t][0] for t in features] == [size//s for s in (8, 16, 32)]
        self.features = features
        pyramid = self.neck(*features)
        self.outputs = [self.detect("detect.p"+str(i), t) for i, t in enumerate(pyramid, 3)]

    def emit(self, name, op, x, co=None, rhs=None, step=1, post="none", offset=0):
        h, ci = self.shape[x]
        ho = 2*h if op == "UP2" else (h+step-1)//step
        co = co or ci
        if rhs is not None:
            hr, cr = self.shape[rhs]
            assert hr == ho
            if op == "CONCAT":
                co = ci+cr
            else:
                assert cr == co and (op == "ADD" or post == "ADD")
        if op == "SLICE":
            assert offset % 4 == 0 and 0 <= offset <= ci-co
        if op == "IM2COL3":
            co = ci*9
        if co % 4 or not 0 < co <= 1280:
            raise ValueError(f"{name} has unsupported output width {co}")
        k = {"CONV3": 27, "PW": ci, "DW": 9, "DENSE3": 9*ci}.get(op, 0)
        if op == "DENSE3" and k > 1280:
            raise ValueError(f"{name}: too many channels to unfold")
        w = q = 0
        if k:
            w = self.next_weight
            q = w+k*co
            self.next_weight = q+12*co
            if self.next_weight > SLOTS[0]:
                raise ValueError(f"parameter region full at {name}")
        t = len(self.nodes)+1
        self.shape[t] = ho, co
        self.nodes.append(dict(name=name, op=op, x=x, rhs=rhs, y=t, h=h, ci=ci, ho=ho,
                               co=co, step=step, post=post, offset=offset, w=w, q=q,
                               bytes=ho*ho*co, mac=ho*ho*co*k))
        return t

    def conv(self, name, x, co, k=1, step=1, linear=False, dw=False):
        if dw:
            assert k == 3 and self.shape[x][1] == co
            y = self.emit(name, "DW", x, co, step=step)
        elif k == 3 and self.fused3:
            y = self.emit(name, "DENSE3", x, co, step=step)
        else:
            if k == 3:
                x = self.emit(name+".patch", "IM2COL3", x, step=step)
            y = self.emit(name, "PW", x, co)
        if not linear and self.fuse_silu:
            self.nodes[y-1]["post"] = "SILU"
            return y
        return y if linear else self.emit(name+".silu", "SILU", y)

    def cat(self, name, *xs):
        y = xs[0]
        for i, x in enumerate(xs[1:], 1):
            y = self.emit(f"{name}.{i}", "CONCAT", y, rhs=x)
        return y

    def c3(self, name, x, c, nested=False):
        a = self.conv(name+".path", x, c//2)
        b = self.conv(name+".bypass", x, c//2)
        for i in range(2 if nested else 1):
            m = f"{name}.b{i}"
            y = self.conv(m+".a", a, c//2, 3 if nested else 1)
            y = self.conv(m+".b", y, c//2, 3)
            a = self.emit(m+".skip", "ADD", a, rhs=y) if nested else y
        return self.conv(name+".out", self.cat(name+".join", a, b), c)

    def block(self, name, x, c):
        if self.version == 5:
            return self.c3(name+".c3", x, c)
        name += ".c2f" if self.version == 8 else ".c3k2"
        z = self.conv(name+".in", x, c)
        a = self.emit(name+".left", "SLICE", z, c//2)
        b = self.emit(name+".right", "SLICE", z, c//2, offset=c//2)
        if self.version == 11 and c == 64:
            y = self.c3(name+".c3k", b, c//2, nested=True)
        else:
            y = self.conv(name+".a", b, c//2 if self.version == 8 else c//4, 3)
            y = self.conv(name+".b", y, c//2, 3)
            if self.version == 11:
                y = self.emit(name+".skip", "ADD", b, rhs=y)
        return self.conv(name+".out", self.cat(name+".join", a, b, y), c)

    def neck(self, a, b, c):
        p3 = self.conv("adapt.p3", a, 16)
        p4 = self.conv("adapt.p4", b, 32)
        p5 = self.conv("adapt.p5", c, 64)
        pool = [self.conv("sppf.in", p5, 32)]
        for i in range(3):
            pool.append(self.emit(f"sppf.max{i}", "MAX5", pool[-1]))
        hi = self.conv("sppf.out", self.cat("sppf.cat", *pool), 64)
        if self.version == 5:
            hi = self.conv("fpn.reduce5", hi, 32)
        mid = self.block("fpn.p4", self.cat("fpn.cat4", self.emit("fpn.up5", "UP2", hi), p4), 32)
        if self.version == 5:
            mid = self.conv("fpn.reduce4", mid, 16)
        lo = self.block("fpn.p3", self.cat("fpn.cat3", self.emit("fpn.up4", "UP2", mid), p3), 16)
        d4 = self.conv("pan.down3", lo, 16, 3, 2)
        out4 = self.block("pan.p4", self.cat("pan.cat4", d4, mid), 32)
        d5 = self.conv("pan.down4", out4, 32, 3, 2)
        out5 = self.block("pan.p5", self.cat("pan.cat5", d5, hi), 64)
        return lo, out4, out5

    def detect(self, name, x):
        if self.version == 5:
            return self.conv(name+".anchor", x, aligned(3*(5+self.classes)), linear=True)
        box = cls = x
        for i in range(2):
            box = self.conv(f"{name}.box{i}", box, 64, 3)
            if self.version == 11:
                cls = self.conv(f"{name}.dw{i}", cls, self.shape[cls][1], 3, dw=True)
            cls = self.conv(f"{name}.cls{i}", cls, aligned(max(16, self.classes)),
                            3 if self.version == 8 else 1)
        box = self.conv(name+".dfl", box, 64, linear=True)
        cls = self.conv(name+".cls", cls, aligned(self.classes), linear=True)
        return self.cat(name+".raw", box, cls)

    def pack(self):
        uses = Counter(t for n in self.nodes for t in (n["x"], n["rhs"]) if t is not None)
        uses.update(self.outputs)  # preserve every raw head until CPU postprocessing
        if self.pin_input:
            uses[0] += 1
        live = {0: SLOTS[0]}
        peak = 0
        blob = bytearray()
        for n in self.nodes:
            x, r, y = n["x"], n["rhs"], n["y"]
            h, ci, ho, co = n["h"], n["ci"], n["ho"], n["co"]
            op, post = n["op"], n["post"]
            addr = next((a for a, cap in SIZES.items()
                         if cap >= n["bytes"] and a not in live.values()), None)
            if addr is None:
                raise ValueError(f"no free slot for {n['name']} ({n['bytes']} bytes)")
            live[y] = addr
            peak = max(peak, sum(self.shape[t][0]**2*aligned(self.shape[t][1]) for t in live))
            n.update(xa=live[x], ra=live.get(r, 0), ya=addr)
            flags = {"none": 0, "RELU6": 1, "ADD": 2, "SILU": 4}[post]
            pad = {"CONV3": 1, "DW": 1, "IM2COL3": 1, "DENSE3": 1, "MAX5": 2}.get(op, 0)
            scales = [1, 0, 1, 0] if op == "ADD" or post == "ADD" else [n["offset"], 0, 0, 0]
            cmd = 0x01000000 | n["step"] << 16 | flags << 8 | OPS[op]
            blob.extend(struct.pack("<16I", cmd, live[x], live.get(r, 0), addr, n["w"], n["q"],
                                    h | h << 16, ci | co << 16, ho | ho << 16, pad*0x01010101,
                                    0, pack8(0, 96) if post == "RELU6" else pack8(-128, 127), *scales))
            for t in (x, r):
                if t is not None:
                    uses[t] -= 1
                    if not uses[t]:
                        del live[t]
        assert set(live) == set(self.outputs + ([0] if self.pin_input else [])) and LIST+len(blob) <= SCRATCH
        heads = []
        for i, t in enumerate(self.outputs):
            h, co = self.shape[t]
            head = dict(stride=8 << i, address=live[t], h=h, channels=co, scale=1/16)
            if self.version == 5:
                head["anchors"] = [[w*self.size/640, h*self.size/640] for w, h in ANCHORS[i]]
            heads.append(head)
        meta = dict(version=self.version, size=self.size, alpha=self.alpha, classes=self.classes,
                    fused3=self.fused3, pin_input=self.pin_input,
                    heads=heads, params=self.next_weight-BASE, peak_live=peak,
                    mac=sum(n["mac"] for n in self.nodes), nodes=self.nodes)
        if self.fuse_silu:
            meta["fuse_silu"] = True
        return bytes(blob), meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--alpha", type=float, default=.35)
    ap.add_argument("--classes", type=int, default=80)
    ap.add_argument("--versions", nargs="+", type=int, default=[5, 8, 11])
    ap.add_argument("--out", type=Path, default=WORK)
    ap.add_argument("--fused3", action="store_true", help="stream 3x3 patches into MAC tile RAM")
    ap.add_argument("--fuse-silu", action="store_true", help="fuse eligible Q4.4 SiLU operations")
    ap.add_argument("--pin-input", action="store_true", help="keep the RGBx image in TN_A")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for v in args.versions:
        blob, meta = Detector(v, args.size, args.alpha, args.classes, args.fused3,
                              args.pin_input, args.fuse_silu).pack()
        name = args.out / f"v{v}_{args.size}_a{args.alpha:g}_c{args.classes}"
        name = str(name) + ("_f3" if args.fused3 else "") + ("_pin" if args.pin_input else "")
        name = Path(name + ("_silu" if args.fuse_silu else ""))
        Path(str(name)+".cmd").write_bytes(blob)
        Path(str(name)+".json").write_text(json.dumps(meta, indent=2)+"\n")
        print(f"{name.name} ops={len(blob)//64} MAC={meta['mac']} params={meta['params']} "
              f"peak_live={meta['peak_live']}")


if __name__ == "__main__":
    main()
