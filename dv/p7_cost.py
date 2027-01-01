"""BL4 calibration for the P7 residual policy. Run from repo root.

Prepare pairs with python -B -m dv.p7_cost, run the P6 BL4 testbench on
work/p7/sched_probe/*.cmd, then add --check to verify bytes, DMA and timing.
The synthetic RHS aliases the start of the input buffer. Both schedules
consume the same physical bytes and have identical parameters.
"""
import argparse
import csv
from pathlib import Path
import random
import struct

from tools.tinynpu.abi import A, B, BASE, C, F_ADD
from tools.tinynpu.optimizations.residual_fusion import residual_gain


OUT = Path("work/p7/sched_probe")
DESC = struct.Struct("<16I")


def shapes():
    for ci, co, h in ((144, 24, 56), (240, 40, 28), (480, 80, 14), (672, 112, 14),
                      (1152, 192, 7), (144, 16, 16), (256, 16, 16), (576, 16, 16),
                      (1024, 16, 16)):
        yield 2, ci, co, h
    for ci, h in ((16, 32), (32, 16), (64, 8), (48, 16), (64, 16), (96, 8),
                  (128, 8), (24, 16)):
        yield 14, ci, 16, h


def pair(op, ci, co, h, check):
    k = ci if op == 2 else ci*9
    w = random.Random(55).randbytes(k * co)
    q = struct.pack("<3I", 0, 1, 7) * co
    image = random.Random(123).randbytes(h * h * ci)
    size = h | h << 16
    pad = 0x01010101 if op == 14 else 0
    tag = "pw" if op == 2 else "dense"
    stem = f"{tag}_{ci:04d}_{h:02d}_{co:03d}"
    stats, mac = [], []
    for fused in (False, True):
        name = stem + ("_fused" if fused else "_base")
        scales = (1, 1, 1, 1)
        head = DESC.pack(0x01010000 | op | (F_ADD if fused else 0), A, A if fused else 0,
                         C if fused else B, BASE, BASE + len(w), size, ci | co << 16,
                         size, pad, 0, 0x7f80, *(scales if fused else (0, 0, 0, 0)))
        tail = DESC.pack(0x01010004, B, A, C, 0, 0, size, co | co << 16,
                         size, 0, 0, 0x7f80, *scales)
        for ext, blob in ((".cmd", head if fused else head + tail),
                          (".cmd.params", w + q), (".cmd.rgbx", image)):
            path = OUT / (name + ext)
            if not check:
                path.write_bytes(blob)
            elif path.read_bytes() != blob:
                raise ValueError(f"{path}: stale test input")
        if check:
            n, total, cycles, rd, wr = map(int, (OUT / (name + ".cmd.stats")).read_text().split())
            trace = (OUT / (name + ".cmd.tensors")).read_bytes()
            if n != 2 - fused or total != n*h*h*co or len(trace) != total or wr*4 != total:
                raise ValueError(f"{name}: incorrect RTL dimensions")
            stats.append((cycles, rd, wr))
            mac.append(trace[-h*h*co:])
    if check:
        (before, r0, w0), (after, r1, w1) = stats
        if mac[0] != mac[1] or r0-r1 != w0-w1:
            raise ValueError(f"{stem}: fused output or DMA delta mismatch")
        gain = residual_gain(dict(code=op, cin=ci, cout=co, hout=h, wout=h, flags=0))
        return dict(op=tag, h=h, w=h, ci=ci, co=co, k=k, split_cycles=before,
                    fused_cycles=after, saved_cycles=before-after, saved_dma_B=8*(r0-r1),
                    score=gain, choose_fused=int(gain > 0),
                    faster_chosen=int((gain > 0) == (after < before)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    rows = [pair(*s, args.check) for s in shapes()]
    if args.check:
        with (OUT / "results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        ok = sum(r["faster_chosen"] for r in rows)
        print(f"PASS {len(rows)} paired RTL traces. Chose faster schedule in {ok}/{len(rows)} calibration cases.")


if __name__ == "__main__":
    main()
