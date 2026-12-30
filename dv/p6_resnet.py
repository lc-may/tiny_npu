"""Measure one P6 DENSE3 + ADD fusion on the public ResNet8 classifier.

Run python3 -B -m dv.p6_resnet to stage the two programs and verify all
retained outputs with the C model. Add --check after the RTL runs.
"""
import argparse
import os
from pathlib import Path
import struct
import subprocess
from zlib import crc32

from dv.tn_model_vectors import A, ADD, B, BASE, C

SOURCE = Path("work/p1/p2_public/resnet8__FudanPed00001.cmd")
FOLDER = Path("work/p6/resnet")
RUNNER = Path("work/tn_model_p6/reference_runner")
DESC = struct.Struct("<16I")


def size(d):
    return (d[8] & 65535) * (d[8] >> 16) * (((d[7] >> 16) + 3) & ~3)


def fuse(rows):
    """The second dense layer is the right operand of the first ADD."""
    if len(rows) != 17 or [r[0] & 65535 for r in rows[:9]] != [1, 14, 14, 4, 14, 14, 3, 2, 4]:
        raise ValueError("Expected the original 17-command ResNet8 program")
    dense, add = rows[2:4]
    if (dense[1:4] != (A, 0, C) or add[1:4] != (B, C, A) or rows[8][3] != B
            or dense[8] != add[6] or dense[7] >> 16 != add[7] >> 16
            or (dense[10] >> 8) & 255 != (add[10] >> 16) & 255):
        raise ValueError("Unexpected residual layout or intermediate zero point")
    fused = list(dense)
    fused[0] |= ADD
    fused[2] = add[1]
    # Keep MAC zx and zm. Swap ADD's two quantizers and use its old zx as zr.
    fused[10] = (dense[10] & 65535) | ((add[10] & 255) << 16) | (add[10] & 0xff000000)
    fused[12:16] = add[14:16] + add[12:14]
    # A is still the input while the fused op stores the sum in C. Swap
    # A and C through the next residual block, which ends in B as before.
    swap = {A: C, C: A}
    block = [r[:1] + tuple(swap.get(a, a) for a in r[1:4]) + r[4:] for r in rows[4:9]]
    return rows[:2] + [tuple(fused)] + block + rows[9:]


def verify(name, rows, expected, check):
    path = FOLDER / (name + ".cmd")
    for suffix in ("", ".params", ".rgbx"):
        data = (Path(str(SOURCE) + suffix).read_bytes() if suffix else
                b"".join(DESC.pack(*row) for row in rows))
        file = Path(str(path) + suffix)
        if check:
            if file.read_bytes() != data:
                raise ValueError(f"{file}: stale program or input")
        else:
            file.write_bytes(data)
    trace = FOLDER / (name + ".reference.tensors")
    proc = subprocess.run([RUNNER, path, str(path) + ".params", "-", str(path) + ".rgbx", trace],
                          env=dict(os.environ, TN_MODEL_STATS="1"), capture_output=True)
    if proc.returncode:
        raise ValueError(f"{name}: {proc.stderr.decode()}")
    status, index, reads, writes = map(int, proc.stderr.split())
    if (status != 2 or index + 1 != len(rows) or writes * 4 != len(expected)
            or trace.read_bytes() != expected):
        raise ValueError(f"{name}: intermediate tensor or counter mismatch")
    start = rows[-1][3] - BASE
    raw = proc.stdout[start:start + size(rows[-1])]
    if rows[-1][3] != B or raw != expected[-12:]:
        raise ValueError(f"{name}: changed output address or classifier result")
    gold = FOLDER / (name + ".gold")
    if check:
        n, total, cycles, rd, wr = map(int, Path(str(path) + ".stats").read_text().split())
        if ((n, total, rd, wr) != (len(rows), len(expected), reads, writes)
                or Path(str(path) + ".tensors").read_bytes() != expected or gold.read_bytes() != raw):
            raise ValueError(f"{name}: RTL trace or DMA mismatch")
        print(f"PASS {name} RTL {cycles} cycles")
    else:
        gold.write_bytes(raw)
    print(f"PASS {name} C11 {len(rows)} tensors, {len(expected)} B, R {reads} W {writes}, "
          f"output {len(raw)} B crc={crc32(raw):08X}")
    return reads, writes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check saved RTL data as well")
    args = parser.parse_args()
    rows = list(DESC.iter_unpack(SOURCE.read_bytes()))
    rewritten = fuse(rows)
    original = SOURCE.with_suffix(".cmd.tensors").read_bytes()
    start, length = sum(map(size, rows[:2])), size(rows[2])
    kept = original[:start] + original[start + length:]
    FOLDER.mkdir(parents=True, exist_ok=True)
    before = verify("resnet_base", rows, original, args.check)
    after = verify("resnet_p6", rewritten, kept, args.check)
    if any(4 * (a - b) != length for a, b in zip(before, after)):
        raise ValueError("Expected exactly one intermediate write and read to disappear")
    print(f"PASS {len(rewritten)} retained tensors, {2 * length} B less DMA")


if __name__ == "__main__":
    main()
