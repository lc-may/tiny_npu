"""P5 binary, broadcast and channel-view tests.

Run python3 -B -m dv.p5_vectors from the repository root to write packed
programs. After running the RTL with TN_DUMP_TENSORS=1, add --check to
compare *all* recorded tensors to an independent integer oracle. The legacy
expanded-RHS baselines exclude the CPU cost of materializing the RHS.
"""
import argparse
import random
import struct
from dataclasses import dataclass
from pathlib import Path

from dv.tn_model_vectors import A, B, C, BASE, SCRATCH, desc

FOLDER = Path("work/p5/vectors")
VIEW = 1 << 11
EW = 22
MODES = ("add", "sub", "mul", "min", "max")
MASKS = ("none", "h", "w", "hw", "c", "hc", "wc", "hwc")


@dataclass
class Case:
    name: str
    program: bytes
    x: bytes
    trace: tuple
    params: bytes = b""
    rhs: bytes = b""

    def inputs(self):
        cmd = FOLDER / (self.name + ".cmd")
        yield cmd, self.program
        yield Path(str(cmd) + ".rgbx"), self.x
        yield Path(str(cmd) + ".params"), self.params
        if self.rhs:
            yield Path(str(cmd) + ".rhs"), self.rhs


def scale(value, multiplier, shift):
    q = (abs(value) * multiplier + (1 << shift) // 2) >> shift
    return max(-2**31, min(2**31 - 1, -q if value < 0 else q))


def sat(value):
    return max(-128, min(127, value)) & 255


def expanded(rhs, h, w, c, mask):
    # Reduced C still occupies a physical NHWC4 word. Only lane zero is valid.
    rw = 1 if mask & 2 else w
    rc = 4 if mask & 4 else c
    for y in range(h):
        for x in range(w):
            pixel = (0 if mask & 1 else y) * rw + (0 if mask & 2 else x)
            for ch in range(c):
                yield rhs[pixel * rc + (0 if mask & 4 else ch)]


def binary(name, op, mask, h, w, c, benchmark=False):
    rng = random.Random(name)
    x = rng.randbytes(h * w * c)
    rhs = rng.randbytes((1 if mask & 1 else h) * (1 if mask & 2 else w) *
                        (4 if mask & 4 else c))
    full = bytes(expanded(rhs, h, w, c, mask))
    zx, zr, zy = -13, 27, -6
    if op in ("add", "sub"):
        scales = (3, 2, 5, 3)
        sign = 1 if op == "add" else -1

        def calc(a, b):
            return scale(a - zx, 3, 2) + sign * scale(b - zr, 5, 3) + zy
    elif op == "mul":
        scales = (113, 13, 0, 0)

        def calc(a, b):
            return scale((a - zx) * (b - zr), 113, 13) + zy
    else:
        zr = zy = zx
        scales = (1, 0, 0, 0)
        calc = min if op == "min" else max
    zeros = (zx, zx, zr, zy)
    expected = bytes(sat(calc(a, b)) for a, b in
                     zip(memoryview(x).cast("b"), memoryview(full).cast("b")))
    d9 = MODES.index(op) | mask << 3
    cmd = desc(EW, h, w, c, c, rhs=C, pads=(d9, 0, 0, 0), zeros=zeros, scales=scales)
    yield Case(name + ("_p5" if benchmark else ""), cmd, x, (expected,), rhs=rhs)
    if not benchmark:
        return
    if op in ("add", "mul"):
        cmd = desc(4 if op == "add" else 19, h, w, c, c, rhs=C, zeros=zeros, scales=scales)
        yield Case(name + "_base", cmd, x, (expected,), rhs=full)
        if op == "mul" and mask in (3, 7):
            legacy_mode = 1 if mask == 3 else 2
            cmd = desc(19, h, w, c, c, rhs=C, zeros=zeros, scales=(113, 13, legacy_mode, 0))
            yield Case(name + "_native", cmd, x, (expected,), rhs=rhs)
    elif op == "sub":
        # Reflect B and its zero point together, including -128. The testbench
        # uses the otherwise unused LUT rhs field to preload the other input.
        table = bytes(reversed(range(256)))
        cmd = desc(18, h, w, c, c, rhs=C, zeros=(zr, 0, 0, -1 - zr),
                   weights=BASE, qparams=BASE)
        cmd += desc(4, h, w, c, c, x=C, rhs=B, y=A, zeros=(zx, zx, -1 - zr, zy), scales=scales)
        yield Case(name + "_base", cmd, full, (full.translate(table), expected), table, x)


def conv(rng, image, h, w, ci, co, kernel, step=1):
    """Compute a dense PW or depthwise reference from unpacked per-output weights."""
    k = ci if kernel == 1 else kernel * kernel
    weights = [[rng.randrange(-4, 5) for _ in range(k)] for _ in range(co)]
    q = [(rng.randint(-128, 128), 1 + i % 3, k.bit_length() + 1) for i in range(co)]
    packed = bytes(weights[o + i][j] & 255
                   for o in range(0, co, 4) for j in range(k) for i in range(4))
    params = packed + b"".join(struct.pack("<iII", *row) for row in q)
    radius = kernel // 2
    top = radius - int(step == 2 and h % 2 == 0)
    left = radius - int(step == 2 and w % 2 == 0)
    pads = top, radius, left, radius
    x = memoryview(image).cast("b")
    result = bytearray()
    for y in range(0, h, step):
        for col in range(0, w, step):
            for oc, row in enumerate(weights):
                bias, mul, shift = q[oc]
                acc = bias
                for tap, weight in enumerate(row):
                    if kernel == 1:
                        idx = (y * w + col) * ci + tap
                    else:
                        iy, ix = y + tap // kernel - top, col + tap % kernel - left
                        if not (0 <= iy < h and 0 <= ix < w):
                            continue
                        idx = (iy * w + ix) * ci + oc
                    acc += (x[idx] + 7) * weight
                result.append(sat(scale(acc, mul, shift) - 7))

    def command(src=A, dst=B, offset=0, pitch=None):
        return desc({1: 2, 3: 3, 5: 17}[kernel], h, w, ci, co, x=src, y=dst,
                    flags=VIEW if pitch else 0, step=step, pads=pads,
                    zeros=(-7, -7, 0, -7), scales=(*pitch, 0, 0) if pitch else (0,)*4,
                    weights=BASE + offset, qparams=BASE + offset + len(packed))
    return command, params, bytes(result)


def interleave(lhs, rhs, c):
    return b"".join(lhs[i:i+c] + rhs[i:i+c] for i in range(0, len(lhs), c))


def channels(image, pitch, start, length):
    return b"".join(image[i:i+length] for i in range(start, len(image), pitch))


def branches(n):
    rng = random.Random(n)
    image = rng.randbytes(n**3)
    a, ap, left = conv(rng, image, n, n, n, n, 3)
    b, bp, right = conv(rng, image, n, n, n, n, 3)
    concat = interleave(left, right, n)
    cmd = a() + b(dst=C, offset=len(ap))
    cmd += desc(9, n, n, n, 2*n, x=B, rhs=C, y=SCRATCH, zeros=(-7, 0, -7, -7))
    yield Case(f"cat{n}_base", cmd, image, (left, right, concat), ap + bp)
    cmd = a(pitch=(n, 2*n)) + b(dst=B+n, offset=len(ap), pitch=(n, 2*n))
    partial = interleave(left, b"\xa5" * len(right), n)
    yield Case(f"cat{n}_p5", cmd, image, (partial, concat), ap + bp)

    pw, pp, full = conv(rng, image, n, n, n, 2*n, 1)
    view = channels(full, 2*n, 4, n)
    dw, dp, out = conv(rng, view, n, n, n, n, 3)
    cmd = pw() + desc(10, n, n, 2*n, n, x=B, y=C, zeros=(-7, 0, 0, -7), scales=(4, 0, 0, 0))
    cmd += dw(src=C, dst=A, offset=len(pp))
    yield Case(f"slice{n}_base", cmd, image, (full, view, out), pp + dp)
    cmd = pw() + dw(src=B+4, dst=A, offset=len(pp), pitch=(2*n, n))
    yield Case(f"slice{n}_p5", cmd, image, (full, out), pp + dp)


def both_views(name, h, w, ci, co, kernel, step):
    # Prefix and suffix bytes exercise both nonzero base offsets and stride.
    rng = random.Random(name)
    xi, yo = ci + 12, co + 16
    image = rng.randbytes(h * w * xi)
    cmd, params, logical = conv(rng, channels(image, xi, 4, ci), h, w, ci, co, kernel, step)
    parent = b"".join(b"\xa5" * 8 + logical[i:i+co] + b"\xa5" * 8
                      for i in range(0, len(logical), co))
    # The board loader can initialize C with the same 0xa5 guard bytes as the RTL.
    return Case(name, cmd(src=A+4, dst=C+8, pitch=(xi, yo)), image, (parent,), params)


def cases():
    for op in MODES:
        for mask, suffix in enumerate(MASKS):
            yield from binary(f"ew_{op}_{suffix}", op, mask, 3, 5, 36)
    yield both_views("view_pw", 3, 5, 12, 20, 1, 1)
    # One extra pixel beyond a full four-bank PW tile at 64 channels.
    yield both_views("view_pw_tiled", 19, 27, 64, 12, 1, 1)
    yield both_views("view_dw5", 6, 7, 12, 12, 5, 2)
    for n in (16, 32):
        yield from branches(n)
        for op in ("add", "mul"):
            for mask, suffix in enumerate(MASKS):
                yield from binary(f"{op}{n}_{suffix}", op, mask, n, n, n, True)
        for op in ("sub", "min", "max"):
            yield from binary(f"{op}{n}", op, 0, n, n, n, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify previously generated RTL traces")
    args = parser.parse_args()
    if not args.check:
        FOLDER.mkdir(parents=True, exist_ok=True)
    finals = {}
    tensors = total = 0
    for case in cases():
        for path, payload in case.inputs():
            if not args.check:
                path.write_bytes(payload)
            elif path.read_bytes() != payload:
                raise ValueError(f"{path}: stale packed input, regenerate vectors")
        if not args.check:
            continue
        data = (FOLDER / (case.name + ".cmd.tensors")).read_bytes()
        offset = 0
        for idx, expected in enumerate(case.trace):
            actual = data[offset:offset+len(expected)]
            if actual != expected:
                pos = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), len(actual))
                raise ValueError(f"{case.name} #{idx} byte {pos}: "
                                 f"got {actual[pos:pos+1].hex() or 'EOF'}, expected {expected[pos]:02x}")
            offset += len(expected)
            tensors += 1
        if offset != len(data):
            raise ValueError(f"{case.name}: {len(data)-offset} extra trace bytes")
        finals[case.name] = actual
        total += offset
    if args.check:
        pairs = 0
        for name, result in finals.items():
            if name.endswith(("_base", "_native")):
                if result != finals[name.rsplit("_", 1)[0] + "_p5"]:
                    raise ValueError(f"{name}: P5 final tensor mismatch")
                pairs += 1
        print(f"PASS {len(finals)} programs, {tensors} tensors, {total} bytes, {pairs} pairs")
    else:
        print(f"Wrote packed programs to {FOLDER}")


if __name__ == "__main__":
    main()
