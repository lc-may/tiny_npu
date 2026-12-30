"""P6 packed window and fusion tests, with an independent NumPy INT8 oracle.

Run python -B -m dv.p6_vectors to generate inputs. After a TN_DUMP_TENSORS=1
run, pass --check to verify all traces and compare each P5/P6 program pair.
Grid dimensions and weights follow the U55-32 shape assessment: a new
default_rng(55) per kernel, integers(-31, 32, dtype=int8), OHWI for regular
convolution or 1HWO for depthwise. Quantization uses a 1/128 weight scale,
1/16 input/output scale and zero bias for the grid. The tests do not depend
on any files left by a previous assessment.
"""
import argparse
import math
from pathlib import Path
import random
import struct

import numpy as np

from dv.p5_vectors import Case as P5Case, EW, MODES, VIEW, expanded, sat, scale
from dv.tn_model_vectors import A, B, C, BASE, ADD, CLIP, SILU, desc

FOLDER = Path("work/p6/vectors")
WINDOW = 1 << 12
SCALES = (3, 2, 5, 3)
# Compare against the mathematical Q4.4 activation rather than the hardware
# correction table. None of the 256 values land on a half-integer.
SILU_TABLE = bytes(round(v / (1 + math.exp(-v / 16))) & 255
                   for v in memoryview(bytes(range(256))).cast("b"))


class Case(P5Case):
    def inputs(self):
        for path, data in super().inputs():
            yield FOLDER / path.name, data


def axis(n, kernel, stride, dilation, padding):
    effective = (kernel - 1) * dilation + 1
    if padding == "SAME":
        total = max(0, ((n - 1) // stride) * stride + effective - n)
        before, after = total // 2, (total + 1) // 2
    elif padding == "VALID":
        before = after = 0
    else:
        before, after = padding
    out = (n + before + after - effective) // stride + 1
    if not (0 <= max(before, after) < min(8, effective) and 1 <= out <= 224):
        raise ValueError((n, effective, before, after, out))
    return out, before, after


def geometry(h, w, kernel, stride, dilation, padding):
    py, px = (padding, padding) if isinstance(padding, str) else (padding[:2], padding[2:])
    oh, top, bottom = axis(h, kernel[0], stride[0], dilation[0], py)
    ow, left, right = axis(w, kernel[1], stride[1], dilation[1], px)
    return (oh, ow), (top, bottom, left, right)


def window_bits(kernel, stride, dilation):
    kh, kw = kernel
    dy, dx = dilation
    return (kw - 1) | ((kh - 1) << 4) | ((stride[1] - 1) << 8) | ((dx - 1) << 9) | ((dy - 1) << 10)


def grid():
    """Yield each name and the six shape columns shared with the U55 grid."""
    for kind, shapes in (("Conv", [(1, 1), (3, 3), (5, 5), (7, 7), (1, 3), (3, 1)]),
                         ("DW", [(3, 3), (5, 5), (7, 7), (3, 1)])):
        for kh, kw in shapes:
            for pad, sy, sx, d in (("SAME", 1, 1, 1), ("SAME", 2, 2, 1), ("VALID", 1, 1, 1),
                                   ("SAME", 1, 1, 2), ("SAME", 2, 1, 1)):
                if kh == kw == 1 and (pad == "VALID" or d != 1):
                    continue
                (oh, ow), _ = geometry(16, 16, (kh, kw), (sy, sx), (d, d), pad)
                name = f"grid_{kind.lower()}_{kh}x{kw}_{pad.lower()}_s{sy}{sx}_d{d}"
                yield name, dict(kind=kind, kernel=f"{kh}x{kw}", pad=pad, stride=f"{sy}x{sx}",
                                 dilation=d, output=f"{oh}x{ow}x16")


def patches(image, weights, stride, dilation, pads, out, zx, depthwise):
    """Sample padded input coordinates directly, without using packed OC4 weights."""
    top, bottom, left, right = pads
    src = np.pad(image.astype(np.int64) - zx, ((top, bottom), (left, right), (0, 0)))
    sy, sx = stride
    dy, dx = dilation
    oh, ow = out
    co, kh, kw, _ = weights.shape
    windows = np.stack([src[y:y + oh*sy:sy, x:x + ow*sx:sx]
                        for y in range(0, kh*dy, dy) for x in range(0, kw*dx, dx)], axis=2)
    if depthwise:
        return np.einsum("hwtc,ct->hwc", windows, weights.reshape(co, -1), dtype=np.int64)
    return windows.reshape(oh, ow, -1) @ weights.reshape(co, -1).T.astype(np.int64)


def pack(weights, quant):
    co = len(quant)
    raw = weights.reshape(co // 4, 4, -1).transpose(0, 2, 1).tobytes()
    return raw + b"".join(struct.pack("<iII", *q) for q in quant), BASE + len(raw)


def add(a, b, zm, zr, zy, subtract=False):
    left = scale(a - zm, *SCALES[:2])
    right = scale(b - zr, *SCALES[2:])
    return sat(left + (-right if subtract else right) + zy)


def activations(raw, flags):
    if flags & CLIP:
        raw = bytes(max(-33, min(71, v)) & 255 for v in memoryview(raw).cast("b"))
        yield 5, raw
    if flags & SILU:
        yield 13, raw.translate(SILU_TABLE)


def fused(name, packed, x, params, rhs, shape, raw, flags, pair=False, skip=None):
    """Build an optional P5 control with separate activations and identical parameters."""
    h, w, co = shape
    cmd = struct.unpack_from("<I", packed)[0]
    zx, zm, zr, zy = struct.unpack_from("<4b", packed, 40)
    act = list(activations(raw, flags))
    result = act[-1][1] if act else raw
    if pair:
        base = bytearray(packed)
        struct.pack_into("<I", base, 0, cmd & ~(CLIP | SILU))
        dest = B
        trace = []
        if skip is not None:
            # The residual is A itself. A P5 graph needs no extra RHS upload.
            struct.pack_into("<I", base, 0, cmd & ~(ADD | CLIP | SILU))
            struct.pack_into("<I", base, 8, 0)
            struct.pack_into("<4b", base, 40, zx, zm, 0, zm)
            base[48:] = bytes(16)
            base += desc(4, h, w, co, co, x=B, y=C, rhs=A,
                         zeros=(zm, zm, zr, zy), scales=SCALES)
            trace.append(skip)
            dest = C
        trace.append(raw)
        for op, output in act:
            target = A if dest == B else B
            base += desc(op, h, w, co, co, x=dest, y=target, zeros=(zy, zy, 0, zy))
            dest = target
            trace.append(output)
        yield Case(name + "_base", bytes(base), x, tuple(trace), params, rhs)
    if flags & VIEW:
        # Board initialization writes 0xa5 to C before this single command.
        parent = np.full((h*w, co + 12), 0xa5, dtype=np.uint8)
        parent[:, 8:8+co] = np.frombuffer(result, dtype=np.uint8).reshape(-1, co)
        result = parent.tobytes()
    yield Case(name + ("_p6" if pair else ""), packed, x, (result,), params, rhs)


def mac(name, op, shape, kernel, *, stride=(1, 1), dilation=(1, 1), padding="SAME",
        flags=WINDOW, grid_weights=False, pair=False, skip=False, speech=False, embed=None):
    h, w, ci, co = shape
    kh, kw = kernel
    dw, view = op in (3, 17), bool(flags & VIEW)
    out, pads = geometry(h, w, kernel, stride, dilation, padding)
    depth = 1 if dw else ci
    xi = ((ci + 3) & ~3) + (12 if view and dw else 0)
    xo = 4 if view and dw else 0
    aligned = (co + 3) & ~3
    rng = random.Random(name)
    a = rng.randbytes(h*w*xi)
    zx, zr = -13, 19
    zm = 0 if flags & SILU and not flags & ADD else -7
    zy = (0 if flags & SILU else 5) if flags & ADD else zm
    if grid_weights:
        zx = zm = zy = 0
        data = np.random.default_rng(123).uniform(-6, 6, (1, ci, h, w))
        a = np.rint(16 * data).astype(np.int8).transpose(0, 2, 3, 1).tobytes()
        shape_w = (1, kh, kw, co) if dw else (co, kh, kw, ci)
        weights = np.random.default_rng(55).integers(-31, 32, shape_w, dtype=np.int8)
        if dw:
            weights = weights.transpose(3, 1, 2, 0)
        qparams = [(0, 1, 7)] * co
    else:
        k = kh * kw * depth
        weights = np.array([rng.randint(-5, 5) for _ in range(k * aligned)], dtype=np.int8)
        weights = weights.reshape(aligned, kh, kw, depth)
        if speech:
            # Logical single-channel MFCC. Nonzero garbage in X lanes 1..3
            # must not affect the result when the corresponding weights are 0.
            weights[:, :, :, 1:] = 0
            zm = zy = -128
        shift = max(4, (k - 1).bit_length() // 2 + 3)
        qparams = [(rng.randrange(-300, 300), 1 + i % 3, shift) for i in range(aligned)]

    x = np.frombuffer(a, dtype=np.int8).reshape(h, w, xi)[:, :, xo:xo+ci]
    acc = patches(x, weights[:co], stride, dilation, pads, out, zx, dw)
    mid = bytearray()
    for row in acc.reshape(-1, co):
        for value, (bias, multiplier, shift) in zip(row, qparams):
            mid.append(sat(scale(int(value) + bias, multiplier, shift) + zm))
        mid.extend(bytes([zy & 255]) * (aligned - co))
    raw = bytes(mid)
    scales = (xi, co + 12, 0, 0) if view else (0,)*4
    rhs, addr = b"", 0
    if flags & ADD:
        scales = SCALES
        addr = A if skip else C
        right = a if skip else rng.randbytes(len(raw))
        if len(right) != len(raw):
            raise ValueError(f"{name}: mismatched residual shape")
        if not skip:
            rhs = right
        raw = bytes(add(v, r, zm, zr, zy) for v, r in
                    zip(memoryview(raw).cast("b"), memoryview(right).cast("b")))
    params, qb = pack(weights, qparams)
    cmd = bytearray(desc(op, h, w, ci, co, x=A+xo, y=C+8 if view else B, rhs=addr,
                         step=stride[0], flags=flags, pads=pads, out=out, zeros=(zx, zm, zr, zy),
                         weights=BASE, qparams=qb, scales=scales))
    if flags & WINDOW:
        struct.pack_into("<H", cmd, 46, window_bits(kernel, stride, dilation))
    if embed:
        # P5 emulates a small rectangle or dilation by zero-inserting into
        # a square kernel. Place tap (0,0) relative to the SAME_UPPER origin.
        _, old_pad = geometry(h, w, (embed, embed), stride, (1, 1), "SAME")
        y, x0 = old_pad[0] - pads[0], old_pad[2] - pads[2]
        old = np.zeros((co, embed, embed, depth), dtype=np.int8)
        old[:, y:y+kh*dilation[0]:dilation[0], x0:x0+kw*dilation[1]:dilation[1]] = weights
        old_params, old_qb = pack(old, qparams)
        old_cmd = desc(17 if dw and embed == 5 else op, h, w, ci, co, step=stride[0],
                       pads=old_pad, zeros=(zx, zm, zr, zy), weights=BASE, qparams=old_qb)
        yield Case(name + "_base", old_cmd, a, (raw,), old_params)
        name += "_p6"
    yield from fused(name, bytes(cmd), a, params, rhs, (*out, co), raw, flags, pair,
                     bytes(mid) if skip else None)


def binary(name, op, mode, mask, flags, pair):
    h, w, c = 3, 5, 36
    rng = random.Random(name)
    a = rng.randbytes(h*w*c)
    rhs = rng.randbytes((1 if mask & 1 else h)*(1 if mask & 2 else w)*(4 if mask & 4 else c))
    full = bytes(expanded(rhs, h, w, c, mask))
    zx, zr, zy = -13, 19, 0 if flags & SILU else -7
    if mode < 2:
        scales = SCALES

        def calc(x, b):
            return add(x, b, zx, zr, zy, mode == 1)
    elif mode == 2:
        scales = (113, 13, int(op == 19 and mask == 3), 0)

        def calc(x, b):
            return sat(scale((x-zx)*(b-zr), 113, 13) + zy)
    else:
        zx = zr = zy
        scales = (1, 0, 0, 0)

        def calc(x, b):
            return (min(x, b) if mode == 3 else max(x, b)) & 255
    raw = bytes(calc(x, b) for x, b in zip(memoryview(a).cast("b"), memoryview(full).cast("b")))
    d9 = mode | (mask << 3) if op == EW else 0
    cmd = desc(op, h, w, c, c, rhs=C, flags=flags, pads=(d9, 0, 0, 0),
               zeros=(zx, zx, zr, zy), scales=scales)
    yield from fused(name, cmd, a, b"", rhs, (h, w, c), raw, flags, pair)


def combinations():
    # Every nonempty legal subset for each MAC family. Reuse the original A
    # as a skip input for the explicit ADD controls to exercise slot lifetime.
    for op, stem, ci, k in ((1, "rgb", 3, 3), (2, "pw", 8, 1), (3, "dw", 8, 3),
                            (14, "dense", 8, 3), (17, "dw5", 8, 5)):
        for flags in range(256, 2048, 256):
            suffix = "".join(token for bit, token in ((ADD, "_add"), (CLIP, "_clip"), (SILU, "_silu"))
                             if flags & bit)
            pair = ((op in (2, 3, 14, 17) and flags in (ADD | CLIP, ADD | CLIP | SILU))
                    or (op in (1, 2) and flags == CLIP | SILU))
            name = stem + suffix
            yield from mac(name, op, (5, 7, ci, 8), (k, k), flags=flags, pair=pair,
                           skip=bool(pair and flags & ADD))
    # P5 also supports PW with its own residual tensor. Compare against its
    # best two-command program instead of forcing the separate ADD above.
    yield from mac("pw_fused_add_clip", 2, (9, 11, 8, 12), (1, 1), flags=ADD | CLIP, pair=True)
    for flags, suffix in ((CLIP, "_clip"), (SILU, "_silu"), (CLIP | SILU, "_clip_silu")):
        yield from mac("fc" + suffix, 7, (1, 1, 12, 8), (1, 1), flags=flags,
                       pair=flags == CLIP | SILU)
        yield from binary("add" + suffix, 4, 0, 0, flags, True)
        yield from binary("mul" + suffix, 19, 2, 3, flags, flags == CLIP)
        for mode, stem in enumerate(MODES):
            mask = (4, 1, 3, 6, 7)[mode]
            yield from binary("ew_" + stem + suffix, EW, mode, mask, flags,
                              flags == CLIP or (mode == 2 and flags == CLIP | SILU))


def cases():
    for name, row in grid():
        op = 3 if row["kind"] == "DW" else 14
        kernel = tuple(map(int, row["kernel"].split("x")))
        stride = tuple(map(int, row["stride"].split("x")))
        yield from mac(name, op, (16, 16, 16, 16), kernel, stride=stride,
                       dilation=(row["dilation"],)*2, padding=row["pad"], grid_weights=True)

    # Independent stride/dilation axes, explicit padding and kernel limits.
    yield from mac("edge_kws_10x4", 14, (49, 10, 4, 64), (10, 4), stride=(2, 2), speech=True)
    yield from mac("edge_dense_16x16", 14, (17, 18, 4, 8), (16, 16), padding="VALID")
    yield from mac("edge_dense_2044", 14, (7, 7, 292, 4), (7, 1), padding="VALID")
    yield from mac("edge_dense_rect", 14, (8, 9, 12, 8), (2, 4), stride=(1, 2),
                   dilation=(1, 2), padding=(1, 0, 5, 2), flags=WINDOW | ADD | CLIP | SILU)
    yield from mac("edge_dense_asym", 14, (5, 9, 8, 12), (4, 2), stride=(2, 1),
                   dilation=(2, 1), padding=(6, 0, 0, 1), flags=WINDOW | ADD)
    yield from mac("edge_dw_1x1", 3, (8, 7, 8, 8), (1, 1), stride=(2, 1))
    yield from mac("edge_dw_8x8", 3, (18, 114, 4, 4), (8, 8), stride=(2, 2), dilation=(2, 2))
    yield from mac("edge_dw_224", 3, (3, 224, 4, 4), (2, 8), stride=(1, 2), dilation=(1, 2))
    yield from mac("edge_dw_asym", 3, (9, 11, 8, 8), (6, 4), stride=(1, 2), dilation=(2, 1),
                   padding=(7, 3, 1, 0), flags=WINDOW | ADD | CLIP | SILU)
    yield from mac("edge_dw_valid", 3, (10, 9, 12, 12), (3, 2), stride=(2, 2), padding="VALID")
    yield from mac("edge_fc_tail", 7, (1, 1, 8, 5), (1, 1), flags=CLIP | SILU)
    yield from mac("view_window_dw", 3, (13, 7, 8, 8), (5, 3), stride=(1, 2), dilation=(2, 2),
                   flags=WINDOW | VIEW | CLIP | SILU)
    yield from mac("view_window_dense", 14, (7, 6, 8, 12), (2, 5), stride=(2, 1),
                   flags=WINDOW | VIEW | CLIP | SILU)
    yield from mac("view_pw", 2, (3, 5, 12, 8), (1, 1), flags=VIEW | CLIP | SILU)
    yield from mac("rect_dense_1x3", 14, (16, 16, 16, 16), (1, 3), embed=3)
    yield from mac("rect_dw_3x1", 3, (16, 16, 16, 16), (3, 1), embed=3)
    yield from mac("dilated_dw_3x3", 3, (16, 16, 16, 16), (3, 3), dilation=(2, 2), embed=5)
    yield from combinations()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check all generated inputs and RTL traces")
    args = parser.parse_args()
    if not args.check:
        FOLDER.mkdir(parents=True, exist_ok=True)
    finals = {}
    count = total = 0
    for case in cases():
        if case.name in finals or len(case.trace)*64 != len(case.program):
            raise ValueError(f"{case.name}: repeated name or incorrect trace count")
        for path, data in case.inputs():
            if not args.check:
                path.write_bytes(data)
            elif path.read_bytes() != data:
                raise ValueError(f"{path}: stale input")
        if args.check:
            path = FOLDER / (case.name + ".cmd.tensors")
            actual = path.read_bytes()
            pos = 0
            for index, expected in enumerate(case.trace):
                block = actual[pos:pos+len(expected)]
                if block != expected:
                    bad = next((i for i, (a, b) in enumerate(zip(block, expected)) if a != b), len(block))
                    got = block[bad:bad+1].hex() or "EOF"
                    raise ValueError(f"{case.name} #{index} byte {bad}: got {got}, expected {expected[bad]:02x}")
                pos += len(expected)
            if pos != len(actual):
                raise ValueError(f"{path}: trailing trace bytes")
        finals[case.name] = case.trace[-1]
        count += len(case.trace)
        total += sum(map(len, case.trace))
    controls = {name[:-5] for name in finals if name.endswith("_base")}
    if controls != {name[:-3] for name in finals if name.endswith("_p6")}:
        raise ValueError("Unpaired P5/P6 programs")
    for name in controls:
        if finals[name + "_base"] != finals[name + "_p6"]:
            raise ValueError(f"{name}: control and optimized outputs differ")
    action = "PASS" if args.check else f"Wrote {FOLDER}:"
    print(f"{action} {len(finals)} programs, {count} tensors, {total} bytes, {len(controls)} pairs")


if __name__ == "__main__":
    main()
