"""Deterministic packed TinyNPU vectors. All numerical results come from the C11 model."""
import argparse
import csv
import json
import os
import random
import re
import struct
import subprocess
from pathlib import Path

from tools.tinynpu.abi import TARGET
from sdk.app.u55_models.tools.common import P1_ROOT, REPO_ROOT, packet, write_vectors

BASE, A, B, C = 0x30000000, 0x30390000, 0x304D0000, 0x30610000
PARAM2, LIST, SCRATCH = 0x30630000, 0x30750000, 0x30760000
MODEL_DIR = REPO_ROOT / "work/tn_model_p7"
RUNNER = MODEL_DIR / "reference_runner"
FOLDER = P1_ROOT / MODEL_DIR.name
PED = REPO_ROOT / "evaluation/npu/yolo/ped035"
DESC = struct.Struct("<6I6H4B6bH4I")
CLIP, ADD, SILU = 256, 512, 1024


def desc(code, h, w, ci, co, *, x=A, y=B, rhs=0, step=1, flags=0, out=None,
         pads=(0, 0, 0, 0), zeros=(0, 0, 0, 0), scales=(0, 0, 0, 0), weights=0, qparams=0):
    oh, ow = out or ((h + step - 1) // step, (w + step - 1) // step)
    return DESC.pack(0x01000000 | step << 16 | flags | code, x, rhs, y, weights, qparams,
                     h, w, ci, co, oh, ow, *pads, *zeros, -33, 71, 0, *scales)


def vectors():
    rng = random.Random(20261229)

    def data(n):
        return bytes(rng.randrange(256) for _ in range(n))

    def mac(name, code, h, w, ci, co, step=1, flags=0, bank=BASE):
        side = 5 if code == 17 else 3 if code in (1, 3, 14) else 1
        k = side * side * (1 if code in (3, 17) else ci)
        channels = (co + 3) & ~3
        weights = bytes(rng.randint(-5, 5) & 255 for _ in range(k * channels))
        params = weights + b"".join(struct.pack("<iII", rng.randint(-250, 250), i % 3 + 1,
                                                max(3, k.bit_length() - 1))
                                     for i in range(channels))
        radius = side // 2
        pad = (radius - int(step == 2 and h % 2 == 0), radius,
               radius - int(step == 2 and w % 2 == 0), radius)
        zm = 0 if flags == SILU else -7
        cmd = desc(code, h, w, ci, co, step=step, flags=flags, pads=pad,
                   zeros=(-13, zm, 9, 17 if flags == ADD else zm),
                   scales=(3, 2, 5, 3) if flags == ADD else (0, 0, 0, 0),
                   rhs=C if flags == ADD else 0, weights=bank, qparams=bank + len(weights))
        return (name, cmd, data(h * w * ((ci + 3) & ~3)), params if bank == BASE else b"",
                params if bank == PARAM2 else b"", data(h * w * co) if flags == ADD else b"")

    yield mac("conv_rgb", 1, 5, 6, 3, 8, 2, CLIP)
    yield mac("pw_add", 2, 3, 5, 8, 12, flags=ADD)
    yield mac("pw_bank2", 2, 3, 7, 12, 8, flags=SILU, bank=PARAM2)
    yield mac("pw_tiles", 2, 2, 9, 1024, 4)
    yield mac("dw3", 3, 6, 5, 8, 8, 2, SILU)
    yield mac("fc_tail", 7, 1, 1, 12, 5)
    yield mac("dense_small", 14, 4, 5, 8, 8, 2, SILU)
    yield mac("dense_tiles", 14, 2, 7, 140, 4)
    yield mac("dense_reuse", 14, 2, 5, 144, 8, flags=CLIP)
    yield mac("dense_reload", 14, 2, 5, 456, 4)
    yield mac("dense_max", 14, 2, 2, 1280, 4, 2, CLIP)
    yield mac("dw5", 17, 4, 7, 8, 8, 2, SILU)

    def simple(name, code, *, h=3, w=5, ci=8, co=None, params=b"", rhs=b"", image=None, **kw):
        cmd = desc(code, h, w, ci, co or ci, rhs=C if rhs else 0,
                   weights=BASE if params else 0, qparams=BASE if params else 0, **kw)
        return (name, cmd, image or data(h * w * ((ci + 3) & ~3)), params, b"", rhs)

    yield simple("add", 4, rhs=data(120), zeros=(5, 5, -9, -2), scales=(3, 2, 5, 3))
    yield simple("add_sat", 4, rhs=data(120), scales=(0x7fffffff, 0, 0x7fffffff, 0))
    yield simple("relu", 5, zeros=(7, -1, 0, 7))
    yield simple("gap", 6, out=(1, 1), zeros=(-9, 0, 0, -9))
    yield simple("up2", 8, out=(6, 10), y=SCRATCH)
    yield simple("concat", 9, co=20, rhs=data(180))
    yield simple("slice", 10, ci=20, co=8, scales=(8, 0, 0, 0))
    yield simple("max5", 11, pads=(2, 2, 2, 2))
    yield simple("im2col", 12, w=6, co=72, step=2, pads=(1, 1, 0, 1), zeros=(-5, 0, 0, -5))
    yield simple("silu", 13, h=4, w=8, image=bytes(range(256)))
    for code, name in ((15, "maxpool"), (16, "avgpool")):
        yield simple(name, code, step=2, out=(2, 3), pads=(0, 1, 1, 1),
                     scales=(0x203, 0, 0, 0), zeros=(7, 0, 0, 7))
    yield simple("lut", 18, params=data(256))
    yield simple("lut16", 18, ci=16, scales=(16, 0, 0, 0), params=data(4096))
    for mode, length in enumerate((120, 8, 4)):
        yield simple(f"mul{mode}", 19, rhs=data(length), zeros=(-13, 0, 41, 7),
                     scales=(123456789, 31, mode, 0))
    table = b"".join(struct.pack("<I", 1 << max(0, 20 - i)) for i in range(256))
    for name, ci, params in (("softmax", 5, table), ("softmax_zero", 3, bytes(1024)),
                             ("softmax_cap", 1280, b"\xff" * 1024)):
        yield simple(name, 20, h=1, w=1, ci=ci, zeros=(1, 0, 0, -128), params=params)

    # Cover both sides of K=2048,
    # the largest resident patch, single OC4 fallback and partial tiles.
    yield mac("p0_k2016", 14, 3, 7, 224, 8, flags=SILU)
    yield mac("p0_k2052", 14, 3, 7, 228, 12, flags=CLIP)
    yield mac("p0_k4068", 14, 6, 8, 452, 8, 2)
    yield mac("p0_one_group", 14, 4, 7, 256, 4)
    yield mac("p0_dense256", 14, 16, 16, 256, 256)
    yield mac("p0_pw", 2, 3, 11, 1024, 12, flags=ADD)
    yield mac("p0_pw_c4", 2, 65, 65, 4, 8)
    yield simple("p0_gap", 6, h=3, w=7, ci=320, out=(1, 1))

    # A small graph with four live outputs, so all intermediate bytes can
    # also be read back from the board after a single list submission.
    cmd = (desc(5, 3, 5, 8, 8) + desc(6, 3, 5, 8, 8, x=B, y=C, out=(1, 1)) +
           desc(19, 3, 5, 8, 8, x=B, y=SCRATCH, rhs=C, scales=(1, 4, 1, 0)) +
           desc(9, 3, 5, 8, 16, x=SCRATCH, y=SCRATCH + 65536, rhs=B))
    yield "chain", cmd, data(120), b"", b"", b""

    # Repository-trained detector on a reproducible synthetic RGBX image.
    # Fill X with a nonzero byte to catch any accidental fourth-channel MAC.
    image = bytes(v for y in range(224) for x in range(224)
                  for v in (x, y, (x ^ y) & 255, 0x5a))
    yield ("ped035", (PED / "ped.cmd").read_bytes(), image,
           (PED / "ped.cmd.params").read_bytes(), b"", b"")

    # Keep the existing suite byte-identical. Exercise both banks, tails,
    # channel wrap inside the vector and the largest four-pixel PW read.
    yield simple("p1_add_tail", 4, h=5, w=7, ci=4, rhs=data(140), scales=(3, 2, 5, 3))
    yield simple("p1_mul_wrap", 19, ci=44, rhs=data(44), scales=(7, 5, 1, 0))
    yield simple("p1_mul_one", 19, ci=4, rhs=data(4), scales=(7, 5, 1, 0))
    yield simple("p1_mul_tail", 19, ci=12, rhs=data(180), scales=(7, 5, 0, 0))
    yield mac("p1_pw_max", 2, 3, 9, 1280, 8)

    for h, w, ci in [(16, 16, 16), (3, 3, 4), (9, 10, 12), (6, 7, 44),
                     (5, 11, 16), (4, 32, 256)]:
        for op, k, name in [(15, 3, "max3"), (16, 2, "avg2")]:
            yield simple(f"p2_{name}_{h}_{w}_{ci}", op, h=h, w=w, ci=ci, step=2,
                         out=((h-k)//2+1, (w-k)//2+1), scales=(257*k, 0, 0, 0),
                         zeros=(-17, 0, 0, -17))
    for h, w, ci in [(1, 1, 4), (1, 5, 8), (7, 1, 4), (3, 5, 12), (8, 10, 44),
                     (16, 16, 16), (2, 31, 264)]:
        yield simple(f"p2_bilinear_{h}_{w}_{ci}", 21, h=h, w=w, ci=ci,
                     out=(2*h, 2*w), zeros=(5, 0, 0, 5))
    # Same input, legacy two-stage and native results in separate slots.
    cmd = (desc(8, 7, 9, 8, 8, out=(14, 18), y=C) +
           desc(16, 14, 18, 8, 8, x=C, pads=(0, 1, 0, 1), scales=(514, 0, 0, 0)) +
           desc(21, 7, 9, 8, 8, out=(14, 18), y=SCRATCH))
    yield "p2_equivalence", cmd, data(7*9*8), b"", b"", b""

    # Non-power-of-two channels, independent source tails, exact and
    # partial 256-word packets, LUT16 channel wrap and the UP2 fallback.
    for w, ci in [(1, 4), (31, 264), (32, 256)]:
        yield simple(f"p3_up_{w}_{ci}", 8, h=2, w=w, ci=ci, out=(4, 2*w))
    for w, ci, co in [(17, 12, 32), (1, 4, 1280), (128, 8, 12)]:
        yield simple(f"p3_cat_{w}_{ci}", 9, h=3, w=w, ci=ci, co=co, rhs=data(3*w*(co-ci)))
    yield simple("p3_clip", 5, h=1, w=129, ci=8, image=bytes(range(256))*4 + bytes(8))
    yield simple("p3_lut", 18, h=1, w=128, ci=8, image=bytes(range(256))*4, params=data(256))
    yield simple("p3_lut16", 18, h=7, w=13, ci=16, scales=(16, 0, 0, 0), params=data(4096))
    for h, w, ci in [(1, 1, 4), (9, 11, 12), (8, 16, 64), (17, 43, 12), (9, 15, 68), (16, 16, 16)]:
        yield simple(f"p3_gap_{h}_{w}_{ci}", 6, h=h, w=w, ci=ci, out=(1, 1),
                     zeros=(-128, 0, 0, -128))
    yield simple("p3_gap_min", 6, h=224, w=224, ci=4, out=(1, 1),
                 zeros=(127, 0, 0, 127), image=b"\x80" * (224*224*4))

    # Include asymmetric SAME, partial pixel groups, mid-row tile transitions,
    # the exact line limit, oversized fallback, and wrap at input row 4.
    for h, w, ci, co, step in (
            (1, 1, 4, 4, 1), (1, 1, 512, 8, 1), (5, 1, 512, 4, 1),
            (7, 11, 12, 8, 1), (7, 12, 12, 8, 2), (12, 7, 8, 16, 2),
            (13, 127, 4, 4, 1), (13, 128, 4, 4, 2), (7, 129, 4, 4, 1),
            (32, 32, 16, 16, 1), (32, 32, 16, 32, 2), (16, 16, 32, 32, 1),
            (16, 16, 32, 64, 2), (8, 8, 64, 64, 1),
            (16, 16, 64, 64, 1), (8, 10, 128, 12, 2),
            (3, 5, 224, 8, 1), (3, 5, 228, 12, 1),
            (3, 5, 452, 12, 1), (1, 1, 256, 8, 1)):
        yield mac(f"p4_dense_{h}x{w}_{ci}_{co}_s{step}", 14, h, w, ci, co, step)

    # EW SUB, broadcast H and C. 36 channels require two 32-lane chunks per
    # pixel. Only the signed low byte of each RHS word is data.
    yield simple("ew_sub_hc", 22, h=2, w=3, ci=36, pads=(1 | 8 | 32, 0, 0, 0),
                 rhs=struct.pack("<3i", -11, 4, 37), scales=(1, 0, 1, 0))


def generate(runner):
    FOLDER.mkdir(parents=True, exist_ok=True)
    cases, codes = [], set()
    for name, cmd, image, params, extra, rhs in vectors():
        file = name + ".cmd"
        write_vectors(FOLDER, name, cmd, params, image)
        case = dict(name=name, count=len(cmd) // 64, heads=[],
                    cmd=packet(FOLDER, file, LIST - BASE),
                    image=packet(FOLDER, file + ".rgbx", A - BASE))
        for key, blob, addr in (("params", params, BASE), ("params2", extra, PARAM2), ("rhs", rhs, C)):
            if blob:
                (FOLDER / (file + "." + key)).write_bytes(blob)
                case[key] = packet(FOLDER, file + "." + key, addr - BASE)
        trace = FOLDER / (name + ".reference.tensors")
        args = [runner, FOLDER / file, FOLDER / (file + ".params"),
                FOLDER / (file + ".params2") if extra else "-", FOLDER / (file + ".rgbx"), trace]
        if rhs:
            args.append(FOLDER / (file + ".rhs"))
        proc = subprocess.run(args, capture_output=True, env=dict(os.environ, TN_MODEL_STATS="1"))
        if proc.returncode:
            raise RuntimeError(f"{name}: {proc.stderr.decode()}")
        status, index, reads, writes = map(int, proc.stderr.split())
        assert status == 2 and index == case["count"] - 1 and len(proc.stdout) == 8 << 20
        case.update(read_words=reads, write_words=writes)
        for row in DESC.iter_unpack(cmd):
            codes.add(row[0] & 255)
            addr, size = row[3], row[10] * row[11] * ((row[9] + 3) & ~3)
            case["heads"].append(dict(address=addr, bytes=size, stride=0))
        assert trace.stat().st_size == writes * 4
        if name == "ped035":
            # Earlier feature slots are overwritten. Read only live heads on FPGA.
            heads = json.loads((PED / "ped.json").read_text())["heads"]
            case["heads"] = [dict(address=h["address"], stride=h["stride"],
                                  bytes=h["h"] ** 2 * h["channels"]) for h in heads]
        gold = bytearray()
        for head in case["heads"]:
            offset = head["address"] - BASE
            gold.extend(proc.stdout[offset:offset + head["bytes"]])
        if name == "ped035":
            legacy = [runner.with_name("ped_ref"), args[1], args[2],
                      *(str(h[k]) for h in case["heads"] for k in ("address", "bytes")), args[4]]
            if subprocess.check_output(legacy) != gold:
                raise ValueError("ped035: legacy scalar and C11 model differ")
            print(f"PASS ped035: three heads, {len(gold)} bytes equal independent scalar reference")
        else:
            assert trace.read_bytes() == gold
        if name == "p2_equivalence":
            assert gold[2016:4032] == gold[4032:]
        if name == "ew_sub_hc":
            expected = bytes(max(-128, min(127, value - (-11, 4, 37)[i // 36 % 3])) & 255
                             for i, value in enumerate(memoryview(image).cast("b")))
            assert gold == expected and (reads, writes) == (66, 54)
        (FOLDER / (name + ".gold")).write_bytes(gold)
        cases.append(case)
    assert codes == set(range(1, 23))
    plan = dict(target=TARGET, cases=cases)
    (FOLDER / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"PASS C model: {len(cases)} lists, {len(codes)} opcodes, "
          f"{sum(c['count'] for c in cases)} tensors, {4*sum(c['write_words'] for c in cases)} bytes")


def capture_dir(folder, tag=None, archive=None):
    """Resolve SDK output, without falling back if a new or tagged run failed."""
    if tag is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
            raise ValueError("Invalid run tag")
        return folder / ("board-npu-" + tag)
    current = folder / "board-npu"
    if archive and not current.exists():
        previous = folder / ("board-" + archive)
        if previous.is_dir():
            print(f"Using archived capture {previous}")
            return previous
    return current


def compare(board, tag=None):
    plan = json.loads((FOLDER / "plan.json").read_text())
    cases = plan["cases"]
    if plan.get("target") != TARGET or len(cases) != 104 or len({c["name"] for c in cases}) != 104:
        raise ValueError("Expected the complete P7 C model suite. Run bash dv/run_tn_model.sh --rtl")
    rows = []
    if board:
        folder = capture_dir(FOLDER, tag)
    for case in cases:
        name = case["name"]
        if (FOLDER / (name + ".cmd.tensors")).read_bytes() != (FOLDER / (name + ".reference.tensors")).read_bytes():
            raise ValueError(f"{name}: RTL trace differs from standalone C")
        n, size, cycles, reads, writes = map(int, (FOLDER / (name + ".cmd.stats")).read_text().split())
        if (n, size, reads, writes) != (case["count"], 4 * case["write_words"],
                                        case["read_words"], case["write_words"]):
            raise ValueError(f"{name}: RTL counts differ from standalone C")
        if board:
            raw = (folder / (name + "-npu.raw")).read_bytes()
            stats = json.loads((folder / (name + "-npu.json")).read_text())
            if raw != (FOLDER / (name + ".gold")).read_bytes() or (
                    stats["rc"], stats["status"], stats["index"], stats["reads"], stats["writes"]
            ) != (0, 2, n - 1, reads, writes):
                raise ValueError(f"{name}: board output or counters differ from standalone C")
            rows.append(dict(case=name, commands=n, rtl_bytes=size, board_bytes=len(raw),
                             read_words=reads, write_words=writes, rtl_clocks=cycles,
                             board_clocks=stats["cycles"], board_hz=stats["hz"], result="PASS"))
    print(f"PASS standalone C vs RTL: {len(cases)} lists, all tensors and DMA word counts")
    if board:
        with (FOLDER / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"PASS FPGA: {len(rows)} lists, {sum(r['board_bytes'] for r in rows)} bytes read back")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runner", type=Path)
    mode.add_argument("--board", action="store_true", help="also verify saved FPGA raw data and statistics")
    parser.add_argument("--run-tag", help="SDK -RunTag for --board")
    args = parser.parse_args()
    if args.run_tag is not None and not args.board:
        parser.error("--run-tag requires --board")
    if args.runner:
        generate(args.runner.resolve())
    else:
        compare(args.board, args.run_tag)
