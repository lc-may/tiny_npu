"""Run the five MLCommons Tiny KWS fixtures entirely on the P6 NPU.

Start with work/p1/u55_32_npu from evaluation/npu/u55/replay_u55_32.py
--prepare-board. Run python3 -B -m dv.p6_kws to pack and C-check the
programs. After RTL replay, add --check to verify all 12 tensors per sample.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
from zlib import crc32

from dv.tn_model_vectors import A, B, BASE, DESC, LIST, packet

SOURCE = Path("work/p1/u55_32_npu")
if not SOURCE.exists() and Path("work/p1/u55_32_p4").is_dir():
    SOURCE = Path("work/p1/u55_32_p4")  # Read-only fallback for archived fixtures.
FOLDER = Path("work/p6/kws")
RUNNER = Path("work/tn_model_p6/reference_runner")
WINDOW = 1 << 12
IM2COL_BYTES = 25 * 5 * 40


def rewrite(plan, params):
    """Replace the CPU im2col and first PW with one 10x4 stride-2 window."""
    if len(plan) != 15 * 64 or struct.unpack_from("<6I", plan) != (0x59484e54, 1, 2, 12, 192, 960):
        raise ValueError("Expected TNHY-v1 with two stages and 12 NPU instructions")
    cpu, segment, *rows = DESC.iter_unpack(plan[64:])
    first = rows[0]
    if (cpu[:4] != (8, A, 0, B) or cpu[6:16] != (49, 10, 1, 40, 25, 5, 4, 5, 1, 1)
            or cpu[23:] != (0x0a04, 0x0202, 0, 0) or segment[:3] != (0, 0, 12)
            or first[:6] != (0x01010002, B, 0, A, BASE, BASE + 40*64)
            or first[6:12] != (25, 5, 40, 64, 25, 5) or first[16] != cpu[16]
            or first[17] != -128 or rows[-1][3] != B):
        raise ValueError("Unexpected KWS input, window, zero point or tensor slots")

    # [OC4][40 positions][4 output lanes] becomes [OC4][10][4][4 IC][4 lanes].
    # Only input channel zero carries an MFCC value. Existing qparams and
    # every subsequent parameter are unchanged, with their pointers relocated.
    end = first[5] - BASE
    weights = b"".join(params[i:i+4] + bytes(12) for i in range(0, end, 4))
    delta = len(weights) - end
    swap = {B: A, A: B}
    program = bytearray()
    for i, row in enumerate(rows):
        d = list(row)
        if d[2] or d[1] != (B if i % 2 == 0 else A) or d[3] != swap[d[1]]:
            raise ValueError(f"Unexpected KWS allocation at index {i}")
        # With one fewer stage the former PW now consumes the original A.
        d[1], d[3] = swap[d[1]], swap[d[3]]
        if i == 0:
            d[0] = 0x01000000 | (2 << 16) | WINDOW | 14
            d[6:9] = [49, 10, 4]
            d[12:16] = cpu[12:16]
            d[22] = (4 - 1) | ((10 - 1) << 4) | (1 << 8)
        for field in (4, 5):
            if d[field] and (i or field == 5):
                if not BASE + end <= d[field] < BASE + len(params):
                    raise ValueError(f"Bad parameter pointer at index {i}")
                d[field] += delta
        program += DESC.pack(*d)
    return bytes(program), weights + params[end:]


def sample(name, check):
    source = SOURCE / name
    path = FOLDER / (name + ".cmd")
    cmd, params = rewrite(source.with_suffix(".hybrid").read_bytes(),
                          source.with_suffix(".hybrid.params").read_bytes())
    image = source.with_suffix(".hybrid.rgbx").read_bytes()
    gold = source.with_suffix(".gold").read_bytes()
    reference = source.with_suffix(".reference").read_bytes()
    expected = reference[IM2COL_BYTES:]
    if (len(image) != 49*10*4 or len(gold) != 12 or len(expected) != 72088
            or reference != source.with_suffix(".hybrid.tensors").read_bytes()
            or expected[-12:] != gold):
        raise ValueError(f"{name}: invalid KWS reference or hybrid RTL trace")
    payloads = {path: cmd, path.with_suffix(".cmd.params"): params,
                path.with_suffix(".cmd.rgbx"): image, FOLDER / (name + ".gold"): gold}
    for file, data in payloads.items():
        if check:
            if file.read_bytes() != data:
                raise ValueError(f"{file}: stale payload")
        else:
            file.write_bytes(data)
    trace = FOLDER / (name + ".reference.tensors")
    result = subprocess.run([RUNNER, path, str(path) + ".params", "-", str(path) + ".rgbx", trace],
                            env=dict(os.environ, TN_MODEL_STATS="1"), capture_output=True)
    if result.returncode:
        raise ValueError(f"{name}: {result.stderr.decode()}")
    status, index, reads, writes = map(int, result.stderr.split())
    if (status != 2 or index != 11 or writes*4 != len(expected)
            or result.stdout[A-BASE:A-BASE+12] != gold or trace.read_bytes() != expected):
        raise ValueError(f"{name}: P6 C output, trace or DMA count mismatch")
    if check:
        count, size, cycles, rd, wr = map(int, path.with_suffix(".cmd.stats").read_text().split())
        if ((count, size, rd, wr) != (12, len(expected), reads, writes)
                or path.with_suffix(".cmd.tensors").read_bytes() != expected):
            raise ValueError(f"{name}: P6 RTL trace or counters differ from C")
        print(f"PASS {name} RTL {cycles} cycles")
    print(f"PASS {name} C11 12 tensors, {len(expected)} B, R {reads} W {writes}, "
          f"output 12 B crc={crc32(gold):08X}")
    return dict(name=name, count=12, cmd=packet(FOLDER, path.name, LIST-BASE),
                image=packet(FOLDER, path.name + ".rgbx", A-BASE),
                heads=[dict(address=A, bytes=12, stride=1)], read_words=reads, write_words=writes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="also check saved P6 RTL traces and DMA counters")
    args = parser.parse_args()
    names = [c["name"] for c in json.loads((SOURCE / "plan.json").read_text())["cases"] if c.get("hybrid")]
    if len(names) != 5 or len(set(names)) != 5:
        raise ValueError("Expected five hybrid KWS samples")
    FOLDER.mkdir(exist_ok=True, parents=True)
    rows = [sample(name, args.check) for name in names]
    params = (FOLDER / (names[0] + ".cmd.params")).read_bytes()
    if any((FOLDER / (name + ".cmd.params")).read_bytes() != params for name in names):
        raise ValueError("KWS samples require identical weight banks")
    plan = dict(target="p2_p6", params=packet(FOLDER, names[0] + ".cmd.params", 0), cases=rows)
    manifest = FOLDER / "plan.json"
    if args.check:
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("Stale board plan")
    else:
        manifest.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"PASS {len(rows)} all-NPU KWS samples, {len(params)} parameter bytes")


if __name__ == "__main__":
    main()
