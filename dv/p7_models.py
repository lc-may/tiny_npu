"""Prepare the P7 residual scheduling comparison on P6 hardware.

Run from repo root using the TinyNPU Python environment with the P1 public
classifier inputs already staged. Kept tensors must match the original
program byte-for-byte, including the final physical address and OC4 tail.
"""
import argparse
import csv
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

from tools.tinynpu.abi import BASE
from tools.tinynpu.optimizations.residual_fusion import optimize_commands
from tools.tinynpu.reference import build_reference


SOURCE = Path("work/p1/p2_public")
OUT = Path("work/p7/models")
MODELS = ("resnet8", "lite0", "mbv2", "vww")
SAMPLES = ("FudanPed00001", "FudanPed00006", "PennPed00002")
DESC = struct.Struct("<16I")


def _chunks(commands, trace):
    start = 0
    parts = []
    for d in DESC.iter_unpack(commands):
        size = (d[8] & 65535) * (d[8] >> 16) * (((d[7] >> 16) + 3) & ~3)
        parts.append(trace[start:start+size])
        start += size
    if start != len(trace):
        raise ValueError("C model trace length does not match descriptor shapes")
    return parts


def _run(runner, folder, name, commands, blobs, check):
    for ext, content in {**blobs, ".cmd": commands}.items():
        path = folder / (name + ext)
        if not check:
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise ValueError(f"{path}: stale input or model")
    cmd = folder / (name + ".cmd")
    second = str(cmd) + ".params2" if ".cmd.params2" in blobs else "-"
    output = folder / (name + ".reference.tensors")
    proc = subprocess.run([runner, cmd, str(cmd) + ".params", second, str(cmd) + ".rgbx", output],
                          capture_output=True, env=dict(os.environ, TN_MODEL_STATS="1"))
    if proc.returncode:
        raise ValueError(f"{name}: {proc.stderr.decode()}")
    status, idx, reads, writes = map(int, proc.stderr.split())
    trace = output.read_bytes()
    count = len(commands) // DESC.size
    if (status, idx, writes*4) != (2, count-1, len(trace)):
        raise ValueError(f"{name}: C model status/length mismatch")
    addr = DESC.unpack_from(commands, -DESC.size)[3]
    gold = blobs[".gold"]
    if proc.stdout[addr-BASE:addr-BASE+len(gold)] != gold:
        raise ValueError(f"{name}: changed final output")
    if check:
        n, total, cycles, rd, wr = map(int, Path(str(cmd) + ".stats").read_text().split())
        if ((n, total, rd, wr) != (count, len(trace), reads, writes)
                or Path(str(cmd) + ".tensors").read_bytes() != trace):
            raise ValueError(f"{name}: RTL trace/counters differ from C")
        print(f"PASS {name} BL4 RTL {cycles} cycles", flush=True)
    return _chunks(commands, trace), reads, writes, addr


def _model(runner, folder, model, sample, check):
    stem = f"{model}__{sample}"
    original = (SOURCE / (stem + ".cmd")).read_bytes()
    blobs = {ext: (SOURCE / (stem + ext)).read_bytes()
             for ext in (".cmd.params", ".cmd.rgbx", ".gold")}
    second = SOURCE / (stem + ".cmd.params2")
    if second.exists():
        blobs[".cmd.params2"] = second.read_bytes()
    gold = blobs[".gold"]
    expected = _chunks(original, (SOURCE / (stem + ".reference.tensors")).read_bytes())
    final = DESC.unpack_from(original, -DESC.size)[3]
    for variant in ("base", "p7", "all"):
        name = stem + "__" + variant
        if variant == "base":
            commands, ids = original, list(range(len(expected)))
        else:
            commands, ids = optimize_commands(original, second_bank=second.exists(),
                                               policy="cost" if variant == "p7" else "all")
        parts, rd, wr, addr = _run(runner, folder, name, commands, blobs, check)
        if addr != final or parts[-1] != gold or len(parts) != len(ids):
            raise ValueError(f"{name}: output layout changed")
        kept = 0
        for i, part in zip(ids, parts):
            if i is not None:
                if part != expected[i]:
                    raise ValueError(f"{name}: original tensor {i} changed")
                kept += len(part)
        if variant == "base":
            base_rd, base_wr = rd, wr
        elif rd - base_rd != wr - base_wr:
            raise ValueError(f"{name}: unexpected change in non-intermediate DMA")
        dropped = sorted(set(range(len(expected))) - set(ids))
        inserted = [i for i, src in enumerate(ids) if src is None]
        print(f"PASS {name} C11 {len(ids)} descriptors, retained {kept} B, R {rd} W {wr}", flush=True)
        yield dict(case=name, model=model, sample=sample, variant=variant, commands=len(ids),
                   read_words=rd, write_words=wr, trace_B=4*wr, retained_B=kept,
                   output_address=hex(addr), output_B=len(gold), crc32=f"{zlib.crc32(gold):08X}",
                   dropped=" ".join(map(str, dropped)), inserted=" ".join(map(str, inserted)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="also require RTL results for selected samples")
    parser.add_argument("--sample", choices=SAMPLES, action="append", help="limit samples for --check")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.sample and not args.check:
        parser.error("--sample only applies to --check")
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="tn-p7-models-") as tmp:
        runner = Path(tmp) / "reference_runner"
        build_reference(runner, "cc")
        rows = [r for model in MODELS for sample in (args.sample or SAMPLES)
                for r in _model(runner, folder, model, sample, args.check)]
    if not args.check:
        with (folder / "stats.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
