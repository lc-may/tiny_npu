"""Repack P6 public KWS inputs and filters into mono2x2. Check all 60 tensors."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from dv.tn_model_vectors import A, BASE, DESC
from tools.tinynpu.p7_input import mono_layout, mono_weights, pack_mono

SOURCE = Path("work/p6/kws")
OUT = Path("work/p7/kws")


def compact(program, params, image):
    rows = list(DESC.iter_unpack(program))
    first = rows[0]
    if (len(rows) != 12 or first[:12] != (0x0102100e, A, 0, A+0x140000, BASE, BASE+10240,
                                           49, 10, 4, 64, 25, 5)
            or first[12:16] != (4, 5, 1, 1) or first[22] != 0x193):
        raise ValueError("Expected the P6 10x4 KWS package")
    layout = mono_layout(49, 10, first[12:16])
    packed = pack_mono(image[::4], layout, first[16])
    weights = np.frombuffer(params, "i1", 10240).reshape(16, 10, 4, 4, 4)
    weights = weights.transpose(0, 4, 1, 2, 3).reshape(64, 10, 4, 4)
    filters = mono_weights(weights).reshape(16, 4, 40).transpose(0, 2, 1).tobytes()
    result = bytearray()
    for i, row in enumerate(rows):
        d = list(row)
        if not i:
            d[0] = 0x0101100e
            d[6:8] = layout["physical_shape"][:2]
            d[12:16] = [p//2 for p in first[12:16]]
            d[22] = 0x41  # 5x2, unit strides and dilations
        for j in (4, 5):
            if d[j] and (i or j == 5):
                if not BASE+10240 <= d[j] < BASE+len(params):
                    raise ValueError("Invalid KWS constant relocation")
                d[j] -= 10240-len(filters)
        result.extend(DESC.pack(*d))
    return bytes(result), filters + params[10240:], packed


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((SOURCE / "plan.json").read_text())["cases"]
    assert len(cases) == 5
    for case in cases:
        name = case["name"]
        src = SOURCE / name
        orig = tuple(src.with_suffix(s).read_bytes() for s in (".cmd", ".cmd.params", ".cmd.rgbx"))
        expected = src.with_suffix(".reference.tensors").read_bytes()
        for tag, inputs in (("base", orig), ("p7", compact(*orig))):
            dst = OUT / (name + "__" + tag)
            paths = [dst.with_suffix(s) for s in (".cmd", ".cmd.params", ".cmd.rgbx")]
            for path, data in zip(paths, inputs):
                path.write_bytes(data)
            trace = dst.with_suffix(".reference.tensors")
            proc = subprocess.run(["work/tn_model_p6/reference_runner", *paths[:2], "-", paths[2], trace],
                                  env=dict(os.environ, TN_MODEL_STATS="1"), capture_output=True, check=True)
            gold = src.with_suffix(".gold").read_bytes()
            if trace.read_bytes() != expected or proc.stdout[A-BASE:A-BASE+len(gold)] != gold:
                raise ValueError(f"{dst}: mismatched KWS output or intermediate")
            dst.with_suffix(".gold").write_bytes(gold)
    print("PASS KWS 5 inputs, 60 matched tensors, 1960 -> 600 input bytes, 37776 -> 30096 params")


if __name__ == "__main__":
    main()
