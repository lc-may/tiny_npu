"""Generate v2 TRANSPOSE_CONV fixtures with an independent scatter-add oracle.

Run python -B -m dv.npu.v2.transpose_conv [v2_tconv] in the TinyNPU environment.
"""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import tempfile

import numpy as np

from tools.tinynpu.v1.abi import A, B, BASE, align4
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.graph.transpose_conv import compile_transpose_conv
from .algebra import quant
from .suite import LIST, P1, bind, checked_name, packet


def scatter(image, kernel, stride, src, dst, scales, bias):
    """Accumulate unflipped IOHW taps from input positions into INT64 outputs."""
    h, w, ci = image.shape
    _, co, kh, kw = kernel.shape
    oh, ow = h * stride, w * stride
    top, left = (kh - stride) // 2, (kw - stride) // 2
    acc = np.zeros((oh, ow, co), dtype=np.int64)
    taps = kernel.astype(np.int64)
    for iy in range(h):
        for ix in range(w):
            for ic in range(ci):
                value = int(image[iy, ix, ic]) - src[1]
                for ky in range(kh):
                    for kx in range(kw):
                        oy, ox = iy * stride + ky - top, ix * stride + kx - left
                        if 0 <= oy < oh and 0 <= ox < ow:
                            acc[oy, ox] += value * taps[ic, :, ky, kx]
    out = bytearray()
    for pixel in acc.reshape(-1, co):
        for j in range(co):
            real = (int(pixel[j]) + bias[j]) * Decimal(src[0]) * Decimal(scales[j])
            out.append(quant(real, dst))
        out.extend([dst[1] & 255] * (-co % 4))
    return bytes(out)


def rejections():
    domain = 1, 0
    shape = 3, 2, 4
    kernel = np.ones((4, 5, 3, 3), dtype=np.int8)
    for dims, weights, options in (
        (shape, kernel, dict(stride=2)),
        (shape, kernel, dict(padding="VALID")),
        (shape, kernel, dict(dilation=2)),
        (shape, kernel, dict(groups=2)),
        (shape, kernel, dict(output_padding=1)),
        (shape, kernel.transpose(1, 0, 2, 3), {}),
        (shape, kernel.astype(float), {}),
        (shape, kernel, dict(bias=[1])),
        ((1, 1, 141), np.zeros((141, 1, 3, 3), dtype=np.int8), {}),
        ((1, 81, 4), np.zeros((4, 4, 2, 2), dtype=np.int8), dict(stride=2)),
        ((112, 16, 4), np.zeros((4, 20, 2, 2), dtype=np.int8), dict(stride=2)),
    ):
        try:
            compile_transpose_conv(dims, weights, domain, domain, **options)
        except ValueError:
            continue
        raise ValueError(f"Unexpectedly accepted {dims} {weights.shape} {options}")


def prepare(folder):
    rejections()
    rng = np.random.default_rng(2055)
    plan = dict(target=TARGET, abi=ABI_ID, cases=[])
    src, dst = (1 / 16, -9), (1 / 8, 13)
    for name, stride, padding, h, w, ci, co in (
        ("tconv3_impulse", 1, "SAME", 4, 5, 1, 3),
        ("tconv3_overlap", 1, "SAME", 5, 7, 5, 9),
        ("tconv3_max_k", 1, "SAME", 2, 3, 140, 4),
        ("tconv3_one_pixel", 1, "SAME", 1, 1, 4, 7),
        ("tconv2_phases", 2, "SAME", 5, 3, 3, 5),
        ("tconv2_valid", 2, "VALID", 2, 7, 8, 12),
        ("tconv2_row_limit", 2, "VALID", 3, 16, 4, 20),
    ):
        side = 4 - stride
        image = rng.integers(-128, 128, size=(h, w, ci), dtype=np.int8)
        weights = rng.integers(-7, 8, size=(ci, co, side, side), dtype=np.int8)
        image[0, 0, 0] = -128
        image[-1, -1, -1] = 127
        weights[0, 0, 0, 0] = -128
        weights[-1, -1, -1, -1] = 127
        if name == "tconv3_impulse":
            image.fill(src[1])
            image[2, 1, 0] += 16
            weights[0, 0] = np.arange(1, 10).reshape(3, 3)
        scales = [2.0 ** (-2 - j % 6) for j in range(co)]
        bias = [7 * j - 9 for j in range(co)]
        stream, params = compile_transpose_conv(
            image.shape, weights, src, dst, stride=stride, padding=padding, weight_scales=scales, bias=bias
        )
        gold = scatter(image, weights, stride, src, dst, scales, bias)
        data = np.pad(image, ((0, 0), (0, 0), (0, align4(ci) - ci)), constant_values=101).tobytes()
        item = dict(
            name=name,
            count=1 if stride == 1 else 3,
            words=len(stream) // 4,
            cmd=packet(folder, name + ".cmd", LIST, stream),
            params=packet(folder, name + ".params", 0, params),
            image=packet(folder, name + ".rgbx", A - BASE, data),
            heads=[dict(address=B, bytes=len(gold), stride=0)],
            transpose_conv=dict(shape=image.shape, filters=weights.shape, stride=stride, padding=padding),
        )
        (folder / (name + ".gold")).write_bytes(gold)
        bind(folder, plan, item)
        plan["cases"].append(item)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Prepared {len(plan['cases'])} transposed convolutions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", type=checked_name, default="v2_tconv")
    dst = P1 / parser.parse_args().suite
    if dst.exists() or not dst.name.startswith("v2_"):
        raise ValueError("Use a new v2_* suite directory")
    P1.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=P1) as tmp:
        staged = Path(tmp) / dst.name
        staged.mkdir()
        prepare(staged)
        staged.rename(dst)


if __name__ == "__main__":
    main()
