"""Build compact SRAM boundary vectors with python -B -m dv.npu.v2.ring."""

import argparse
import json
import tempfile
from pathlib import Path
from struct import pack

import numpy as np

from tools.tinynpu.v1.abi import A, B, BASE, DESC_FIELDS, DW, DW5, F_WINDOW, MAXPOOL, PW, npu_header
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.isa import encode
from . import pruned, suite


def _launch(op, image, expected, *, params=b"", weights=0, stride=1, pads=(0, 0, 0, 0),
            window=0, kernel=0, zx=0, zy=0):
    h, w, ci = image.shape
    oh, ow, co = expected.shape
    header = npu_header(op, stride, F_WINDOW if window else 0)
    desc = DESC_FIELDS.pack(
        header, A, 0, B, BASE if params else 0, BASE + weights if params else 0,
        h, w, ci, co, oh, ow, *pads, zx, zy, 0, zy, -128, 127, window, kernel, 0, 0, 0,
    )
    return encode(desc), params, image.tobytes(), expected.tobytes()


def _scaled(values, shift, zero):
    magnitude = (np.abs(values) + (1 << (shift - 1))) >> shift
    return np.clip(zero + np.sign(values) * magnitude, -128, 127).astype(np.int8)


def _depthwise(rng, width, stride, tall):
    # The independent reference works on the entire padded image. The RTL
    # rotates 8 or 16 rows and may split each row group across a bank pair.
    zx, zy = -11, 7
    if tall:
        h, kh, kw, dy, dx = 19, 8, 3, 2, 2
        top, left = 7, 2
        window = (kw - 1) | ((kh - 1) << 4) | ((stride - 1) << 8) | (1 << 9) | (1 << 10)
    else:
        h, kh, kw, dy, dx = 11, 5, 5, 1, 1
        top, left = 2, 2
        window = 0
    image = rng.integers(-128, 128, (h, width, 4), dtype=np.int8)
    weights = rng.integers(-4, 5, (kh, kw, 4), dtype=np.int8)
    bias = np.array([-23, 71, -4, 13], dtype=np.int32)
    padded = np.pad(image.astype(np.int32) - zx, ((top, top), (left, left), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * top + 1, 2 * left + 1), axis=(0, 1))
    full = np.einsum("hwcyx,yxc->hwc", windows[::stride, ::stride, :, ::dy, ::dx], weights)
    expected = _scaled(full + bias, 5, zy)
    params = weights.tobytes() + b"".join(pack("<iII", b, 1, 5) for b in bias)
    return _launch(
        DW if tall else DW5, image, expected, params=params, weights=weights.nbytes,
        stride=stride, pads=(top, top, left, left), window=window, zx=zx, zy=zy,
    )


def _maxpool(rng, width, channels):
    image = rng.integers(-128, 128, (3, width, channels), dtype=np.int8)
    windows = np.lib.stride_tricks.sliding_window_view(image, (3, 3), axis=(0, 1))
    expected = windows[:, ::2].max(axis=(-2, -1))
    return _launch(MAXPOOL, image, expected, stride=2, kernel=0x303)


def _pointwise(rng, channels):
    # 16 pixels exactly exhaust the four banks for C=1024. The next
    # pixel needs a new tile. A second OC4 exercises weight page ownership.
    image = rng.integers(-128, 128, (1, 17, channels), dtype=np.int8)
    weights = rng.integers(-4, 5, (8, channels), dtype=np.int8)
    expected = _scaled(image.astype(np.int32) @ weights.T, 8, 0)
    packed = weights.reshape(2, 4, channels).transpose(0, 2, 1).tobytes()
    params = packed + pack("<iII", 0, 1, 8) * 8
    return _launch(PW, image, expected, params=params, weights=len(packed))


def vectors():
    rng = np.random.default_rng(20270101)
    for width, stride in ((124, 1), (125, 1), (224, 2)):
        yield f"dw5_w{width}_s{stride}", _depthwise(rng, width, stride, False)
    for width, stride in ((50, 1), (51, 1), (114, 2)):
        yield f"dw8x3_d2_w{width}_s{stride}", _depthwise(rng, width, stride, True)
    # 1024 words per input row is the last fast three-row pooling case.
    for width, channels in ((32, 128), (41, 100)):
        yield f"max3_pitch{width * channels // 4}", _maxpool(rng, width, channels)
    for channels in (1024, 1028):
        yield f"pw_c{channels}", _pointwise(rng, channels)


def prepare(name):
    if not suite.checked_name(name).startswith("v2_"):
        raise ValueError("Choose a new v2_ suite name")
    dst = suite.P1 / name
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    suite.P1.mkdir(parents=True, exist_ok=True)
    plan = dict(target=TARGET, abi=ABI_ID, cases=[])
    with tempfile.TemporaryDirectory() as build, tempfile.TemporaryDirectory(dir=suite.P1) as tmp:
        reference = pruned.build_reference(build)
        root = Path(tmp)
        for key, (stream, params, data, gold) in vectors():
            trace, result = pruned.replay(reference, stream, params, data)
            if trace != [gold]:
                raise ValueError(f"{key}: C model differs from the NumPy reference")
            item = dict(
                name=key, count=1, words=len(stream) // 4,
                cmd=suite.packet(root, key + ".cmd", suite.LIST, stream),
                image=suite.packet(root, key + ".rgbx", A - BASE, data),
                heads=[dict(address=B, bytes=len(gold), stride=0)],
                read_words=result.reads, write_words=result.writes,
            )
            if params:
                item["params"] = suite.packet(root, key + ".params", 0, params)
            (root / (key + ".gold")).write_bytes(gold)
            suite.bind(root, plan, item)
            plan["cases"].append(item)
            print(f"C + NumPy PASS {key} ({len(gold)} output bytes)")
        (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        root.rename(dst)
    print(f"Ready for BL4 DV and FPGA: {name} ({len(plan['cases'])} cases)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", default="v2_ring")
    prepare(parser.parse_args().suite)
