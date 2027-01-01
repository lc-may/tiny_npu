"""Host-only INT8 rounding study for the pinned Lite0 and ResNet8 graphs.

Run OPENBLAS_NUM_THREADS=1 python -B -m evaluation.npu.v2.design.rounding
from the repository root in the SDK U55 environment. Requires the cached
TFLite models and work/p7/models base command, image and reference traces.

Each mode propagates its own activations from the input. LiteRT BUILTIN_REF
provides observations only. The base schedule exposes pre-fusion ADD tensors.
Negative temporary IDs and physical tail lanes have no LiteRT counterpart.
The baseline must reproduce every archived byte, including tails, and the
final P7 output digest. Intervention modes are NumPy experiments only. Their
results on three shared photos per model do not establish general kernel
equivalence, classification accuracy, or FPGA behavior.
"""

import csv
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from zlib import crc32

from ai_edge_litert.interpreter import Interpreter, OpResolverType
import numpy as np

from sdk.app.u55_models.tools.audit import graph
from sdk.app.u55_models.tools.common import P1_ROOT, REPO_ROOT
from sdk.app.u55_models.tools.p1_models import SOURCES
from sdk.app.u55_models.tools.public_cnn import compile_graph
from sdk.app.u55_models.tools.vww import CASES
from tools.tinynpu.v1.abi import (
    A,
    ADD,
    BASE,
    CONV3,
    DENSE3,
    DESC_FIELDS,
    DW,
    DW5,
    FC,
    GAP,
    PARAM2,
    PW,
    SOFTMAX,
    align4,
)

REPORTS = Path(__file__).resolve().parents[1] / "reports"
ARTIFACTS = REPO_ROOT / "work/p7/models"
MODES = (
    "baseline",
    "conv_precision",
    "conv_double",
    "add_common",
    "gap_raw",
    "conv_double+add_common",
    "conv_double+add_common+gap_raw",
    "conv_double+add_common+gap_raw+fc_double",
)


def rounded(x, divisor):
    """Integer division with ties away from zero."""
    return np.sign(x) * ((np.abs(x) + divisor // 2) // divisor)


def normalized(x, ratio, double=True):
    """Preserve a normalized Q31 mantissa. Isolate coefficient precision
    by optionally deferring both shifts to a single rounding operation.
    """
    fraction, exponent = np.frexp(np.asarray(ratio, np.float64))
    q = np.floor(fraction * (1 << 31) + 0.5).astype(np.int64)
    carry = q == 1 << 31
    exponent = exponent.astype(np.int64) + carry
    q = np.where(carry, q // 2, q)
    if np.any((exponent > 0) | (exponent < -31)):
        raise ValueError("Outside the study's nonpositive exponent range")
    product = x * q
    if not double:
        return rounded(product, np.int64(1) << (31 - exponent))
    # Signed rounding high multiply, then rounding divide by a power of two.
    high = (product + (1 << 30)) >> 31
    return rounded(high, np.int64(1) << -exponent)


def add(x, rhs, d, scales, common):
    a, b = x - d[17], rhs - d[18]
    if common:
        sx, sr, sy = scales
        unit = 2 * max(sx, sr)
        left = normalized(a << 20, sx / unit)
        right = normalized(b << 20, sr / unit)
        return normalized(left + right, unit / ((1 << 20) * sy))
    lm, ls, rm, rs = d[23:27]
    return rounded(a * lm, 1 << ls) + rounded(b * rm, 1 << rs)


def constants(d, banks):
    """Unpack physical OC4 groups and per-channel bias/multiplier/shift."""
    op, ci, co = d[0] & 255, d[8], d[9]
    size = 5 if op == DW5 else 3 if op in (CONV3, DENSE3, DW) else 1
    k = size * size * (1 if op in (DW, DW5) else ci)
    base = PARAM2 if d[4] >= PARAM2 else BASE
    bank = banks[base]
    w = np.frombuffer(bank, np.int8, k * align4(co), d[4] - base)
    weights = w.reshape(-1, k, 4).transpose(1, 0, 2).reshape(k, -1)[:, :co]
    q = np.frombuffer(bank, "<i4", co * 3, d[5] - base).reshape(co, 3).astype(np.int64)
    return weights, q.T, size


def mac(x, d, packed, ratio, modes):
    op, step = d[0] & 255, (d[0] >> 16) & 3
    weights, (bias, mult, shift), size = packed
    x = x[:, :, : d[8]] - d[16]
    if size > 1:
        x = np.pad(x, (d[12:14], d[14:16], (0, 0)))
        x = np.lib.stride_tricks.sliding_window_view(x, (size, size), axis=(0, 1))[::step, ::step]
        x = x.transpose(0, 1, 3, 4, 2)
    if op in (DW, DW5):
        acc = np.einsum("hwxyc,xyc->hwc", x, weights.reshape(size, size, -1))
    else:
        # Integer products and every partial sum fit exactly in binary64
        # (at most 1280 terms of magnitude 255*128 in these two graphs).
        rows = x.reshape(d[10] * d[11], -1)
        acc = (rows.astype(np.float64) @ weights.astype(np.float64)).astype(np.int64)
        acc = acc.reshape(d[10], d[11], d[9])
    acc += bias
    if ratio is not None:
        if (op == FC and "fc_double" in modes) or (op != FC and "conv_double" in modes):
            return normalized(acc, ratio)
        if op != FC and "conv_precision" in modes:
            return normalized(acc, ratio, double=False)
    return rounded(acc * mult, np.int64(1) << shift)


def program(key):
    # Prevent the SDK fixture helper from attempting to fetch absent inputs.
    if key == "lite0" and sha256((P1_ROOT / "lite0.tflite").read_bytes()).hexdigest() != SOURCES[key][3]:
        raise ValueError("Lite0 model digest mismatch")
    extra = bytearray()
    data, commands, params, layers, _, schedule = compile_graph(key, extra=extra, with_softmax=True)
    _, g, nodes = graph(data)
    banks = {BASE: params, PARAM2: extra}
    steps = []
    for d, (tid, length, _), row in zip(DESC_FIELDS.iter_unpack(commands), layers, schedule, strict=True):
        op = d[0] & 255
        node = nodes[row["node"]][1]
        if d[0] & 0xFE00 or d[17] != d[19] and op != ADD:
            raise ValueError("Only the original unfused classifier commands are supported")
        y_scale = g.Tensors(node.Outputs(0)).Quantization().Scale(0)
        x_scale = g.Tensors(node.Inputs(0)).Quantization().Scale(0)
        packed = ratio = None
        if op == ADD:
            ratio = x_scale, g.Tensors(node.Inputs(1)).Quantization().Scale(0), y_scale
        elif op == SOFTMAX:
            packed = np.frombuffer(params, "<u4", 256, d[4] - BASE).astype(np.int64)
        elif op in (CONV3, PW, DW, DW5, DENSE3, FC):
            packed = constants(d, banks)
            if tid >= 0:  # exclude synthetic stride-two sampling
                sw = g.Tensors(node.Inputs(1)).Quantization().ScaleAsNumpy().astype(np.float64)
                ratio = sw * x_scale / y_scale
        elif op != GAP:
            raise ValueError(f"Unsupported opcode {op}")
        steps.append((d, tid, length, packed, ratio))
    return data, commands, banks, steps


def replay(steps, image, mode):
    modes = set(mode.split("+"))
    ram = {A: image.astype(np.int64)}
    for d, _, size, packed, ratio in steps:
        x, op = ram[d[1]], d[0] & 255
        if op == ADD:
            out = add(x, ram[d[2]], d, ratio, "add_common" in modes) + d[19]
        elif op == GAP:
            zero = 0 if "gap_raw" in modes else d[16]
            out = rounded((x - zero).sum((0, 1), keepdims=True), d[6] * d[7]) + zero
        elif op == SOFTMAX:
            # Keep TinyNPU's Q20 softmax table and integer normalization in every mode.
            x = x[:, :, : d[8]]
            exp = packed[x.max() - x]
            out = (256 * exp + exp.sum() // 2) // exp.sum() - 128
        else:
            out = mac(x, d, packed, ratio, modes) + d[17]
        out = np.clip(out, d[20], d[21])
        if d[9] % 4:
            out = np.pad(out, ((0, 0), (0, 0), (0, -d[9] % 4)), constant_values=d[19])
        if out.size != size:
            raise ValueError("Unexpected tensor length")
        ram[d[3]] = out
        yield out.ravel().astype(np.int8)


def measure(values, reference, steps):
    errors = {}
    for i, (out, target) in enumerate(zip(values, reference, strict=True)):
        if target is not None:
            diff = np.abs(out[: target.size].astype(np.int16) - target)
            errors[i] = (int(np.count_nonzero(diff)), int(diff.max()), int(diff.sum()))
    count = len(errors)
    mismatched = [i for i, e in errors.items() if e[0]]
    k = len(steps)
    first_add = next(i for i, (d, *_) in enumerate(steps) if d[0] & 255 == ADD)
    gap = next(i for i, (d, *_) in enumerate(steps) if d[0] & 255 == GAP)
    output = values[-1][: reference[-1].size]
    winner = int(reference[-1].argmax())
    top = int(output.argmax())
    rival = next(int(i) for i in np.argsort(-reference[-1].astype(int), kind="stable") if i != winner)
    return dict(
        tensors=count,
        matched_tensors=count - len(mismatched),
        first_diff_cmd=mismatched[0] if mismatched else "",
        max_tensor_lsb=max(e[1] for e in errors.values()),
        unequal_elements=sum(e[0] for e in errors.values()),
        stem_unequal=errors[0][0],
        first_add_cmd=first_add,
        first_add_unequal=errors[first_add][0],
        gap_unequal=errors[gap][0],
        logits_unequal=errors[k - 2][0],
        max_logit_lsb=errors[k - 2][1],
        output_unequal=errors[k - 1][0],
        max_output_lsb=errors[k - 1][1],
        mae_output_lsb=round(errors[k - 1][2] / output.size, 8),
        top1=top,
        ref_top1=winner,
        top1_equal=int(top == winner),
        ref_second=rival,
        logit_winner=int(values[-2][winner]),
        logit_second=int(values[-2][rival]),
        ref_logit_winner=int(reference[-2][winner]),
        ref_logit_second=int(reference[-2][rival]),
    )


def study(key, records):
    data, commands, banks, steps = program(key)
    net = Interpreter(
        model_content=data,
        experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
    )
    net.allocate_tensors()
    (inp,) = net.get_input_details()
    (output,) = net.get_output_details()
    _, h, w, _ = inp["shape"]
    for sample in CASES[:3]:
        name = f"{key}__{sample}"
        stem = ARTIFACTS / (name + "__base")
        for suffix, raw in (
            (".cmd", commands),
            (".cmd.params", banks[BASE]),
            (".cmd.params2", banks[PARAM2]),
        ):
            if raw and raw != stem.with_suffix(suffix).read_bytes():
                raise ValueError(f"{name} archived program changed")
        image = np.fromfile(stem.with_suffix(".cmd.rgbx"), np.int8).reshape(h, w, 4)
        x = image[None, :, :, :3].astype(np.int16)
        if inp["dtype"] == np.uint8:
            x += 128
        net.set_tensor(inp["index"], x.astype(inp["dtype"]))
        net.invoke()
        reference = [net.get_tensor(tid).ravel() if tid >= 0 else None for _, tid, *_ in steps]
        boundary = net.get_tensor(output["index"]).ravel().astype(np.int16)
        np.testing.assert_array_equal(
            boundary, reference[-1].astype(np.int16) + (128 if key == "lite0" else 0)
        )
        for mode in MODES:
            values = list(replay(steps, image, mode))
            if mode == "baseline":
                if b"".join(values) != stem.with_suffix(".reference.tensors").read_bytes():
                    raise ValueError(f"{name} baseline differs from original trace")
                rows = [r for r in records if r["case"] == name + "__p7"]
                if not rows or any(
                    r["result"] != "PASS"
                    or r["image_crc32"] != f"{crc32(image):08X}"
                    or r["board_sha256"] != sha256(values[-1]).hexdigest()
                    for r in rows
                ):
                    raise ValueError(f"{name} archived P7 input or final output mismatch")
            stats = measure(values, reference, steps)
            yield dict(model=key, sample=sample, mode=mode, **stats, litert=version("ai-edge-litert"))


def main():
    with (REPORTS / "v2_pipe_bench.csv").open(newline="") as file:
        records = list(csv.DictReader(file))
    rows = [row for key in ("lite0", "resnet8") for row in study(key, records)]
    with (REPORTS / "v2_rounding_study.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for mode in MODES:
        selected = [r for r in rows if r["mode"] == mode]
        exact = sum(r["output_unequal"] == 0 for r in selected)
        matched = sum(r["matched_tensors"] for r in selected)
        total = sum(r["tensors"] for r in selected)
        print(f"Host {mode}: exact outputs {exact}/{len(selected)}, tensors {matched}/{total}")


if __name__ == "__main__":
    main()
