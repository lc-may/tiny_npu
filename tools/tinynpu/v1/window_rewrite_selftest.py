"""Test convolution window rewrites, the expansion budget and the public package API."""

import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from onnx import helper

from .backend import compile_ir
from .conv_window_selftest import cases, fixture, oracle
from .elementwise_selftest import fixture as graph
from .frontend import calibrate, load_model
from .lower import lower
from .optimizations.mono_input import fold_mono_input
from .optimizations.window_rewrite import rewrite_windows
from .pipeline import compile_model
from .reference import build_reference, quantize_input

OUT = Path("work/compiler/window_rewrite")


def boundaries():
    """Exercise 30 hardware boundary cases, followed by six controls."""
    tests = []

    def add(name, kh, kw, ci=16, co=16, dm=0, s=1, d=1, pad="SAME", h=16, w=16):
        tests.append((name, kh, kw, ci, ci * dm if dm else co, dm, s, d, pad, h, w))

    add("native256", 3, 3, 256, 64)
    add("valid256", 3, 3, 256, 64, pad="VALID")
    add("dil256", 3, 3, 256, 64, d=2)
    for k, ci in [(5, 80), (5, 84), (7, 40), (7, 44)]:
        add(f"k{k}ci{ci}", k, k, ci, 32)
    for k in (15, 16, 17, 33):
        add(f"wide{k}", 1, k, pad="VALID", w=48)
    add("pad8", 1, 16, w=48)
    for dm in (0, 1):
        add(f"s3dm{dm}", 3, 3, dm=dm, s=3)
        add(f"d3dm{dm}", 3, 3, dm=dm, d=3)
    for w in (114, 115):
        add(f"dw5d2w{w}", 5, 5, dm=1, d=2, w=w)
    for k in (9, 8):
        add(f"dw{k}", k, k, dm=1)
    add("dw_mult2", 3, 3, dm=2)
    for k in (1, 3, 7):
        add(f"rgb{k}", k, k, 3, 32, s=2)
    add("oddci", 3, 3, 5)
    add("oddco", 3, 3, co=17)
    for ci in (1, 4):
        add(f"kws{ci}", 10, 4, ci, 64, s=2, h=49, w=10)
    for h in (224, 225):
        add(f"h{h}", 3, 3, h=h)
    for h in (64, 65):
        add(f"tall{h}", h, 1, pad="VALID", h=80)
    for dm in (0, 1):
        add(f"s4dm{dm}", 3, 3, dm=dm, s=4)
        add(f"d4dm{dm}", 3, 3, dm=dm, d=4)
    return tests


def save(name, pack, image, output):
    cmd = OUT / (name + ".cmd")
    cmd.write_bytes(pack["commands"])
    cmd.with_suffix(".cmd.params").write_bytes(pack["params"])
    cmd.with_suffix(".cmd.rgbx").write_bytes(image)
    trace = cmd.with_suffix(".reference.tensors")
    assert not pack["params2"]
    subprocess.run(
        [OUT / "runner", cmd, cmd.with_suffix(".cmd.params"), "-", cmd.with_suffix(".cmd.rgbx"), trace],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    gold = trace.read_bytes()[-pack["outputs"][0]["bytes"] :]
    assert gold == output
    cmd.with_suffix(".gold").write_bytes(gold)


def basic():
    x = np.random.default_rng(123).uniform(-6, 6, (1, 16, 16, 16)).astype("f")
    for i, case in enumerate(cases()):
        name = f"grid_{i:02d}"
        path = OUT / (name + ".onnx")
        pads = fixture(path, *case)
        model = load_model(path)
        ranges = calibrate(model, x)
        steps, tensors, key, ys = lower(model, ranges)
        (step,) = steps
        pack = compile_ir(steps, tensors, key, ys)
        image = quantize_input(x, tensors[key]["scale"], tensors[key]["zero"])
        dw, weights, _, sy, sx, d = case
        expected = oracle(image, step, dw, weights, pads, sy, sx, d)
        save(name, pack, image, expected.astype("i1").tobytes())
    assert i == 47
    print("PASS 48 Conv and DW windows match the NumPy integer reference")


def check_boundaries(tmp):
    rows = []
    for i, spec in enumerate(boundaries()):
        name, kh, kw, ci, co, dm, s, d, pad, h, w = spec
        oh, ow = [
            (n + s - 1) // s if pad == "SAME" else (n - 1 - d * (k - 1)) // s + 1
            for n, k in [(h, kh), (w, kw)]
        ]
        py, px = [max(0, (o - 1) * s + 1 + d * (k - 1) - n) for n, o, k in ((h, oh, kh), (w, ow, kw))]
        pads = [py // 2, px // 2, py - py // 2, px - px // 2]
        raw = np.random.default_rng(55).integers(
            -31, 32, (1 if dm else co, kh, kw, co if dm else ci), dtype="i1"
        )
        weights = (raw.transpose(3, 0, 1, 2) if dm else raw.transpose(0, 3, 1, 2)).astype("f") / 128
        node = helper.make_node(
            "Conv",
            ["x", "w"],
            ["y"],
            strides=[s, s],
            kernel_shape=[kh, kw],
            dilations=[d, d],
            group=ci if dm else 1,
            pads=pads,
        )
        path = OUT / (name + ".onnx")
        model = graph(path, (1, ci, h, w), (1, co, oh, ow), [node], weights)
        data = np.random.default_rng(123).uniform(-6, 6, (1, ci, h, w)).astype("f")
        ranges = calibrate(model, data)
        default, reason = 1, ""
        try:
            changed, plan = rewrite_windows(model)
        except ValueError as exc:
            if "above --max-weight-expansion" not in str(exc):
                raise
            default = 0
            changed, plan = rewrite_windows(model, max_expansion=16)
        try:
            steps, tensors, key, ys = lower(changed, calibrate(changed, data) if plan else ranges)
            steps, wire, layout = fold_mono_input(steps, tensors, key, ys)
            compile_ir(steps, wire, key, ys)
        except ValueError as exc:
            default, reason = 0, str(exc)
        row = dict(
            case=name,
            group="edge" if i < 30 else "control",
            kernel=f"{kh}x{kw}",
            ci=ci,
            co=co,
            stride=s,
            dilation=d,
            default_supported=default,
            expanded_supported=int(not reason),
            rejection=reason,
            params_B="",
            input_B="",
            commands="",
        )
        rows.append(row)
        if reason:
            continue
        np.save(tmp / "x.npy", data)
        dest = tmp / name
        result = compile_model(path, tmp / "x.npy", dest, max_weight_expansion=6 if default else 16)
        row.update(
            params_B=result["parameter_bytes"],
            input_B=result["input"]["bytes"],
            commands=result["command_count"],
        )
        sample = dest / "sample_0000"
        for ext in (".cmd", ".cmd.params", ".cmd.rgbx", ".gold", ".reference.tensors"):
            path.with_suffix(ext).write_bytes(sample.with_suffix(ext).read_bytes())
        if name == "kws1":
            assert result["input"]["bytes"] == 600 and result["parameter_bytes"] == 3328
            # The same input without mono2x2 must give byte-identical logical output.
            plain = compile_ir(*lower(model, ranges))
            image = quantize_input(data, tensors[key]["scale"], tensors[key]["zero"])
            check = tmp / "plain.cmd"
            check.write_bytes(plain["commands"])
            params = tmp / "plain.params"
            params.write_bytes(plain["params"])
            source = tmp / "plain.rgbx"
            source.write_bytes(image)
            trace = tmp / "plain.trace"
            subprocess.run(
                [OUT / "runner", check, params, "-", source, trace], check=True, stdout=subprocess.DEVNULL
            )
            assert path.with_suffix(".gold").read_bytes() == trace.read_bytes()
    with (OUT / "boundaries.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    assert [sum(r[k] for r in rows[:30]) for k in ("default_supported", "expanded_supported")] == [17, 20]
    assert sum(r["default_supported"] for r in rows[30:]) == 4
    print("PASS 30 boundaries and six controls, with explicit expansion cap")


def residuals(tmp):
    x = np.random.default_rng(123).uniform(-6, 6, (1, 16, 16, 16)).astype("f")
    np.save(tmp / "x.npy", x)
    for case in cases():
        dw, weights, pad, sy, sx, d = case
        if weights.shape[2:] != (7, 7) or (pad, sy, sx, d) != ("SAME", 1, 1, 1):
            continue
        name = "dw_7x7" if dw else "dense_7x7"
        path = OUT / (name + ".onnx")
        fixture(path, *case, residual=True)
        for tag in ("split", "scheduled"):
            dst = tmp / (name + "__" + tag)
            m = compile_model(path, tmp / "x.npy", dst, fuse_residuals=(tag == "scheduled"))
            assert m["command_count"] == (1 if dw and tag == "scheduled" else 2)
            for ext in (".cmd", ".cmd.params", ".cmd.rgbx", ".gold", ".reference.tensors"):
                (OUT / (dst.name + ext)).write_bytes((dst / ("sample_0000" + ext)).read_bytes())
        assert (OUT / (name + "__scheduled.gold")).read_bytes() == (
            OUT / (name + "__split.gold")
        ).read_bytes()
    print("PASS matched Conv and DW residual pairs")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_reference(OUT / "runner", "cc")
    basic()
    with tempfile.TemporaryDirectory() as tmp:
        residuals(Path(tmp))
        check_boundaries(Path(tmp))
