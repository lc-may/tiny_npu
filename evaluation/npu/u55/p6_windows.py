"""Compare 48 INT8 convolution shapes against Vela 5.3.0 for Ethos-U55-32.

Run from the repository root, using separate ONNX and Vela Python environments:
  "$TN_PY" -B evaluation/npu/u55/p6_windows.py --vela-python "$U55_PY" --rtl --board work/p6/board/runs.csv

CSV goes to stdout. Omit --rtl to run without the P6 BL4 traces and
work/p6/stream.log. Use tools/tinynpu/requirements.txt for the ONNX
environment and evaluation/npu/u55/requirements.txt for Vela.
P5/P6 counts are ONNX lowering results, including any decomposition. The
P6 WINDOW cycles and LiteRT deltas refer to explicit-window descriptors from
dv.p6_vectors. Their INT8 weights, scales and inputs are shared with TFLite,
while ONNX uses the same source filters followed by independent PTQ.
The optional board columns compare explicit and ONNX-selected paths at 54 MHz.
Vela starts count compute commands, excluding register writes and DMA.
Vela cycles are High End estimates. No U55 chip is required.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from dv.p6_vectors import FOLDER, cases, grid
from dv.tn_model_vectors import BASE, DESC


def fixtures():
    """Recover each filter in TFLite order from the exact TinyNPU OC4 payload."""
    vectors = (c for c in cases() if c.name.startswith("grid_"))
    for (name, meta), case in zip(grid(), vectors, strict=True):
        cmd = DESC.unpack(case.program)
        dw = meta["kind"] == "DW"
        kh, kw = map(int, meta["kernel"].split("x"))
        h, w, co = map(int, meta["output"].split("x"))
        if case.name != name or cmd[10:12] != (h, w) or cmd[9] != co:
            raise ValueError(f"Grid entry differs from packed descriptor: {name}")
        packed = np.frombuffer(case.params[:cmd[5]-BASE], np.int8)
        weights = packed.reshape(co//4, -1, 4).transpose(0, 2, 1).reshape(co, kh, kw, -1)
        if dw:
            weights = weights.transpose(3, 1, 2, 0)
        source = np.random.default_rng(55).integers(-31, 32, (1 if dw else 16, kh, kw, 16), dtype=np.int8)
        np.testing.assert_array_equal(weights, source, err_msg=name)
        yield case, meta, source


def tiny_rows(folder, rtl):
    from tools.tinynpu import p6_selftest as test
    sample = np.random.default_rng(123).uniform(-6, 6, (1, 16, 16, 16)).astype(np.float32)
    # Include the C11 vs NumPy check of the ONNX-generated program for each row.
    with redirect_stdout(sys.stderr):
        test.check_grid(folder, sample)
    with (folder / "conv_grid.csv").open() as stream:
        checked = list(csv.DictReader(stream))
    stream_log = (FOLDER.parent / "stream.log").read_text().splitlines() if rtl else []
    for (case, meta, weights), item, source in zip(fixtures(), checked, test.cases(), strict=True):
        name = case.name
        dw, onnx_weights, *_ = source
        expected = weights.transpose(3, 0, 1, 2) if dw else weights.transpose(0, 3, 1, 2)
        np.testing.assert_array_equal(onnx_weights * 128, expected, err_msg=name)
        if (any(item[k] != str(meta[k]) for k in ("kind", "kernel", "pad", "stride", "dilation"))
                or int(item["bytes"]) != len(case.trace[0])):
            raise ValueError(f"ONNX grid mismatch: {name}")

        path = folder / item["case"]
        model = test.load_model(path.with_suffix(".onnx"))
        ranges = test.calibrate(model, sample)
        try:
            legacy = test.compile_ir(*test.lower(model, ranges, window_fast=True))["commands"]
        except ValueError:
            legacy = b""
        p5_ops = [test.OP_NAMES[d[0] & 255] for d in DESC.iter_unpack(legacy)]
        p6 = DESC.unpack(path.read_bytes())
        if (int(item["legacy"]) != bool(p5_ops) or test.OP_NAMES[p6[0] & 255] != item["p6"]
                or f"{p6[10]}x{p6[11]}x{p6[9]}" != meta["output"]):
            raise ValueError(f"Inconsistent lowering result: {name}")
        row = dict(case=name, **meta, p5_supported=int(bool(p5_ops)), p5_commands=len(p5_ops),
                   p5_ops="+".join(p5_ops), p6_supported=1, p6_commands=1, p6_op=item["p6"],
                   p6_onnx_window=int(item["window"]), weights_sha256=sha256(weights.tobytes()).hexdigest())
        if rtl:
            for file, data in case.inputs():
                if file.read_bytes() != data:
                    raise ValueError(f"Stale RTL input: {file}")
            cmd = FOLDER / (name + ".cmd")
            n, size, cycles, rd, wr = map(int, cmd.with_suffix(".cmd.stats").read_text().split())
            line = f"PASS {cmd}: {n} tensors, {size} bytes, {cycles} clocks, R {rd} W {wr}"
            if (n != 1 or size != len(case.trace[0]) or line not in stream_log
                    or cmd.with_suffix(".cmd.tensors").read_bytes() != case.trace[0]):
                raise ValueError(f"BL4 replay mismatch: {name}")
            row.update(p6_explicit_window_rtl_cycles=cycles)
        yield row


def compile_vela(fixture, config):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    from probes import Padding, build, tensor
    from sdk.app.u55_models.tools.audit import graph
    case, meta, weights = fixture
    sy, sx = map(int, meta["stride"].split("x"))
    out = (1, *map(int, meta["output"].split("x")))
    dw = meta["kind"] == "DW"
    opts = dict(Padding=getattr(Padding, meta["pad"]), StrideH=sy, StrideW=sx,
                DilationHFactor=meta["dilation"], DilationWFactor=meta["dilation"])
    if dw:
        opts["DepthMultiplier"] = 1
    bias = np.zeros(16, dtype="<i4")
    data = build((case.name, "", "", "DEPTHWISE_CONV_2D" if dw else "CONV_2D",
                  [tensor((1, 16, 16, 16)), tensor(weights.shape, weights, 1/128),
                   tensor(bias.shape, bias, 1/2048)], tensor(out),
                  "DepthwiseConv2DOptions" if dw else "Conv2DOptions", opts))
    ref = Interpreter(model_content=data, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    ref.allocate_tensors()
    ref.set_tensor(ref.get_input_details()[0]["index"], np.frombuffer(case.x, np.int8).reshape(1, 16, 16, 16))
    ref.invoke()
    output = ref.get_tensor(ref.get_output_details()[0]["index"])
    if output.shape != out:
        raise ValueError(f"Unexpected LiteRT output shape: {case.name}")
    delta = np.abs(output.ravel().astype(np.int16) - np.frombuffer(case.trace[0], np.int8))
    with TemporaryDirectory() as td:
        model = Path(td) / "window.tflite"
        model.write_bytes(data)
        exe = Path(sys.executable).with_name("vela")
        log = subprocess.check_output([exe, *config, "--verbose-register-command-stream",
                                       "--output-dir", td, model], stderr=subprocess.STDOUT, text=True)
        _, _, nodes = graph((Path(td) / "window_vela.tflite").read_bytes())
        ops = [k for k, _ in nodes]
        starts = re.findall(r" - NPU_OP_(CONV|POOL|DEPTHWISE|ELEMENTWISE)\s+", log)
        with next(Path(td).glob("*_summary_*.csv")).open(newline="") as stream:
            stats, = csv.DictReader(stream)
        if (stats["system_config"] != "Ethos_U55_High_End_Embedded"
                or stats["accelerator_configuration"] != "Ethos_U55_32" or stats["memory_mode"] != "Shared_Sram"
                or (ops == ["ethos-u"]) != ("CPU operators = 0 " in log)):
            raise ValueError(f"Unexpected Vela configuration or partition: {case.name}")
        return dict(case=case.name, weights_sha256=sha256(weights.tobytes()).hexdigest(),
                    u55_all_npu=int(ops == ["ethos-u"]), u55_compute_starts=len(starts),
                    u55_ops="+".join(starts), vela_high_end_est_cycles=int(stats["cycles_total"]),
                    explicit_window_vs_litert_max_lsb=int(delta.max()))


def board_cycles(path, rows):
    """Only accept a complete set of verified p6_board captures."""
    suites = {"p6_onnx": "p6_onnx_board_cycles", "p6_p6": "p6_explicit_window_board_cycles"}
    results = {}
    with path.open() as stream:
        for record in csv.DictReader(stream):
            key = record["suite"], record["case"]
            if key[0] not in suites or not key[1].startswith("grid_"):
                continue
            if (key in results or record["build"] != "p6" or record["result"] != "PASS" or
                    record["commands"] != "1" or record["hz"] != "54000000"):
                raise ValueError(f"Invalid board record: {key}")
            results[key] = record
    for row in rows:
        for suite, field in suites.items():
            record = results.pop((suite, row["case"]))
            if int(record["output_bytes"]) != int(np.prod(list(map(int, row["output"].split("x"))))):
                raise ValueError(f"Unexpected output size for {row['case']}")
            row[field] = int(record["cycles"])
    if results:
        raise ValueError("Unexpected grid entries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vela-python", type=Path, help="Python from the pinned U55 Vela 5.3.0 environment")
    parser.add_argument("--rtl", action="store_true", help="check and include P6 BL4 WINDOW cycles")
    parser.add_argument("--board", type=Path, help="include verified P6 counts from dv.p6_board runs.csv")
    parser.add_argument("--vela-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.vela_only:
        from compare_u55_32 import reference_config
        config = reference_config()
        if config["vela_version"] != "5.3.0":
            raise ValueError("Window baseline requires Vela 5.3.0")
        with ThreadPoolExecutor(max_workers=3) as pool:
            json.dump(list(pool.map(lambda f: compile_vela(f, config["config_args"]), fixtures())), sys.stdout)
        return
    if not args.vela_python:
        parser.error("--vela-python is required")
    if not __debug__:
        parser.error("Do not disable ONNX self-test assertions with -O")
    with TemporaryDirectory() as td:
        rows = list(tiny_rows(Path(td), args.rtl))
    arm = json.loads(subprocess.check_output([args.vela_python.expanduser(), "-B", __file__, "--vela-only"]))
    for row, result in zip(rows, arm, strict=True):
        if any(row[k] != result[k] for k in ("case", "weights_sha256")):
            raise ValueError(f"Different TinyNPU and Vela inputs: {row['case']}")
        row.update(result)
    if len(rows) != 48 or len({r["case"] for r in rows}) != 48:
        raise ValueError("Expected exactly 48 distinct windows")
    if args.board:
        board_cycles(args.board, rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
