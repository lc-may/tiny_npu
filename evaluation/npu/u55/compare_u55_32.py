"""Compare pinned TFLite graphs against TinyNPU P1 FPGA runs and two Vela estimates.

Run from the repository root with the SDK U55 Python environment. No hardware
is contacted. The generated CSV goes to stdout and Vela scratch files are temporary.
"""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from math import prod
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

from ethosu import vela

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from sdk.app.u55_models.tools.audit import dims, graph, shape
from sdk.app.u55_models.tools.common import REPORTS

SYSTEMS = ("Ethos_U55_Deep_Embedded", "Ethos_U55_High_End_Embedded")


def original_macs(data):
    """Count one MAC per original Conv/DW/FC weight per output position, including padding."""
    _, g, nodes = graph(data)
    macs = 0
    for kind, op in nodes:
        if kind in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            weights = shape(g.Tensors(op.Inputs(1)))
            output = shape(g.Tensors(op.Outputs(0)))
            macs += prod(weights) * prod(output[:-1])
    return macs


def estimate(path, system, config, folder):
    args = config["config_args"].copy()
    args[args.index("--system-config") + 1] = system
    exe = Path(sys.executable).with_name("vela")
    run = subprocess.run([str(exe), *args, "--verbose-performance", "--verbose-cycle-estimate",
                          "--output-dir", str(folder), str(path)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if run.returncode:
        raise RuntimeError(run.stdout[-2000:])
    with next(folder.glob("*_summary_*.csv")).open(newline="") as stream:
        stats, = csv.DictReader(stream)
    compiled = next(folder.glob("*_vela.tflite")).read_bytes()
    _, _, nodes = graph(compiled)
    digest = sha256(compiled).hexdigest()
    if (stats["system_config"] != system or stats["accelerator_configuration"] != "Ethos_U55_32"
            or stats["memory_mode"] != "Shared_Sram" or [k for k, _ in nodes] != ["ethos-u"]):
        raise ValueError(f"Unexpected target or CPU fallback for {path.name} / {system}")
    return stats, digest


def reference_config():
    metadata = json.loads((REPORTS / "npu_u55_public_vela_summary.json").read_text())
    ini = Path(vela.__file__).resolve().parents[1] / "config_files/Arm/vela.ini"
    if (version("ethos-u-vela") != metadata["vela_version"]
            or sha256(ini.read_bytes()).hexdigest() != metadata["reference_config_sha256"]):
        raise ValueError("Vela version or Arm/vela.ini differs from the archived configuration")
    return metadata


def archived(file):
    with (REPORTS / file).open(newline="") as stream:
        return list(csv.DictReader(stream))


def board_results(kind, expected):
    """Match both UART trials to each C-checked P1 streaming RTL trace."""
    rows = [r for r in archived("npu_u55_32_p1_rtl.csv") if r["kind"] == kind]
    by_name = {r["case"]: r for r in rows}
    if len(rows) != expected or len(by_name) != expected or any(r["build"] != "p1" for r in rows):
        raise ValueError(f"Expected {expected} P1 RTL results for {kind}")
    lines = (REPORTS / "npu_u55_32_p1_uart.txt").read_text().splitlines()
    vision = (REPORTS / "npu_p1_memory_public_uart.txt").read_text().splitlines()
    if (" SRAM p2_p1 BOOT=True" not in lines[0] or lines[1:3] != vision[1:3]
            or not lines[-1].endswith("tick PASS")):
        raise ValueError("Expected the vision suite's P1 bitstream and firmware and a runtime heartbeat")
    for name, row in by_name.items():
        n = int(row["commands"])
        expected_stats = dict(rc=0, hz=54000000, reads=int(row["reads"]), writes=int(row["writes"]))
        if kind == "kws_hybrid":
            expected_stats.update(stages_completed=2, stage_index=1, npu_commands=n, cpu_stages=1, npu_status=2)
        else:
            expected_stats.update(status=2, index=n - 1)
        trials = []
        for suffix in ("-npu", "-npu-r2"):
            tag = name + suffix
            line, = (s for s in lines if s.startswith(tag + " rc="))
            stats = {k: int(v) for k, v in (item.split("=") for item in line.split()[1:])}
            if (not expected_stats.items() <= stats.items()
                    or stats["cycles"] != stats["fetch"] + stats["exec"] + n
                    or lines.count(f"{tag} matched={row['output_bytes']} bytes PASS") != 1):
                raise ValueError(f"Board/RTL mismatch for {tag}")
            trials.append(stats)
        row["trials"] = trials
    return by_name


def tiny_models():
    models = {}
    for r in archived("npu_p1_memory_public_board.csv"):
        name = r["model"]
        if name in models or r["sample"] != "FudanPed00001" or r["trials_per_build"] != "2":
            raise ValueError(f"Unexpected P1 board sample for {name}")
        dma = 4 * (int(r["reads"]) + int(r["writes"]))
        models[name] = ("fpga", r["sample"], 2, float(r["p1_mean_cycles"]), dma, "", "")
    if set(models) != {"vww", "resnet8", "mbv2", "lite0"}:
        raise ValueError("Expected four P1 vision measurements")
    kws = board_results("kws_hybrid", 5)
    dma, = {4 * (int(r["reads"]) + int(r["writes"])) for r in kws.values()}
    trials = [t for row in kws.values() for t in row["trials"]]
    cycles = mean(t["cycles"] for t in trials)
    # 27 MHz timer spans both stages and scheduling, starting after TNHY validation.
    kernel_ms = round(mean(t["cpu_kernel_ticks"] for t in trials) / 27000, 6)
    hybrid_ms = round(mean(t["cpu_ticks"] for t in trials) / 27000, 6)
    models["kws"] = ("fpga_npu_only", "5_public_mfcc", len(trials), cycles, dma, kernel_ms, hybrid_ms)
    return models


def model_rows(metadata):
    measurements = tiny_models()
    for spec in metadata["results"]:
        name = spec["model"]
        data = (ROOT / spec["path"]).read_bytes()
        if sha256(data).hexdigest() != spec["input_sha256"]:
            raise ValueError(f"Unexpected TFLite data for {name}")
        macs = original_macs(data)
        source, sample, n, cycles, dma, kernel_ms, hybrid_ms = measurements.pop(name)
        for system in SYSTEMS:
            with TemporaryDirectory() as tmp:
                stats, digest = estimate(ROOT / spec["path"], system, metadata, Path(tmp))
            if system == "Ethos_U55_High_End_Embedded" and digest != spec["compiled_sha256"]:
                raise ValueError(f"Archived compilation differs for {name}")
            total = int(stats["cycles_total"])
            # Only the vision models have identical whole-graph timing boundaries.
            ratio = round(cycles / total, 4) if source == "fpga" else ""
            yield dict(model=name, original_conv_dw_fc_macs=macs, p1_source=source,
                       sample=sample, p1_runs=n, p1_mean_cycles=cycles, p1_dma_bytes=dma,
                       p1_ms=round(cycles / 54000, 6), p1_im2col_ms=kernel_ms, p1_hybrid_ms=hybrid_ms,
                       p1_macs_per_cycle=round(macs / cycles, 4) if source == "fpga" else "",
                       p1_peak_pct=round(100 * macs / (32 * cycles), 3) if source == "fpga" else "",
                       vela_system=system, vela_clock_hz=int(float(stats["core_clock"])),
                       vela_est_cycles=total, vela_est_ms=round(float(stats["inference_time"]) * 1000, 6),
                       vela_est_macs_per_cycle=round(macs / total, 4),
                       vela_est_peak_pct=round(100 * macs / (32 * total), 3),
                       p1_cycles_over_vela_est=ratio,
                       vela_sram_kib=stats["sram_memory_used"], vela_flash_kib=stats["off_chip_flash_memory_used"],
                       vela_nn_macs=stats["nn_macs"], vela_compiled_sha256=digest)
    if measurements:
        raise ValueError(f"Missing Vela graphs for {sorted(measurements)}")


def probe_rows(metadata):
    from probes import build, cases

    results = board_results("probe", 20)
    for case in cases():
        name, _, _, kind, inputs, output, _, _ = case
        p1 = results.pop(name)
        data = build(case)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / (name + ".tflite")
            path.write_bytes(data)
            stats, digest = estimate(path, SYSTEMS[1], metadata, Path(tmp))
        total = int(stats["cycles_total"])
        cycles = mean(t["cycles"] for t in p1["trials"])
        yield dict(probe=name, op=kind, inputs=" ".join(dims(t[0]) for t in inputs),
                   output=dims(output[0]), p1_commands=p1["commands"],
                   original_conv_dw_fc_macs=original_macs(data), p1_rtl_cycles=p1["rtl_cycles"],
                   p1_runs=len(p1["trials"]), p1_mean_cycles=cycles,
                   p1_dma_bytes=4 * (int(p1["reads"]) + int(p1["writes"])),
                   vela_system=SYSTEMS[1], vela_est_cycles=total, p1_cycles_over_vela_est=round(cycles / total, 4),
                   input_sha256=sha256(data).hexdigest(), vela_compiled_sha256=digest)
    if results:
        raise ValueError("Missing probe definitions")


def chart(path):
    """Plot only the matched FPGA runs. KWS has different timing boundaries."""
    with path.open(newline="") as stream:
        rows = {(r["model"], r["vela_system"]): r for r in csv.DictReader(stream)
                if r["p1_source"] == "fpga"}
    models = (("vww", "VWW"), ("resnet8", "ResNet8"), ("mbv2", "MobileNetV2"), ("lite0", "EfficientNet-Lite0"))
    legend = (("TinyNPU P1 · 实板", "#007969"),
              ("U55-32 Deep · 估算", "#3664ae"), ("U55-32 High End · 估算", "#7648a0"))
    print("""<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="502" viewBox="0 0 1020 502" role="img" aria-labelledby="title desc">
  <title id="title">四个视觉模型的有效 MAC 吞吐占峰值比例</title>
  <desc id="desc">每组从上到下为 TinyNPU P1 的 FPGA 实测、U55-32 Deep 和 High End 的 Vela 估算。</desc>
  <rect width="1020" height="502" rx="12" fill="#f8fafc"/>
  <g font-family="Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#162c41" font-size="16">
    <text x="28" y="39" font-size="23" font-weight="bold">有效 MAC 吞吐占 INT8 峰值的比例</text>
    <text x="989" y="38" text-anchor="end" fill="#476175">32 MAC / 周期　·　Batch 1　·　越高越好</text>""")
    for x, (label, color) in zip((28, 338, 665), legend):
        print(f'    <rect x="{x}" y="62" width="15" height="15" rx="3" fill="{color}"/>'
              f'<text x="{x + 23}" y="76">{label}</text>')
    for pct in range(0, 61, 10):
        x = 218 + pct * 12
        print(f'    <path d="M{x} 118v326" stroke="#dce4ea"/>'
              f'<text x="{x}" y="109" text-anchor="middle" fill="#476175">{pct}%</text>')
    for i, (key, name) in enumerate(models):
        deep, high = (rows[key, system] for system in SYSTEMS)
        y = 126 + 82 * i
        print(f'    <text x="28" y="{y + 35}" font-weight="600">{name}</text>')
        values = (deep["p1_peak_pct"], deep["vela_est_peak_pct"], high["vela_est_peak_pct"])
        for j, (value, (_, color)) in enumerate(zip(values, legend)):
            width, top = 12 * float(value), y + j * 22
            print(f'    <rect x="218" y="{top}" width="{width:.2f}" height="16" rx="2" fill="{color}"/>'
                  f'<text x="{226 + width:.2f}" y="{top + 14}" font-size="16">{float(value):.1f}%</text>')
    print("""    <path d="M28 457h964" stroke="#cfdbe4"/>
    <text x="28" y="485" fill="#476175">原图卷积、深度卷积和全连接的 MAC 总数 ÷（32 × NPU 总周期）。P1 取同一输入的两次板测均值。</text>
  </g>
</svg>""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probes", action="store_true", help="compare fixed operator shapes")
    mode.add_argument("--chart", type=Path, metavar="MODELS_CSV", help="plot vision FPGA and Vela results as SVG")
    args = parser.parse_args()
    if args.chart:
        chart(args.chart)
        sys.exit(0)
    results = list((probe_rows if args.probes else model_rows)(reference_config()))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
