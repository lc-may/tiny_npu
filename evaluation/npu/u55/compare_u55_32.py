"""Compare pinned TFLite graphs against TinyNPU P3 FPGA runs and two Vela estimates.

Run from the repository root with the SDK U55 Python environment. No hardware
is contacted. The generated CSV goes to stdout and Vela scratch files are temporary.
"""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil, prod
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


def trial(lines, tag, row, hybrid=False):
    """Check that the board completed the expected list and returned the reference output."""
    n = int(row["commands"])
    expected = dict(rc=0, hz=54000000, reads=int(row["reads"]), writes=int(row["writes"]))
    if hybrid:
        expected.update(stages_completed=2, stage_index=1, npu_commands=n, cpu_stages=1, npu_status=2)
    else:
        expected.update(status=2, index=n - 1)
    i, = (i for i, s in enumerate(lines) if s.startswith(tag + " rc="))
    stats = {k: int(v) for k, v in (item.split("=") for item in lines[i].split()[1:])}
    if (not expected.items() <= stats.items()
            or stats["cycles"] != stats["fetch"] + stats["exec"] + n
            or lines.count(f"{tag} matched={row['output_bytes']} bytes PASS") != 1):
        raise ValueError(f"Board/RTL mismatch for {tag}")
    # A large result can be split across several UART heads, each with its own CRC.
    if lines[i + 1].startswith(f"head stride=1 bytes={row['output_bytes']} "):
        if not lines[i + 1].endswith(" crc=" + row["crc32"]):
            raise ValueError(f"Unexpected output CRC for {tag}")
    return stats


def board_results(kind, expected):
    """Match both UART trials to each C-checked P3 streaming RTL trace."""
    rows = [r for r in archived("npu_p3_stream_rtl.csv") if r["kind"] == kind]
    by_name = {r["case"]: r for r in rows}
    if len(rows) != expected or len(by_name) != expected or any(r["build"] != "p3" for r in rows):
        raise ValueError(f"Expected {expected} P3 RTL results for {kind}")
    lines = (REPORTS / "npu_p3_stream_uart.txt").read_text().splitlines()
    vision = (REPORTS / "npu_p3_stream_public_uart.txt").read_text().splitlines()
    if (lines[1:3] != vision[1:3] or any(" SRAM p2_p3 BOOT=True" not in log[0]
            or not log[-1].endswith("tick PASS") for log in (lines, vision))):
        raise ValueError("Expected the vision suite's P3 bitstream and firmware and a runtime heartbeat")
    for name, row in by_name.items():
        row["trials"] = [trial(lines, name + suffix, row, kind == "kws_hybrid")
                         for suffix in ("-npu", "-npu-r2")]
    return by_name


def tiny_models():
    models = {}
    lines = (REPORTS / "npu_p3_stream_public_uart.txt").read_text().splitlines()
    for r in archived("npu_p3_stream_public_board.csv"):
        name = r["model"]
        if name in models or r["sample"] != "FudanPed00001" or r["trials_per_build"] != "2":
            raise ValueError(f"Unexpected P3 board sample for {name}")
        cycles = []
        for i, suffix in enumerate(("-npu", "-npu-r2"), 1):
            tag = name + "__" + r["sample"] + suffix
            count = trial(lines, tag, r)["cycles"]
            if count != int(r[f"p3_trial{i}"]):
                raise ValueError(f"Unexpected P3 cycles for {tag}")
            cycles.append(count)
        if mean(cycles) != float(r["p3_mean_cycles"]):
            raise ValueError(f"Unexpected average for {name}")
        dma = 4 * (int(r["reads"]) + int(r["writes"]))
        models[name] = ("fpga", r["sample"], len(cycles), float(mean(cycles)), dma, "", "")
    if set(models) != {"vww", "resnet8", "mbv2", "lite0"}:
        raise ValueError("Expected four P3 vision measurements")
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
            yield dict(model=name, original_conv_dw_fc_macs=macs, p3_source=source,
                       sample=sample, p3_runs=n, p3_mean_cycles=cycles, p3_dma_bytes=dma,
                       p3_ms=round(cycles / 54000, 6), p3_im2col_ms=kernel_ms, p3_hybrid_ms=hybrid_ms,
                       p3_macs_per_cycle=round(macs / cycles, 4) if source == "fpga" else "",
                       p3_peak_pct=round(100 * macs / (32 * cycles), 3) if source == "fpga" else "",
                       vela_system=system, vela_clock_hz=int(float(stats["core_clock"])),
                       vela_est_cycles=total, vela_est_ms=round(float(stats["inference_time"]) * 1000, 6),
                       vela_est_macs_per_cycle=round(macs / total, 4),
                       vela_est_peak_pct=round(100 * macs / (32 * total), 3),
                       p3_cycles_over_vela_est=ratio,
                       vela_sram_kib=stats["sram_memory_used"], vela_flash_kib=stats["off_chip_flash_memory_used"],
                       vela_nn_macs=stats["nn_macs"], vela_compiled_sha256=digest)
    if measurements:
        raise ValueError(f"Missing Vela graphs for {sorted(measurements)}")


def probe_rows(metadata):
    from probes import build, cases

    results = board_results("probe", 20)
    for case in cases():
        name, _, _, kind, inputs, output, _, _ = case
        p3 = results.pop(name)
        data = build(case)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / (name + ".tflite")
            path.write_bytes(data)
            stats, digest = estimate(path, SYSTEMS[1], metadata, Path(tmp))
        total = int(stats["cycles_total"])
        cycles = mean(t["cycles"] for t in p3["trials"])
        yield dict(probe=name, op=kind, inputs=" ".join(dims(t[0]) for t in inputs),
                   output=dims(output[0]), p3_commands=p3["commands"],
                   original_conv_dw_fc_macs=original_macs(data), p3_rtl_cycles=p3["rtl_cycles"],
                   p3_runs=len(p3["trials"]), p3_mean_cycles=cycles,
                   p3_dma_bytes=4 * (int(p3["reads"]) + int(p3["writes"])),
                   vela_system=SYSTEMS[1], vela_est_cycles=total, p3_cycles_over_vela_est=round(cycles / total, 4),
                   input_sha256=sha256(data).hexdigest(), vela_compiled_sha256=digest)
    if results:
        raise ValueError("Missing probe definitions")


def resnet8_layers(path, metadata):
    """Match the pinned classifier's RTL command counters to Vela High End operators."""
    spec, = (r for r in metadata["results"] if r["model"] == "resnet8")
    board, = (r for r in archived("npu_p3_stream_public_board.csv") if r["model"] == "resnet8")
    source = ROOT / spec["path"]
    if sha256(source.read_bytes()).hexdigest() != spec["input_sha256"]:
        raise ValueError("Unexpected ResNet8 graph")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        stats, digest = estimate(source, SYSTEMS[1], metadata, folder)
        if digest != spec["compiled_sha256"]:
            raise ValueError("Unexpected ResNet8 High End compilation")
        with next(folder.glob("*_per-layer.csv")).open(newline="") as stream:
            ops = [r for r in csv.DictReader(stream) if int(r["Op Cycles"])]

    with path.open(newline="") as stream:
        rtl = [r for r in csv.DictReader(stream) if r["count"] == board["commands"]]
    if [int(r["index"]) for r in rtl] != list(range(17)):
        raise ValueError("Expected one 17-command ResNet8 trace")
    if any(sum(int(r[k]) for r in rtl) != int(board[k]) for k in ("reads", "writes")):
        raise ValueError("Trace and board DMA totals differ")

    # Two stride-2 projection convolutions each lower to a DW sampler and a PW.
    # Vela expands the final Softmax into several primitives. Fold them back.
    groups = [
        ("rgb3", [0]), ("dense3", [1]), ("dense3", [2]), ("add", [3]),
        ("dense3_s2", [4]), ("dense3", [5]), ("dw_pw_s2", [6, 7]), ("add", [8]),
        ("dense3_s2", [9]), ("dense3", [10]), ("dw_pw_s2", [11, 12]), ("add", [13]),
        ("gap", [14]), ("fc", [15]), ("softmax", [16]),
    ]
    original = ["Conv2D"] * 3 + ["Add"] + (["Conv2D"] * 3 + ["Add"]) * 2 + ["AvgPool", "FullyConnected"]
    if ([r["Original Operator"] for r in ops[:14]] != original or len(ops) <= 14
            or any(r["Original Operator"] != "Softmax" for r in ops[14:])):
        raise ValueError("Unexpected ResNet8 Vela operator order")
    results = []
    for i, (name, indices) in enumerate(groups):
        layers = [rtl[j] for j in indices]
        hist = [list(map(int, r["state_histogram"].split())) for r in layers]
        if any(len(h) != 64 for h in hist):
            raise ValueError("Expected 64 engine state counters")
        cycles = sum(map(sum, hist)) + sum(int(r["fetch"]) + int(r["checks"]) for r in layers)
        target = ops[i:] if name == "softmax" else [ops[i]]
        vela_cycles = sum(int(r["Op Cycles"]) for r in target)
        # XWAIT (10) prepares dense patches. DOT (17) runs MAC iterations.
        results.append(dict(p3_indices="+".join(map(str, indices)), op=name,
                            p3_rtl_cycles=cycles, vela_high_end_est_cycles=vela_cycles,
                            delta_cycles=cycles - vela_cycles,
                            dense_patch_cycles=sum(h[10] for h in hist) if name.startswith("dense3") else 0,
                            dot_cycles=sum(h[17] for h in hist),
                            **{k: sum(int(r[k]) for r in layers) for k in
                               ("patch_requests", "patch_reads", "reads", "writes")}))
    if (sum(r["p3_rtl_cycles"] for r in results) != int(board["p3_rtl_cycles"])
            or sum(r["vela_high_end_est_cycles"] for r in results) != int(stats["cycles_total"])):
        raise ValueError("Layer cycles do not match the two whole-graph totals")
    return results


def chart(path):
    """Plot only the matched FPGA runs. KWS has different timing boundaries."""
    with path.open(newline="") as stream:
        rows = {(r["model"], r["vela_system"]): r for r in csv.DictReader(stream)
                if r["p3_source"] == "fpga"}
    models = (("vww", "VWW"), ("resnet8", "ResNet8"), ("mbv2", "MobileNetV2"), ("lite0", "EfficientNet-Lite0"))
    legend = (("TinyNPU P3 · 实板", "#007969"),
              ("U55-32 Deep · 估算", "#3664ae"), ("U55-32 High End · 估算", "#7648a0"))
    print("""<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="502" viewBox="0 0 1020 502" role="img" aria-labelledby="title desc">
  <title id="title">四个视觉模型的有效 MAC 吞吐占峰值比例</title>
  <desc id="desc">每组从上到下为 TinyNPU P3 的 FPGA 实测、U55-32 Deep 和 High End 的 Vela 估算。</desc>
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
        values = (deep["p3_peak_pct"], deep["vela_est_peak_pct"], high["vela_est_peak_pct"])
        for j, (value, (_, color)) in enumerate(zip(values, legend)):
            width, top = 12 * float(value), y + j * 22
            print(f'    <rect x="218" y="{top}" width="{width:.2f}" height="16" rx="2" fill="{color}"/>'
                  f'<text x="{226 + width:.2f}" y="{top + 14}" font-size="16">{float(value):.1f}%</text>')
    print("""    <path d="M28 457h964" stroke="#cfdbe4"/>
    <text x="28" y="485" fill="#476175">原图卷积、深度卷积和全连接的 MAC 总数 ÷（32 × NPU 总周期）。P3 取同一输入的两次板测均值。</text>
  </g>
</svg>""")


def probe_chart(path):
    """Rank the fixed shapes by cycles, with the High End estimate set to one."""
    labels = {
        "rgb3_s2": "RGB 3×3 · s2", "pw": "PW 16→32", "pw_s2": "PW 16→32 · s2",
        "dw3": "DW 3×3", "dw3_s2": "DW 3×3 · s2", "dw5": "DW 5×5",
        "dense3_c64": "3×3 · 64→64", "dense3_c256": "3×3 · 256→256",
        "fc": "FC 256→10", "add": "同形 ADD", "mul_channel": "按通道 MUL",
        "relu6": "ReLU6", "hard_swish": "Hard Swish", "gap": "全局平均池化",
        "avg2_s2": "2×2 均值池化 · s2", "max3_s2": "3×3 最大池化 · s2",
        "concat": "通道拼接", "nearest2": "最近邻放大 2 倍",
        "bilinear2": "双线性放大 2 倍", "softmax": "Softmax",
    }
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows) != len(labels) or {r["probe"] for r in rows} != labels.keys()
            or any(r["vela_system"] != SYSTEMS[1] for r in rows)):
        raise ValueError("Expected all 20 High End probe results")
    ratios = sorted((float(r["p3_mean_cycles"]) / int(r["vela_est_cycles"]), r["probe"]) for r in rows)
    half_steps = max(2, ceil(2 * ratios[-1][0]))
    scale = 696 * 2 / half_steps
    print("""<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="768" viewBox="0 0 1020 768" role="img" aria-labelledby="title desc">
  <title id="title">TinyNPU P3 实测周期与 U55-32 High End 估算周期之比</title>
  <desc id="desc">20 组算子按周期比从低到高排列。绿色标出 P3 优化的五种算子。竖线表示两侧周期相等。</desc>
  <rect width="1020" height="768" rx="12" fill="#f8fafc"/>
  <g font-family="Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#162c41" font-size="17">
    <text x="28" y="39" font-size="23" font-weight="bold">P3 实测周期 ÷ U55-32 High End 估算周期</text>
    <rect x="744" y="23" width="16" height="16" rx="3" fill="#007969"/>
    <text x="770" y="38">P3 优化的五种算子</text>
    <text x="28" y="73" fill="#476175">越低越好　·　1× 表示周期相同　·　s2 表示步长 2　·　周期比未计入时钟频率差异</text>""")
    for i, (ratio, key) in enumerate(ratios):
        y = 122 + 32 * i
        width = ratio * scale
        color = "#007969" if key in {"hard_swish", "gap", "relu6", "concat", "nearest2"} else "#4668a7"
        print(f'    <text x="28" y="{y + 15}">{labels[key]}</text>'
              f'<rect x="222" y="{y}" width="{width:.2f}" height="17" rx="2" fill="{color}"/>'
              f'<text x="987" y="{y + 15}" text-anchor="end" font-weight="600" fill="{color}">{ratio:.2f}×</text>')
    for step in range(half_steps + 1):
        tick = step / 2
        x = 222 + tick * scale
        stroke = "#142e46" if tick == 1 else "#b4c3d1"
        print(f'    <path d="M{x:.2f} 113v641" stroke="{stroke}" stroke-dasharray="4 3"/>'
              f'<text x="{x:.2f}" y="104" text-anchor="middle">{tick:g}×</text>')
    print("  </g>\n</svg>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probes", action="store_true", help="compare fixed operator shapes")
    mode.add_argument("--resnet8-layers", type=Path, metavar="STATES_CSV", help="compare P3 RTL and Vela by layer")
    mode.add_argument("--chart", type=Path, metavar="MODELS_CSV", help="plot vision FPGA and Vela results as SVG")
    mode.add_argument("--probe-chart", type=Path, metavar="PROBES_CSV", help="plot operator cycle ratios as SVG")
    args = parser.parse_args()
    if args.chart or args.probe_chart:
        (chart if args.chart else probe_chart)(args.chart or args.probe_chart)
        sys.exit(0)
    if args.resnet8_layers:
        results = resnet8_layers(args.resnet8_layers, reference_config())
    else:
        results = list((probe_rows if args.probes else model_rows)(reference_config()))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
