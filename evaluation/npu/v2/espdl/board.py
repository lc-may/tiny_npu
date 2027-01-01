"""Render the measured comparison only from a complete, audited batch."""

from statistics import median

from .public import ROOT, require

OUTPUT = ROOT / "docs/npu/v2/espdl_board_zh.md"
P2_OUTPUT = OUTPUT.with_name("espdl_p2_board_zh.md")


def render(jobs, comparisons, *, p2=False):
    runs = [row for row in jobs.values() if row["status"] == "PASS"]
    timings = [row for row in comparisons if row["tiny_over_esp"] != ""]
    require(
        (len(runs), len(timings)) == ((33, 52) if p2 else (31, 49)),
        "expected all executable ESP-DL models and published settings",
    )
    require({row["hz"] for row in runs} == {54000000}, "inconsistent FPGA clock")
    (fs,) = {row["bitstream_sha256"] for row in runs}
    (fw,) = {row["firmware_sha256"] for row in runs}
    (rtl,) = {row["dv_sources_sha256"] for row in runs}
    total = sum(r["board_cycles"] for r in runs)
    dv = sum(r["dv_cycles"] for r in runs)
    output = sum(r["board_bytes"] for r in runs)
    trials = sum(r["trials"] for r in runs)
    groups = sorted({r["suite"] for r in runs})
    worst = max(runs, key=lambda r: abs(r["board_cycles"] / r["dv_cycles"] - 1))
    error = abs(worst["board_cycles"] / worst["dv_cycles"] - 1) * 100
    reports = "../../../evaluation/npu/v2/reports/"
    prefix = "v2_opt" if p2 else "espdl"
    semantics = reports + "v2_opt_semantics.csv" if p2 else "espdl_samples_zh.md"
    lines = [
        "# ESP-DL 模型的 TinyNPU v2 P2 实板计时" if p2 else "# ESP-DL 模型的 TinyNPU v2 实板计时",
        "",
        f"Tang Nano 20K，GW2AR-18C，NPU 54 MHz。{len(runs)} 个模型、{trials} 次执行的状态、读写计数和模型输出均通过三端核对。"
        f"每个模型取各次板测的平均周期再求和，共 {total:,.0f} 周期。对应 RTL DV 为 {dv:,} 周期。"
        f"全部模型的单次输出含填充共 {output:,} 字节。板端与 DV 的最大相对周期差为 {error:.5f}%，出现在 `{worst['name']}`。",
        "",
        "时间取自板载 NPU 计数器，包含取指和执行。主机预处理、串口加载和回读、任务后处理均不计入。"
        "公开时间采用 [ESP-DL 固定版本](espdl_public_zh.md) 的模型推理项。"
        "倍数为 TinyNPU 实测毫秒数除以对应 ESP 时间，低于 1 表示本次 TinyNPU 耗时较短。"
        "设备、频率、存储和运行时设置不同，样例的字节也未必相同。这些数据不能推断同频 IPC 或数据集精度。",
        "",
        "## 按官方设置统计",
        "",
        "| 公开平台 | 配置条数 | 最小倍数 | 中位倍数 | 最大倍数 | TinyNPU 更快的条数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if p2:
        lines[2:2] = [
            "本轮 55 份模型文件中，33 份通过三端核对，另 22 份的转换拒绝原因见输出摘要。"
            "相较于[原始 31 份结果](espdl_board_zh.md)，新增 P4 和 S3 两份 COCO YOLO11n 320×320 模型。"
            "两份模型分别校验 6 个原始输出头，耗时不含检测框解码和非极大值抑制。"
            "任务语义对照使用主机 NumPy 数值参考，不能替代 ESP 设备输出或 COCO 数据集评估。",
            "",
        ]
    for chip in ("ESP32-P4", "ESP32-S3", "ESP32-S31"):
        ratios = [r["tiny_over_esp"] for r in timings if r["target"] == chip]
        lines.append(
            f"| {chip} | {len(ratios)} | {min(ratios):.3f} | {median(ratios):.3f} | "
            f"{max(ratios):.3f} | {sum(r < 1 for r in ratios)} |"
        )
    lines.extend(
        [
            "",
            "ImageNet 单核和多核各算一个公开配置，复用同一次 TinyNPU 计时。S31 与 P4 对照使用同一 P4 文件。"
            "下表每行保留一份导出文件，右侧各列列出公开毫秒数和倍数。多项时按多核、单核排列。",
            "",
            "## 逐模型与原始记录",
            "",
            "| 导出文件 | DV 周期 | FPGA 周期 | FPGA ms | P4 ms / 倍 | S3 ms / 倍 | S31 ms / 倍 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in runs:
        cells = []
        for chip in ("ESP32-P4", "ESP32-S3", "ESP32-S31"):
            refs = sorted(
                (t for t in timings if t["path"] == run["path"] and t["target"] == chip),
                key=lambda t: t["setting"],
            )
            cells.append(
                "<br>".join(f"{r['inference_us'] / 1000:g} / {r['tiny_over_esp']:.3f}" for r in refs) or "—"
            )
        lines.append(
            f"| `{run['name']}` | {run['dv_cycles']:,} | {run['board_cycles']:,.0f} | "
            f"{run['fpga_us'] / 1000:.3f} | " + " | ".join(cells) + " |"
        )
    lines.extend(
        [
            "",
            "### 核验资料",
            "",
            f"- FPGA 位流 SHA-256 `{fs}`",
            f"- SRAM 固件 SHA-256 `{fw}`",
            f"- DV 源码集合 SHA-256 `{rtl}`",
            f"- [模型文件与输出摘要]({reports}{prefix}_results.csv)、"
            f"[全部公开配置]({reports}{prefix}_compare.csv)、[任务语义]({semantics})",
            "",
        ]
    )
    for group in groups:
        base = "../../../evaluation/npu/v2/reports/" + group
        lines.append(
            f"- `{group}` 的[计数器]({base}.csv)、[UART 日志]({base}_uart.txt)、"
            f"[模拟签名]({base}_simulated.json)和[逐指令周期]({base}_profile.csv)"
        )
    return "\n".join(lines) + "\n"


def publish(jobs, comparisons, check, *, p2=False):
    text = render(jobs, comparisons, p2=p2)
    output = P2_OUTPUT if p2 else OUTPUT
    if check:
        require(output.read_text(encoding="utf-8") == text, "board summary is out of date")
    else:
        output.write_text(text, encoding="utf-8", newline="\n")
