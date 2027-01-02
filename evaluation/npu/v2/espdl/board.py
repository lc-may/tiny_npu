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
        f"# ESP-DL 历史板测 · {'P2' if p2 else '优化前'}（{len(runs)} 份整图）",
        "",
        "当前位流请查 [A+B 整图对照](espdl_ab_compare_zh.md) 与 [55 份文件分工](espdl_ab_all_zh.md)。",
        "",
    ]
    if p2:
        lines += [
            (
                "相较[优化前](espdl_board_zh.md)，P2 新增 P4、S3 两份 COCO YOLO11n 320。"
                "每份核对 6 个原始输出头，计时不含框解码和非极大值抑制。"
            ),
            "",
        ]
    lines += [
        (
            f"Tang Nano 20K，GW2AR-18C，NPU 54 MHz。{len(runs)} 份导出、{trials} 次执行的状态、读写计数和输出均通过三端核对。"
            f"各文件板测平均周期合计 {total:,.0f}，RTL DV 合计 {dv:,}。"
            f"单次输出含填充共 {output:,} 字节。板端与 DV 的最大相对周期差为 {error:.5f}%，出现在 `{worst['name']}`。"
        ),
        "",
        (
            "倍数为 54 MHz 板载计数器耗时除以 [ESP-DL 公开推理时间](espdl_public_zh.md)，"
            "不含前后处理和串口。低于 1 表示本次 TinyNPU 耗时较短。"
        ),
        "",
        "## 按官方设置统计",
        "",
        "| 公开平台 | 配置条数 | 最小倍数 | 中位倍数 | 最大倍数 | TinyNPU 更快的条数 |",
        "|---|---:|---:|---:|---:|---:|",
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
            "ImageNet 单核和多核各计一个公开配置，共用同一次 TinyNPU 计时。S31 与 P4 均用 P4 文件。",
            "",
            "## 逐模型与原始记录",
            "",
            (
                f"按 `path` 关联[逐模型周期和输出]({reports}{prefix}_results.csv)与"
                f"[逐配置毫秒数和倍数]({reports}{prefix}_compare.csv)。另见[样本语义]({semantics})。"
            ),
            "",
            "### 核验资料",
            "",
            f"- FPGA 位流 SHA-256 `{fs}`",
            f"- SRAM 固件 SHA-256 `{fw}`",
            f"- DV 源码集合 SHA-256 `{rtl}`",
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
