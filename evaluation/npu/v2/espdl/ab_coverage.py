"""Join current A+B conversions to verified FPGA evidence and ESP-DL settings by exact path."""

import argparse
import json
from collections import Counter, defaultdict
from statistics import median

from dv.npu.v2 import compact_gate, compact_resources, gate, suite
from dv.npu.v2.staged import GROUPS
from dv.npu.v2.staged_gate import digest, load

from . import compare
from .ab_scan import NODES, SCAN
from .public import COMMIT, ROOT, require

REPORTS = compare.REPORTS
ALL = REPORTS / "v2_ab_all_models.csv"
SETTINGS = REPORTS / "v2_ab_all_compare.csv"
SCHEDULE = REPORTS / "v2_ab_uart_map.csv"
DOC = ROOT / "docs/npu/v2/espdl_ab_all_zh.md"
CHIPS = {"ESP32-P4": "p4", "ESP32-S31": "s31", "ESP32-S3": "s3"}
COUNTERS = ("launches", "dv_cycles", "board_cycles", "board_bytes", "read_words", "write_words")
FLOAT = "deferred_float"
HOST = "host_assisted"
PURE = "pure"


def group_key(r):
    (group,) = [g for g, families in GROUPS.items() if r["family"] in families]
    return "v2_ab_" + group


def trace_groups(scan):
    expected = defaultdict(list)
    for r in scan:
        if r["scope"] == HOST:
            expected[group_key(r)].append(r)
    return expected


def measured_graphs(scan, local):
    """Resolve newly compiled streams to A+B captures without consulting P2 or its eligibility list."""
    inventory = {r["path"]: r for r in compare.read(REPORTS / "espdl_inventory.csv")}
    require(len(scan) == len(inventory) and {r["path"] for r in scan} == inventory.keys(), "source coverage")
    direct = {}
    for row in scan:
        src = inventory[row["path"]]
        require(
            src["sha256"] == row["source_sha256"] and src["revision"] == row["revision"] == COMMIT,
            row["path"] + " source identity",
        )
        require(
            row["nodes"] == src["nodes"] and row["name"] == src["target"] + "_" + src["model"],
            row["path"] + " model metadata",
        )
        if row["scope"] == PURE:
            require(not row["lower_error"] and int(row["native_host_nodes"]) == 0, row["name"])
            direct[row["name"]] = row
        else:
            require(row["lower_error"] and row["scope"] in (HOST, FLOAT), row["name"])
    (build,) = compare.read(REPORTS / "v2_ab_resources.csv")
    compact_gate.check_resources(build)
    if local:
        routed = compact_resources.collect()
        require(all(str(routed[k]) == v for k, v in build.items()), "Local bitstream changed")
    source = suite.source_digest()
    for stamp in sorted(REPORTS.glob("v2_ab_q*_simulated.json")):
        name = stamp.name.removesuffix("_simulated.json")
        count = len(load(stamp)["inputs"])
        for record in gate.verify(name, count, 1, {build["fs_sha256"]}, source, local):
            case = record["case"].split("__")[-1]
            require(case in direct, "Duplicate or unexpected A+B capture " + case)
            model = direct.pop(case)
            yield dict(
                record,
                path=model["path"],
                suite=name,
                source_sha256=model["source_sha256"],
                input_sha256=model["input_sha256"],
            )
    require(not direct, "Missing whole-graph FPGA captures: " + str(sorted(direct)))


def board_map(expected):
    """Only publish a schedule after replaying every actual readback through the host graph."""
    for name, group in expected.items():
        folder = suite.P1 / name
        proof = load(folder / "verified.json")
        log = folder / ("board-npu_v2-" + proof["tag"]) / "uart.log"
        for field, path in [
            ("mixed", folder / "mixed.json"),
            ("simulation", folder / "simulated.json"),
            ("uart", log),
        ]:
            require(proof[field + "_sha256"] == digest(path), name + " stale " + field + " replay")
        require(log.read_text() == (REPORTS / (name + "_uart.txt")).read_text(), name + " UART trace")
        mixed = load(folder / "mixed.json")
        require(set(mixed) == {r["path"] for r in group}, name + " missing graph")
        plan = load(folder / "plan.json")["cases"]
        for r in group:
            m = mixed[r["path"]]
            require(m["policy"] == "native_uart" and m["source_sha256"] == r["source_sha256"], r["name"])
            require(
                list(m["inputs"].values()) == [r["input_sha256"]]
                and m["outputs"] == json.loads(r["output_sha256"]),
                r["name"] + " graph replay mismatch",
            )
            start = m["first"]
            case = plan[start]["name"]
            require(all(n["index"] == i for i, n in enumerate(m["nodes"])), case + " node order")
            yield {
                "path": r["path"],
                "suite": name,
                "first": start,
                "count": m["count"],
                "prefix": case.split("_s")[0],
                "inputs": r["input_sha256"],
                "outputs": r["output_sha256"],
                "kinds": " ".join(n["kind"] for n in m["nodes"]),
            }


def measured_segments(scan, check, local):
    expected = trace_groups(scan)
    if local:
        compare.save(SCHEDULE, list(board_map(expected)), check)
    mapping = compare.read(SCHEDULE)
    profiles = defaultdict(list)
    for n in compare.read(NODES):
        profiles[n["model"]].append(n)
    planned = {r["path"]: r for r in mapping}
    require(set(profiles) == {r["name"] for r in scan if r["scope"] == HOST}, "native node coverage")
    require(len(planned) == len(mapping) == len(profiles), "missing board schedule")
    result = {}
    (build,) = compare.read(REPORTS / "v2_ab_resources.csv")
    source = suite.source_digest()
    for name, group in expected.items():
        samples = sum(int(planned[r["path"]]["count"]) for r in group)
        reports = gate.verify(name, samples, 1, {build["fs_sha256"]}, source, local)
        seen = set()
        for r in group:
            key = r["path"]
            plan = planned[key]
            require(
                plan["suite"] == name
                and plan["inputs"] == r["input_sha256"]
                and plan["outputs"] == r["output_sha256"],
                key,
            )
            start = int(plan["first"])
            stop = start + int(plan["count"])
            batch = reports[start:stop]
            want = [f"{plan['prefix']}_s{i:04d}" for i in range(start, stop)]
            require(
                batch and [b["case"] for b in batch] == want and not seen.intersection(want),
                key + " packet sequence",
            )
            seen.update(want)
            nodes = profiles[r["name"]]
            kinds = plan["kinds"].split()
            require(len(kinds) == len(nodes) == int(r["nodes"]), key + " graph size")
            require([int(x["index"]) for x in nodes] == list(range(len(nodes))), key + " node order")
            host_ops = Counter(x["op"] for x in nodes if x["native"] == "host")
            require(
                " ".join(f"{op}={n}" for op, n in sorted(host_ops.items())) == r["native_host_ops"],
                key + " remaining host operators",
            )
            native = [x for x in nodes if x["native"] != "host"]
            board = [x for x, k in zip(nodes, kinds, strict=True) if k != "host"]
            require(
                0 < len(native) < len(nodes) and len(native) == int(r["native_npu_nodes"]),
                key + " native count",
            )
            require(len(nodes) - len(native) == int(r["native_host_nodes"]), key + " host count")
            require(0 < len(board) < len(nodes), key + " measured subset")
            require(
                sum(int(n["logical_macs"]) for n in native) == int(r["native_macs"]), key + " native MACs"
            )
            require(sum(int(n["logical_macs"]) for n in nodes) == int(r["logical_macs"]), key + " graph MACs")
            measured = {k: sum(int(b[k]) for b in batch) for k in COUNTERS}
            measured.update(
                suite=name,
                packets=len(batch),
                board_npu_nodes=len(board),
                board_macs=sum(int(n["logical_macs"]) for n in board),
                bitstream_sha256=build["fs_sha256"],
            )
            result[key] = measured
        require(len(seen) == samples, name + " uncategorized packets")
    return result


def issue(r):
    if r["scope"] == PURE:
        return ""
    if r["scope"] == FLOAT:
        return "浮点子图与流状态，本轮暂缓"
    family = r["family"]
    if family.startswith("coco_"):
        seg = "、InsertZeros" if family == "coco_seg" else ""
        return "640 首层分块、400 位置注意力布局" + seg
    if family == "pp_ocr_v6":
        if "_det_" in r["name"]:
            return "736 首层分块、插零反卷积和多倍率上采样"
        return "INT16 查表、归约和平均池化"
    if family == "yolo26":
        return "INT16 查表、矩阵布局与逐元素算子"
    if family == "speaker_verification":
        return "INT16 均值、方差、除法和平方根"
    if family == "ltdetrv2":
        return "常量超过 8 MiB、动态采样、TopK 与归一化"
    raise ValueError(r["name"])


def combine(scan, segments, pure_rows):
    pure_set = {r["path"]: r for r in pure_rows}
    require(pure_set.keys() == {r["path"] for r in scan if r["scope"] == PURE}, "unmeasured direct graph")
    require(segments.keys() == {r["path"] for r in scan if r["scope"] == HOST}, "unmeasured assisted graph")
    # Historical counts quantify the A+B change only after the new scope has been decided.
    historical = {r["path"]: r for r in compare.read(REPORTS / "v2_stage_models.csv")}
    public = defaultdict(list)
    for ref in compare.read(REPORTS / "espdl_public.csv"):
        require(ref["commit"] == COMMIT, ref["path"])
        public[ref["path"]].append(ref)
    require(public.keys() == {r["path"] for r in scan} and len(scan) == len(public), "unmatched files")
    summary, settings = [], []
    empty = (
        "suite",
        "packets",
        "board_npu_nodes",
        "board_macs",
        "board_mac_pct",
        "bitstream_sha256",
        *COUNTERS,
        "full_ms",
        "full_ms_at_320",
        "npu_segment_ms",
        "npu_segment_ms_at_320",
        "prior_compute_nodes",
        "prior_compute_macs",
        "native_delta_nodes",
        "native_mac_pct",
    )
    for r in scan:
        key = r["path"]
        scope = r["scope"]
        require(r["revision"] == COMMIT, key)
        row = dict(r, blocker=issue(r))
        row.update(dict.fromkeys(empty, ""))
        if scope == PURE:
            run = pure_set[key]
            for k in (
                "descriptor_sha256",
                "input_sha256",
                "source_sha256",
                "read_words",
                "write_words",
                "launches",
            ):
                require(str(run[k]) == r[k], key + " " + k)
            require(run["board_sha256"] == r["output_sha256"], key + " C vs FPGA")
            row.update({k: run[k] for k in (*COUNTERS, "suite", "bitstream_sha256")})
            row.update(packets=1, board_npu_nodes=r["nodes"], board_macs=r["logical_macs"])
        elif scope == HOST:
            row.update(segments[key])
            before = historical.get(key)
            if before and before["scope"] == HOST:
                require(
                    all(
                        r[k] == before[k] for k in ("source_sha256", "input_sha256", "nodes", "logical_macs")
                    ),
                    key + " historical input mismatch",
                )
                require(
                    json.loads(r["output_sha256"]) == json.loads(before["output_sha256"]),
                    key + " old outputs",
                )
                row.update(
                    prior_compute_nodes=int(before["compute_nodes"]),
                    prior_compute_macs=int(before["compute_macs"]),
                    native_delta_nodes=int(r["native_npu_nodes"]) - int(before["compute_nodes"]),
                )
        else:
            require(scope == FLOAT and r["family"] == "doanet", key)
        if scope != FLOAT:
            cycles = int(row["board_cycles"])
            field = "full_ms" if scope == PURE else "npu_segment_ms"
            row[field] = round(cycles / 54000, 6)
            row[field + "_at_320"] = round(cycles / 320000, 6)
            row["board_mac_pct"] = round(100 * int(row["board_macs"]) / int(r["logical_macs"]), 6)
            row["native_mac_pct"] = round(100 * int(row["native_macs"]) / int(r["logical_macs"]), 6)
        for chip, short in CHIPS.items():
            times = [int(e["inference_us"]) for e in public[key] if e["target"] == chip]
            row["esp_" + short + "_ms"] = min(times) / 1000 if times else ""
        summary.append(row)
        for ref in public[key]:
            sample = {
                k: row[k]
                for k in (
                    "path",
                    "name",
                    "scope",
                    "full_ms",
                    "full_ms_at_320",
                    "npu_segment_ms",
                    "board_mac_pct",
                    "blocker",
                )
            }
            sample.update(
                {
                    k: ref[k]
                    for k in (
                        "target",
                        "setting",
                        "inference_us",
                        "config",
                        "source",
                        "mapping_source",
                        "commit",
                    )
                }
            )
            sample.update(tiny_over_esp="", tiny_over_esp_320="", serial_budget_ms="")
            if scope == PURE:
                sample.update(
                    tiny_over_esp=round(cycles / (54 * int(ref["inference_us"])), 9),
                    tiny_over_esp_320=round(cycles / (320 * int(ref["inference_us"])), 9),
                )
            elif scope == HOST:
                # Sequential dispatch cannot finish in less than the sum of the measured NPU intervals.
                sample["serial_budget_ms"] = round(int(ref["inference_us"]) / 1000 - cycles / 54000, 6)
            settings.append(sample)
    return summary, settings


def show(t):
    return f"{float(t):.3f}".rstrip("0").rstrip(".") if t != "" else "—"


def latency_summary(direct):
    for chip in ("ESP32-P4", "ESP32-S31"):
        field = "esp_" + CHIPS[chip] + "_ms"
        ratios = [int(r["board_cycles"]) / (54000 * r[field]) for r in direct if r[field] != ""]
        projections = [v * 54 / 320 for v in ratios]
        yield (
            f"| {chip} | {len(ratios)} | {median(ratios):.3f}× | {sum(v < 1 for v in ratios)} | "
            f"{median(projections):.3f}× | {sum(v < 1 for v in projections)} |"
        )


def render(rows, settings):
    direct = [r for r in rows if r["scope"] == PURE]
    partial = [r for r in rows if r["scope"] == HOST]
    deferred = [r for r in rows if r["scope"] == FLOAT]
    total = sum(int(r["nodes"]) for r in partial)
    on_device = sum(int(r["native_npu_nodes"]) for r in partial)
    subset = sum(int(r["board_npu_nodes"]) for r in partial)
    packets = sum(int(r["packets"]) for r in partial)
    readback = sum(int(r["board_bytes"]) for r in partial)
    macs = sum(int(r["logical_macs"]) for r in partial)
    weighted = sum(int(r["board_macs"]) for r in partial) / macs
    all_dots = sum(int(r["native_macs"]) for r in partial) / macs
    exceeded = [
        s
        for s in settings
        if s["scope"] == HOST and s["target"] in ("ESP32-P4", "ESP32-S31") and s["serial_budget_ms"] < 0
    ]
    previous = [r for r in partial if r["prior_compute_nodes"] != ""]
    prior_nodes = sum(r["prior_compute_nodes"] for r in previous)
    prior_macs = sum(r["prior_compute_macs"] for r in previous) / sum(
        int(r["logical_macs"]) for r in previous
    )
    now = sum(int(r["native_npu_nodes"]) for r in previous)
    report = "../../../evaluation/npu/v2/reports/"
    lines = [
        "# A+B 实现后重新编译 55 份 ESP-DL 文件及实板对照",
        "",
        (
            f"[交互表](espdl_ab_compare.html) · [全库 CSV]({report}{ALL.name}) · "
            f"[全部 {len(settings)} 条公开配置]({report}{SETTINGS.name}) · [逐模型编译和 C 结果]({report}{SCAN.name}) · "
            f"[下放方案逐节点记录]({report}{NODES.name})"
        ),
        "",
        (
            f"从 [ESP-DL {COMMIT[:7]}](https://github.com/espressif/esp-dl/tree/{COMMIT}/models) 的 Git 树枚举 {len(rows)} 份模型，"
            "校验每个文件后逐份调用当前整图编译器。仅在编译无法生成完整设备指令流时，才评估 A+B 的分段路径。"
            "整图的输入装载、命令提交、结果回读由主机完成，所有模型算子由 NPU 完成。"
            "分段路径还会调用主机完成图中算子或数据重排。"
        ),
        "",
        "| 运行方式 | 文件数 | 验证与计时范围 |",
        "|---|---:|---|",
        f"| 整图 NPU | {len(direct)} | 新编译的权重、输入和命令逐字节核对 A+B 板测包，C、DV 与实板输出一致。可比较模型延迟 |",
        f"| CPU 协同 | {len(partial)} | 同一输入分别验证计算优先调度与实板调度。实板只记录已运行的 NPU 段 |",
        f"| 浮点暂缓 | {len(deferred)} | DOAnet 原图包含浮点和流状态，无 TinyNPU 时间 |",
        "",
        (
            f"本轮重新编译全部文件，复用并核对了 {len(direct)} 份整图和 "
            f"[4 份 YOLO26]({report}v2_ab_y26.csv) 的 A+B 实板记录。另补测 "
            f"[8 份 YOLO11 640]({report}v2_ab_y11.csv)、[5 份 LT-DETRv2 与 OCR]({report}v2_ab_vision.csv)、"
            f"[2 份 TDNN]({report}v2_ab_tdnn.csv)。所有记录均核对同一份 [A+B 位流摘要]({report}v2_ab_resources.csv)。"
        ),
        "",
        (
            "以下统计只使用与 ESP 完全匹配且由 NPU 执行全图的导出。耗时比为 TinyNPU 除以 ESP，每款模型只取各平台最快公开配置。"
            "320 MHz 以实测周期数不变为前提，尚未在该频率实测。"
        ),
        "",
        "| 参考平台 | 可比模型 | 54 MHz 耗时比中位数 | 实测更快 | 320 MHz 耗时比中位数 | 推算更快 |",
        "|---|---:|---:|---:|---:|---:|",
        *latency_summary(direct),
        "",
        "## A+B 新增的下放能力",
        "",
        (
            f"和 [P2 的 compute 调度](espdl_staged_zh.md)相比，A+B 把同一批 {len(previous)} 份协同图中的 NPU 节点从 {prior_nodes:,} 增加到 {now:,}，"
            f"新增 {now - prior_nodes:,} 个。按算子乘加数加权，覆盖率从 {prior_macs:.2%} 提升到 {all_dots:.2%}。"
            "这批协同图仍然各自需要主机算子。"
        ),
        "",
        (
            f"计算优先调度 `native` 在 C 模型上逐一核验了 {total:,} 个节点，剩余 {total - on_device:,} 个节点由主机运行。"
            "乘加数统计显式 Conv、Gemm、MatMul。"
            "宽位点积需要主机展开输入窗口并组装通道，矩阵乘也有动态权重打包成本。即使 MAC 覆盖率达到 100%，整图也可能仍需要 CPU。"
        ),
        "",
        (
            f"串口实板调度 `native_uart` 限制重复传输，实际下放 {subset:,} 个节点，覆盖 {weighted:.2%} 的上述 MAC。"
            f"共验证 {packets} 个程序包，回读 {readback:,} 字节。C、BL4 DV、实板逐包核对，实板输出再注入主机图，核对后续包的输入及最终张量。"
            "两个调度的主机与设备分工不同，不能用覆盖率外推完整耗时。"
        ),
        "",
        "## 需要 CPU 协同的文件及暂缓项",
        "",
        (
            "时间单位为 ms。NPU 段列只计 54 MHz 实板已执行的设备指令，不含主机计算、上传或回读。"
            "右侧为 ESP-DL 的完整模型公开时间，两者测量范围不同，因此不计算比值。"
            "各平台按原文件取最快公开配置，S3 导出保留独立计时。横杠表示没有匹配的公开值。"
        ),
        "",
        "| 文件标识 | 比 P2 新增 NPU 节点 | 计算优先 NPU / 主机节点 | 实板 NPU 节点 | 实板 MAC 占比 | NPU 段 ms | P4 整图 | S31 整图 | S3 整图 | 尚需解决 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in partial:
        lines.append(
            f"| `{r['name']}` | {r['native_delta_nodes'] if r['native_delta_nodes'] != '' else '—'} | {r['native_npu_nodes']} / {r['native_host_nodes']} | "
            f"{r['board_npu_nodes']} | {r['board_mac_pct']:.3f}% | {r['npu_segment_ms']:.3f} | "
            f"{show(r['esp_p4_ms'])} | {show(r['esp_s31_ms'])} | {show(r['esp_s3_ms'])} | {r['blocker']} |"
        )
    lines += [
        "",
        "### 协同调度能得出的延迟结论",
        "",
        (
            "串行运行时，NPU 各段的实测耗时之和是这一调度的整图耗时下限。"
            "公开配置 CSV 中的 `serial_budget_ms` 是 ESP 官方整图耗时减去 54 MHz NPU 各段耗时，"
            "表示若要达到该公开速度，留给主机计算和段间传输的时间。负值表示仅设备段就已经超时，"
            "正值也不能证明协同执行更快。此结论只适用本次串行调度。"
        ),
        "",
        *[
            f"- `{s['name']}` 的 NPU 段共 {s['npu_segment_ms']:.3f} ms，已超过 {s['target']} 整图 "
            f"{int(s['inference_us']) / 1000:g} ms，差值为 {-s['serial_budget_ms']:.3f} ms。"
            for s in exceeded
        ],
        "",
        "### A+B 尚未覆盖的环节",
        "",
        (
            "- YOLO11 640 的首层输出 320×320×16 共 1,638,400 B，超过 1,310,720 B 的单个激活槽。"
            "A+B 的行 Softmax 可处理 400 个位置。整图编译器的注意力组合仍针对 COCO 320，640 还需要前段分块、拼接以及逐头矩阵布局。分割头另含 InsertZeros。"
        ),
        (
            "- YOLO26 的 102 个卷积和 4 个矩阵乘都可下放。每份图还包含 21 个宽位查表节点，以及逐元素运算和布局处理。"
            "详见 [YOLO26 的两种调度](espdl_native_zh.md)。"
        ),
        (
            "- OCR 检测的 736×736 首层和上采样头需要分块。末端若显式生成插零张量，735×735×16 就需要 8,643,600 B，"
            "超过 8 MiB SDRAM。可评估把反卷积拆成分相计算。OCR 识别 S16 仍有 15 个宽位查表及归约。"
        ),
        (
            "- TDNN 的宽位点积已下放，统计池化仍依赖主机的均值、除法和平方根。"
            "LT-DETRv2 的常量体积超过板上 SDRAM，还涉及动态采样、TopK 和归一化。"
        ),
        "",
        "浮点暂缓的三个文件如下。对应平台的公开数据保留在全库 CSV 中。",
        "",
        *[f"- `{r['path']}`" for r in deferred],
        "",
        "## 可直接比较的整图延迟",
        "",
        (
            "计时单位为 ms，包含取指、计算和存储等待，排除前后处理及 UART。320 MHz 保留原实测周期，不额外增加带宽等待，尚未做该频率的硬件测试。"
            "每份文件各测一个固定样本。官方样本和量化舍入可能不同，不能由这些延迟推断数据集精度。"
            "P4 与 S31 使用 P4 文件，S3 文件不替代 P4 文件。"
            "详见[逐模型耗时比、等时频率及 P2 对照](espdl_ab_compare_zh.md)。"
        ),
        "",
        "| 文件标识 | A+B 54 MHz | A+B 320 MHz 推算 | ESP32-P4 | ESP32-S31 | ESP32-S3 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in direct:
        lines.append(
            f"| `{r['name']}` | {r['full_ms']:.3f} | {r['full_ms_at_320']:.3f} | "
            f"{show(r['esp_p4_ms'])} | {show(r['esp_s31_ms'])} | {show(r['esp_s3_ms'])} |"
        )
    lines += [
        "",
        "## 复核",
        "",
        (
            "安装 [Python 依赖](../../../tools/tinynpu/v2/espdl/requirements.txt) 后在仓库根目录复查归档。"
            "增加 `--local` 可验证本地输入、板卡回读、主机重放记录及布局布线产物。"
        ),
        "",
        "```bash",
        "python -B -m evaluation.npu.v2.espdl.ab_coverage --check",
        "python -B -m evaluation.npu.v2.espdl_ab_chart --check",
        "```",
        "",
        (
            "从[固定版本源文件和样本](espdl_zh.md#复现)重新生成分类及 C 模型结果，使用 WSL。"
            "已有 A+B 实板输入包时追加 `--verify-packets` 核对所有整图的指令、参数和输入。"
            "整图测试包与位流的准备见[整图复现步骤](espdl_ab_compare_zh.md#复核)。"
        ),
        "",
        "```bash",
        "export OPENBLAS_NUM_THREADS=1",
        "python -B -m evaluation.npu.v2.espdl.ab_scan",
        'for g in tdnn vision y11 y26; do python -B -m dv.npu.v2.staged prepare "$g" --native-board || exit 1; done',
        "TN_CASE_JOBS=3 bash dv/npu/v2/run.sh v2_ab_tdnn v2_ab_vision v2_ab_y11 v2_ab_y26",
        "```",
        "",
        "以下 PowerShell 命令将 A+B 位流加载到 FPGA 易失 SRAM。按实际端口调整 COM27，并使用安装依赖的 WSL Python。",
        "",
        "```powershell",
        "$tag = Get-Date -Format yyyyMMdd-HHmmss",
        "foreach ($g in 'tdnn','vision','y11','y26') {",
        '    .\\dv\\npu\\v2\\regression.ps1 -Suite "v2_ab_$g" -ResumeAfterDV -Port COM27 -RunTag $tag',
        "    wsl.exe -d Ubuntu2204 -- python3 -B -m dv.npu.v2.staged verify $g --native-board --tag $tag",
        '    if ($LASTEXITCODE) { throw "Replay failed for $g" }',
        "}",
        "```",
        "",
        "最后在 WSL 生成全部表格。重测 YOLO26 后，原有专用报告也需根据新记录重新核对。",
        "",
        "```bash",
        "python -B -m evaluation.npu.v2.espdl.pure --write",
        "python -B -m evaluation.npu.v2.espdl.ab_coverage --write",
        "python -B -m evaluation.npu.v2.espdl_ab_chart",
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    act = parser.add_mutually_exclusive_group(required=True)
    act.add_argument("--write", action="store_true")
    act.add_argument("--check", action="store_true")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    local = args.write or args.local
    scan = compare.read(SCAN)
    direct = list(measured_graphs(scan, local))
    assisted = measured_segments(scan, args.check, local)
    rows, settings = combine(scan, assisted, direct)
    compare.save(ALL, rows, args.check)
    compare.save(SETTINGS, settings, args.check)
    text = render(rows, settings)
    if args.check:
        require(DOC.read_text(encoding="utf-8") == text, "Stale all-model comparison")
    else:
        DOC.write_bytes(text.encode())
    print("PASS", dict(Counter(r["scope"] for r in rows)), len(settings), "ESP settings")


if __name__ == "__main__":
    main()
