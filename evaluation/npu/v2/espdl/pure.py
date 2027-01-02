"""Compare all full-graph A+B runs with the pinned ESP32-P4 and S31 model times."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import median

from dv.npu.v2 import (
    compact,
    compact_gate,
    compact_resources,
    gate,
    optimization_gate,
    suite,
)

from . import compare
from .public import COMMIT, ROOT, require

REPORTS = compare.REPORTS
GROUPS = {
    "v2_ab_qsmall": ("v2_opt_qsmall",),
    "v2_ab_q224": ("v2_opt_q224", "v2_opt_qocr"),
    "v2_ab_qlarge": ("v2_opt_qlarge",),
    "v2_ab_qend": ("v2_opt_q416", "v2_opt_320"),
}
TARGETS = ("ESP32-P4", "ESP32-S31")
DETAIL = REPORTS / "v2_ab_pure_models.csv"
MATCHED = REPORTS / "v2_ab_pure_compare.csv"
DOCUMENT = ROOT / "docs/npu/v2/espdl_ab_compare_zh.md"


def prepare():
    """Reuse identical P2 workloads, refreshing read counters through the A+B C model."""
    base = inventory()
    for name, sources in GROUPS.items():
        folder = suite.P1 / name
        if not folder.exists():
            if len(sources) == 1:
                suite.restage(name, sources[0])
            else:
                suite.bundle(name, sources)
        plan = compare.load(folder / "plan.json")
        members = group_members(base, sources)
        require(Counter(c["name"] for c in plan["cases"]) == Counter(members.keys()), name + " cases changed")
        for case, old in members.items():
            check_payloads(name, case, old)
        compact.remeasure(folder)


def group_members(base, sources):
    return {
        (r["suite"] + "__" if len(sources) > 1 else "") + r["name"]: r
        for r in base
        if r["status"] == "PASS" and r["suite"] in sources
    }


def inventory():
    """Select from the full A+B scan. Look up P2 only for the historical comparison."""
    scan = compare.read(REPORTS / "v2_ab_scan.csv")
    sources = {r["path"]: r for r in compare.read(REPORTS / "espdl_inventory.csv")}
    prior = {r["path"]: r for r in compare.read(REPORTS / "v2_opt_results.csv")}
    require(len(scan) == len(sources) and {r["path"] for r in scan} == sources.keys(), "Missing A+B models")
    base = []
    for current in scan:
        path = current["path"]
        require(current["revision"] == sources[path]["revision"] == COMMIT, path)
        require(current["source_sha256"] == sources[path]["sha256"], path)
        if current["scope"] == "pure":
            require(not current["lower_error"] and int(current["native_host_nodes"]) == 0, path)
            old = prior.get(path, {})
            require(old.get("status") == "PASS", path + " needs an independent A+B board suite")
            require(old["descriptor_sha256"] == current["descriptor_sha256"], path + " commands changed")
            require(old["gold_sha256"] == current["output_sha256"], path + " C result changed")
            base.append(old)
        else:
            require(current["scope"] in ("host_assisted", "deferred_float") and current["lower_error"], path)
            base.append(dict(current, status="unsupported", reason=current["lower_error"], suite=""))
    return base


def check_payloads(group, case, old):
    """Compare the exact P2 payloads, allowing new file names and DMA read counts."""
    current = suite.P1 / group
    prior = suite.P1 / old["suite"]
    (a,) = [x for x in compare.load(current / "plan.json")["cases"] if x["name"] == case]
    plan = compare.load(prior / "plan.json")
    (b,) = [x for x in plan["cases"] if x["name"] == old["name"]]
    # A freshly regenerated plan may already count A+B reads. Recover the P2 packet identity.
    _, packet = suite.bind(prior, plan, {**b, "read_words": int(old["read_words"])})
    require(packet == old["packet_sha256"], case + " P2 workload changed")
    for key in suite.KEYS:
        if key in a or key in b:
            require(a[key]["offset"] == b[key]["offset"], case + " base address changed")
            require(
                suite.contents(current, a[key]) == suite.contents(prior, b[key]), case + " changed " + key
            )
    require(a["heads"] == b["heads"], case + " head layout changed")
    require(
        sha256((current / (case + ".gold")).read_bytes()).hexdigest() == old["gold_sha256"],
        case + " reference changed",
    )


def profile_hash(entries):
    fields = ("cycles", "dot_cycles", "ahead_cycles", "captures")
    raw = "".join(" ".join(e[k] for k in fields) + "\n" for e in entries)
    return sha256(raw.encode()).hexdigest()


def changes(group, members, baseline):
    """Tie per-op cycle movements to the validated P2 and A+B DV launch profiles."""
    by_case = defaultdict(list)
    for entry in compare.read(REPORTS / f"{group}_profile.csv"):
        by_case[entry["case"]].append(entry)
    stamp = compare.load(REPORTS / f"{group}_simulated.json")
    require(by_case.keys() == stamp["profiles"].keys() == members.keys(), group + " incorrect profiles")
    for case, entries in by_case.items():
        require(profile_hash(entries) == stamp["profiles"][case], case + " modified profile")
        old = members[case]
        original = baseline[old["name"]]
        require(profile_hash(original) == old["dv_profile_sha256"], case + " modified P2 profile")
        require(len(entries) == len(original) == int(old["launches"]) + 1, case + " profile length")
        delta = Counter()
        for before, after in zip(original, entries, strict=True):
            require(before["index"] == after["index"], case + " instruction order")
            delta[before["op"]] += int(after["cycles"]) - int(before["cycles"])
        yield case, delta


def captures(base, local):
    (build,) = compare.read(REPORTS / "v2_ab_resources.csv")
    compact_gate.check_resources(build)
    if local:
        routed = compact_resources.collect()
        require(all(str(routed[k]) == v for k, v in build.items()), "Local FPGA build differs")
    source = suite.source_digest()
    baseline = defaultdict(list)
    for entry in compare.read(REPORTS / "v2_opt_dv_profile.csv"):
        baseline[entry["case"]].append(entry)
    records = {}
    for group, sources in GROUPS.items():
        members = group_members(base, sources)
        rows = gate.verify(group, len(members), 1, {build["fs_sha256"]}, source, local)
        require({r["case"] for r in rows} == members.keys(), group + " cases changed")
        diffs = dict(changes(group, members, baseline))
        for r in rows:
            case = r["case"]
            delta = diffs[case]
            old = members[case]
            if local:
                check_payloads(group, case, old)
            for newkey, oldkey in (
                ("descriptor_sha256", "descriptor_sha256"),
                ("board_sha256", "gold_sha256"),
                ("launches", "launches"),
                ("board_bytes", "board_bytes"),
                ("write_words", "write_words"),
            ):
                require(r[newkey] == old[oldkey], case + " changed " + newkey)
            cycles = int(r["board_cycles"])
            dv = int(r["dv_cycles"])
            p2 = int(old["board_cycles"])
            require(sum(delta.values()) == dv - int(old["dv_cycles"]), case + " DV profile delta")
            require(min(cycles, dv, p2) > 0 and int(r["hz"]) == int(old["hz"]) == 54_000_000, case)
            records[old["path"]] = {
                "path": old["path"],
                "family": old["family"],
                "name": old["name"],
                "target": old["target"],
                "suite": group,
                "case": case,
                "status": "PASS",
                "reason": "",
                "trials": int(r["trial"]),
                "launches": r["launches"],
                "board_bytes": r["board_bytes"],
                "read_words": r["read_words"],
                "write_words": r["write_words"],
                "p2_read_words": old["read_words"],
                "p2_dv_cycles": int(old["dv_cycles"]),
                "up2_cycle_delta": delta["UP2"],
                "avgpool_cycle_delta": delta["AVGPOOL"],
                "maxpool_cycle_delta": delta["MAXPOOL"],
                "dv_cycles": dv,
                "board_cycles": cycles,
                "hz": int(r["hz"]),
                "p2_board_cycles": p2,
                "change_pct": round(100 * (cycles / p2 - 1), 6),
                "dv_us_at_54mhz": round(dv / 54, 6),
                "fpga_us": round(cycles / 54, 6),
                "fpga_us_at_320mhz": round(cycles / 320, 6),
                "source_sha256": old["source_sha256"],
                "input_sha256": old["input_sha256"],
                "input_source": old["input_source"],
                "descriptor_sha256": r["descriptor_sha256"],
                "board_sha256": r["board_sha256"],
                "bitstream_sha256": r["bitstream_sha256"],
                "firmware_sha256": r["firmware_sha256"],
                "packet_sha256": r["input_sha256"],
                "different": old["different"],
                "elements": old["elements"],
                "mae": old["mae"],
                "max_abs": old["max_abs"],
                "revision": COMMIT,
            }
    require(records.keys() == {r["path"] for r in base if r["status"] == "PASS"}, "Missing A+B records")
    return [records[r["path"]] for r in base if r["status"] == "PASS"]


def match(base, details):
    """Join on the official file path. Never substitute the S3 export in a ratio."""
    jobs = {r["path"]: r for r in details}
    by_name = {r["name"]: r for r in details}
    public = {(r["path"], r["target"], r["setting"]): r for r in compare.read(REPORTS / "espdl_public.csv")}
    require(Counter(r["target"] for r in details) == {"p4": 17, "s3": 16}, "Unexpected target mix")
    for r in base:
        if r["path"] not in jobs:
            jobs[r["path"]] = {k: r[k] for k in ("target", "name", "family", "suite", "status", "reason")}
    matched = []
    for r in compare.compare(jobs):
        if r["target"] not in TARGETS or r["status"] != "PASS":
            continue
        require(r["package_target"] == "p4" and r["name"].startswith("p4_"), r["path"])
        ref = public[r["path"], r["target"], r["setting"]]
        require(
            ref["cpu_mhz"] == ("400" if r["target"] == "ESP32-P4" else "320")
            and ref["psram_mhz"] == "250"
            and ref["unit"] == "ms",
            r["path"] + " ESP test configuration changed",
        )
        item = jobs[r["path"]]
        other = by_name.get("s3_" + r["name"][3:], {})
        require(bool(other) == (r["family"] != "pp_ocr_v6"), r["path"] + " S3 counterpart")
        r.update(
            input_shape=ref["input"],
            esp_cpu_mhz=ref["cpu_mhz"],
            esp_psram_mhz=ref["psram_mhz"],
            metric2=ref["metric2"],
            accuracy2=ref["accuracy2"],
            metric_source=ref["metric_source"],
            config_source=ref["config_source"],
            mapping_source=ref["mapping_source"],
            s3_name=other.get("name", ""),
            s3_board_cycles=other.get("board_cycles", ""),
            s3_dv_cycles=other.get("dv_cycles", ""),
            p2_board_cycles=item["p2_board_cycles"],
            fpga_us_at_320mhz=item["fpga_us_at_320mhz"],
            tiny_over_esp_320=round(item["board_cycles"] / (320 * r["inference_us"]), 9),
            break_even_mhz=round(item["board_cycles"] / r["inference_us"], 6),
            dv_us_at_320mhz=round(item["dv_cycles"] / 320, 6),
            dv_over_esp_at_320mhz=round(item["dv_cycles"] / (320 * r["inference_us"]), 9),
            p2_over_esp_at_54mhz=round(item["p2_board_cycles"] / (54 * r["inference_us"]), 9),
            s3_p2_board_cycles=other.get("p2_board_cycles", ""),
        )
        matched.append(r)
    require(Counter(r["target"] for r in matched) == dict(zip(TARGETS, (18, 17))), "Missing ESP settings")
    require(
        {r["s3_name"] for r in matched if r["s3_name"]}
        == {r["name"] for r in details if r["target"] == "s3"},
        "Missing S3 sample",
    )
    return matched


def fastest(rows, target):
    best = {}
    for row in rows:
        if row["target"] == target:
            key = row["name"]
            if key not in best or row["inference_us"] < best[key]["inference_us"]:
                best[key] = row
    return best


LABELS = {
    "mobilenetv2_0_5_128_128_gesture": "MobileNetV2 0.5 手势 128",
    "imagenet_cls_mobilenetv2_s8_v1": "MobileNetV2 ImageNet 224",
    "coco_detect_yolo11n_320_s8_v1": "YOLO11n COCO 320",
    "pedestrian_detect_pico_s8_v1": "Pico 行人检测",
    "person_reid_feat_osn_s8_v1": "OSNet 行人重识别",
    "pp_ocr_v6_rec_s8": "PP-OCRv6 文字识别 S8",
    "human_face_detect_msr_s8_v1": "人脸检测 MSR",
    "human_face_detect_mnp_s8_v1": "人脸精修 MNP",
    "human_face_feat_mbf_s8_v1": "人脸特征 MBF",
    "human_face_feat_mfn_s8_v1": "人脸特征 MFN",
    **{
        f"espdet_pico_{size}_{size}_{kind}": f"ESPDet {label} {size}"
        for kind, label in (("cat", "猫"), ("dog", "狗"), ("face", "人脸"), ("hand", "手部"))
        for size in ((224,) if kind == "hand" else (224, 416))
    },
}


def render(details, rows):
    p4, s31 = (fastest(rows, t) for t in TARGETS)
    require(set(p4) == {"p4_" + k for k in LABELS} and len(s31) == 16, "Incorrect model coverage")
    src = "https://github.com/espressif/esp-dl/blob/" + COMMIT + "/"
    report = "../../../evaluation/npu/v2/reports/"
    cycles = sum(r["board_cycles"] for r in details)
    previous = sum(r["p2_board_cycles"] for r in details)
    changed = [r for r in details if int(r["read_words"]) > int(r["p2_read_words"])]
    worst = max(abs(r["board_cycles"] / r["dv_cycles"] - 1) for r in details)
    total_bytes = sum(int(r["board_bytes"]) for r in details)
    lines = [
        "# TinyNPU v2 A+B 纯 NPU 模型与 ESP32-P4、ESP32-S31 对比",
        "",
        (
            f"[A+B 全部 55 份复核](espdl_ab_all_zh.md) · [交互图表](espdl_ab_compare.html) · [33 份整图实测]({report}v2_ab_pure_models.csv) · "
            f"[35 条公开配置逐项对照]({report}v2_ab_pure_compare.csv) · [ESP-DL 来源](espdl_public_zh.md)"
        ),
        "",
        (
            "固定版本的 55 份 ESP-DL 导出中，33 份可一次提交给 TinyNPU 执行整图，覆盖 17 款模型。"
            "其中有 17 份 P4 导出和 16 份 S3 导出。ESP32-P4 与 ESP32-S31 均采用 P4 文件，"
            "所以两列对比都使用同一份 P4 文件在 TinyNPU 上的计时。S3 文件的实测时间单列。"
            "重新编译后另有 19 份需要主机协同，包括 [YOLO26](espdl_native_zh.md)，还有 3 份浮点流式模型暂缓。"
            "详见[全部候选文件的实测范围、分段周期与未下放算子](espdl_ab_all_zh.md)。"
        ),
        "",
        "## 结论",
        "",
        (
            "每款模型计一次，每个平台取该模型最快的公开配置。耗时比为 TinyNPU 时间除以 ESP 时间，"
            "低于 1 表示 TinyNPU 耗时更短。最后两列固定实测周期，仅把时钟换算到 320 MHz。"
        ),
        "",
        "| 平台 | 模型数 | 54 MHz 耗时比中位数 | 54 MHz 更快 | 320 MHz 推算耗时比中位数 | 320 MHz 推算更快 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for target, group in zip(TARGETS, (p4, s31)):
        measured = [r["tiny_over_esp"] for r in group.values()]
        projected = [r["tiny_over_esp_320"] for r in group.values()]
        lines.append(
            f"| {target} | {len(group)} | {median(measured):.3f}× | {sum(v < 1 for v in measured)} | "
            f"{median(projected):.3f}× | {sum(v < 1 for v in projected)} |"
        )
    common = p4.keys() & s31.keys()
    elapsed = sum(p4[k]["board_cycles"] for k in common) / 54000
    totals = [sum(g[k]["inference_us"] for k in common) / 1000 for g in (p4, s31)]
    limits = [max(g.values(), key=lambda r: r["break_even_mhz"]) for g in (p4, s31)]
    thresholds = [
        f"追平 {r['target']} 需要 {r['break_even_mhz']:.2f} MHz（{LABELS[r['name'][3:]]}）" for r in limits
    ]
    lines += [
        "",
        (
            f"仅看三方都有计时的 {len(common)} 款模型，每款各跑一次的耗时相加，TinyNPU 54 MHz 为 {elapsed:,.2f} ms，"
            f"ESP32-P4 为 {totals[0]:,.2f} ms，ESP32-S31 为 {totals[1]:,.2f} ms。"
            f"等周期换算的 TinyNPU 320 MHz 合计为 {elapsed * 54 / 320:,.2f} ms。"
            "合计更受大模型影响，与按模型计算的比值中位数含义不同。"
        ),
        "",
        (
            "若要求每一款可比模型都达到对应平台的公开速度，在周期数不变的假设下，"
            + "，".join(thresholds)
            + "。"
            "括号内为决定最低频率的模型。当前 Tang Nano 20K 实板工作在 54 MHz。"
        ),
        "",
        "## 逐模型延迟",
        "",
        (
            "单位为毫秒。模型名链接到 Espressif 固定提交中的原表。TinyNPU 54 MHz 是实板计数，320 MHz 为等周期预测。"
            "ESP 列使用官方 model(ms)，不含前后处理。缺少对应计时的单元格用横杠表示。"
        ),
        "",
        "| 模型 | TinyNPU 54 MHz | ESP32-P4 | 54 MHz / P4 | ESP32-S31 | 54 MHz / S31 | TinyNPU 320 MHz 推算 | S3 文件在 54 MHz |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        r, b = p4["p4_" + key], s31.get("p4_" + key)
        other = f"{r['s3_board_cycles'] / 54000:.3f}" if r["s3_name"] else "—"
        second = f"{b['inference_us'] / 1000:g} | {b['tiny_over_esp']:.3f}×" if b else "— | —"
        lines.append(
            f"| [{label}]({src}{r['source']}) | {r['fpga_us'] / 1000:.3f} | "
            f"{r['inference_us'] / 1000:g} | {r['tiny_over_esp']:.3f}× | {second} | "
            f"{r['fpga_us_at_320mhz'] / 1000:.3f} | {other} |"
        )
    lines += [
        "",
        (
            f"- [ImageNet MobileNetV2]({src}models/imagenet_cls/README.md#L10) 有两种公开配置。"
            "P4 多核 125.1 ms、单核 164.6 ms，S31 多核 302.1 ms、单核 292.2 ms。S31 只有一个核有 SIMD。"
            "表格取 P4 多核和 S31 单核。CSV 保留两种配置。"
        ),
        "- MSR 生成候选框，MNP 的时间对应单个候选框。文字识别按单行输入计算，S31 没有该 S8 识别模型的公开计时。",
        (
            "- 320 MHz 推算使用实测周期 ÷ 320,000 得到毫秒数。假设取指、计算和存储等待周期数都不变。"
            "没有在 320 MHz 板上运行，也没有验证更高频率下的外部存储带宽。"
        ),
        "",
        "## 实测周期和等时频率",
        "",
        (
            "下表使用 P4 导出。变化列比较 A+B 与 P2 两次 54 MHz 实板计数，差异小于 0.005% 时列出周期差。"
            "每份文件仅测一次，微小差异可能来自存储等待的波动。"
            "等时频率为 A+B 实测周期除以 ESP 的公开微秒数，表示总周期不变时达到同一延迟的理论频率。"
            "320 MHz 两列均为 TinyNPU 推算耗时除以对应 ESP 耗时。"
        ),
        "",
        "| 模型 | P2 实板周期 | A+B 仿真周期 | A+B 实板周期 | 实板变化 | 320 MHz / P4 | 320 MHz / S31 | 等时 P4 MHz | 等时 S31 MHz |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    info = {r["name"]: r for r in details}
    for key, label in LABELS.items():
        name = "p4_" + key
        r, a, b = info[name], p4[name], s31.get(name)
        s31_ratio = f"{b['tiny_over_esp_320']:.3f}×" if b else "—"
        s31_mhz = f"{b['break_even_mhz']:.2f}" if b else "—"
        delta = r["board_cycles"] - r["p2_board_cycles"]
        change = (
            f"{r['change_pct']:+.2f}%"
            if abs(r["change_pct"]) >= 0.005
            else (f"{delta:+,} 周期" if delta else "0")
        )
        lines.append(
            f"| {label} | {r['p2_board_cycles']:,} | {r['dv_cycles']:,} | {r['board_cycles']:,} | "
            f"{change} | {a['tiny_over_esp_320']:.3f}× | {s31_ratio} | "
            f"{a['break_even_mhz']:.2f} | {s31_mhz} |"
        )
    osnet = info["p4_person_reid_feat_osn_s8_v1"]
    extra_reads = sum(int(r["read_words"]) - int(r["p2_read_words"]) for r in details)
    lines += [
        "",
        (
            f"与 [P2 实测](espdl_p2_board_zh.md) 相比，同样 33 份文件的周期总数从 {previous:,} 变为 {cycles:,}，"
            f"变化 {cycles / previous - 1:+.2%}。其中 {len(changed)} 份文件的 DMA 读取量增加，共多读 {extra_reads:,} 个 32 位字。"
            "A+B 将最近邻上采样和部分池化改用共享逐点路径，腾出空间实现两路 INT16 点积。"
            "这 33 份整图沿用原指令和输入，所有输出摘要均与 P2 一致。"
        ),
        "",
        (
            f"OSNet 的 P4 文件实板周期变化 {osnet['change_pct']:+.2f}%。对照新旧 RTL 的逐指令记录，"
            f"整图仿真增加 {osnet['dv_cycles'] - osnet['p2_dv_cycles']:,} 周期，"
            f"其中两条 AVGPOOL 共增加 {osnet['avgpool_cycle_delta']:,} 周期，DMA 读取量不变。"
            "两个平均池化层都采用 2×2 窗口、步长 2，窗口互不重叠，逐点调度开销增加。"
            f"详见 [P2 指令记录]({report}v2_opt_dv_profile.csv) 与 [A+B 指令记录]({report}v2_ab_qsmall_profile.csv)。"
        ),
        "",
        "## 验证与版本",
        "",
        (
            f"使用 [A+B 位流资源记录]({report}v2_ab_resources.csv)，Tang Nano 20K GW2AR-18C，54 MHz。"
            f"33 份文件各运行一个固定样本，共回读 {total_bytes:,} B，C 模型、BL4 RTL 仿真和实板输出逐字节一致，"
            f"单个文件实板与仿真周期的最大相对差为 {worst:.5%}。"
            "NPU 周期包含指令获取、执行和存储等待，排除主机预处理、串口上传、回读、解码与 NMS。"
        ),
        "",
        (
            f"对照数据来自 [ESP-DL {COMMIT[:7]}](https://github.com/espressif/esp-dl/tree/{COMMIT}/models)。"
            "ESP32-P4 的 CPU 为 400 MHz，ESP32-S31 为 320 MHz，公开配置中 PSRAM 均为 250 MHz。"
            "ESP 侧为官方模型运行时间，不能据此推导独立加速器周期、同频 IPC 或数据集精度。"
            "三端一致性验证的是 TinyNPU 数值路径。官方的输入样本可能不同。P4 量化规则与 TinyNPU 存在舍入差异，"
            "详见[样本语义核对](espdl_p2_board_zh.md)。CSV 中的 accuracy 和 accuracy2 沿用 ESP-DL 公布的精度及其适用范围，"
            "TinyNPU 仅做了固定样本的一致性测试。"
        ),
        "",
        "## 复核",
        "",
        (
            "在仓库根目录运行以下命令可检查归档的模拟签名、UART 记录、位流身份与表格。"
            "加上 `--local` 会核对本机生成的位流、输入包和原始回读。"
        ),
        "",
        "```bash",
        "python3 -B -m evaluation.npu.v2.espdl.pure --check",
        "python3 -B -m evaluation.npu.v2.espdl_ab_chart --check",
        "```",
        "",
        (
            "如需复现实测，先按 [P2 准备步骤](espdl_p2_zh.md#复现与审计)用 `dv.npu.v2.optimization --p2` 生成六组原始输入包，已有的包可以直接复用。"
            "准备好与资源记录匹配的 [A+B 位流与串口固件](espdl_native_zh.md)。"
            "在 WSL 中复用相同测试包，重新运行 C 模型和 BL4 仿真。"
        ),
        "",
        "```bash",
        "python3 -B -m evaluation.npu.v2.espdl.pure --prepare",
        "TN_CASE_JOBS=2 bash dv/npu/v2/run.sh " + " ".join(GROUPS),
        "```",
        "",
        (
            "在 Windows PowerShell 中按实板端口调整 COM27。这一步逐组下载至 FPGA 的易失 SRAM 并回读。"
            "四组全部通过后用具备 NumPy 的 Python 生成实测报告和交互页。"
        ),
        "",
        "```powershell",
        "foreach ($suite in @('" + "', '".join(GROUPS) + "')) {",
        "    .\\dv\\npu\\v2\\regression.ps1 -Suite $suite -ResumeAfterDV -Port COM27",
        '    if (-not $?) { throw "$suite failed" }',
        "}",
        "python -B -m evaluation.npu.v2.espdl.pure --write",
        "python -B -m evaluation.npu.v2.espdl_ab_chart",
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true", help="stage the six existing P2 workload groups")
    action.add_argument("--check", action="store_true", help="check the current A+B archive and reports")
    action.add_argument("--write", action="store_true", help="rebuild reports from verified local FPGA runs")
    parser.add_argument("--local", action="store_true", help="verify raw packets, captures and routed build")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    base = inventory()
    local = args.local or args.write
    optimization_gate.main(False)
    details = captures(base, local)
    rows = match(base, details)
    doc = render(details, rows)
    compare.save(DETAIL, details, args.check)
    compare.save(MATCHED, rows, args.check)
    if args.check:
        require(DOCUMENT.read_text(encoding="utf-8") == doc, "Outdated comparison document")
    else:
        DOCUMENT.write_bytes(doc.encode())
    print("PASS 33 full graphs, 17 P4 files, 16 S3 variants, 35 official P4/S31 configurations")


if __name__ == "__main__":
    main()
