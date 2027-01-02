"""Generate the offline A+B inventory and full-graph comparison from board reports.

Run python -B -m evaluation.npu.v2.espdl_ab_chart [--check] from the repository root.
"""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = HERE / "reports/v2_ab_pure_compare.csv"
ALL_MODELS = HERE / "reports/v2_ab_all_models.csv"
OUTPUT = HERE.parents[2] / "docs/npu/v2/espdl_ab_compare.html"
CHIPS = {"ESP32-P4": "p4", "ESP32-S31": "s31"}
MODES = {"": "default", "RUNTIME_MODE_MULTI_CORE": "multi", "RUNTIME_MODE_SINGLE_CORE": "single"}
LABELS = {
    "coco_detect_yolo11n_320_s8_v1": "YOLO11n 320 · COCO",
    "imagenet_cls_mobilenetv2_s8_v1": "MobileNetV2 · ImageNet",
    "mobilenetv2_0_5_128_128_gesture": "MobileNetV2 0.5 · 手势",
    "pedestrian_detect_pico_s8_v1": "Pico · 行人检测",
    "person_reid_feat_osn_s8_v1": "OSNet · 行人重识别",
    "pp_ocr_v6_rec_s8": "PP-OCRv6 · 文字识别",
    "human_face_detect_msr_s8_v1": "MSR · 人脸候选",
    "human_face_detect_mnp_s8_v1": "MNP · 人脸精筛",
    "human_face_feat_mbf_s8_v1": "MBF · 人脸特征",
    "human_face_feat_mfn_s8_v1": "MFN · 人脸特征",
}
for tag, label in (("cat", "猫"), ("dog", "狗"), ("hand", "手"), ("face", "人脸")):
    for size in (224, 416) if tag != "hand" else (224,):
        LABELS[f"espdet_pico_{size}_{size}_{tag}"] = f"ESPDet Pico {size} · {label}"

EXTRA_LABELS = {
    "coco_detect_yolo11n_s8_v1": "YOLO11n 640 · COCO",
    "coco_pose_yolo11n_pose_s8_v1": "YOLO11n 640 · 姿态 v1",
    "coco_pose_yolo11n_pose_s8_v2": "YOLO11n 640 · 姿态 v2",
    "coco_seg_yolo11n_seg_s8_v1": "YOLO11n 640 · 分割",
    "doanet_int16_no_stft_streaming_mf1536": "DOAnet · 流式声源定位",
    "ltdetrv2_s_512": "LT-DETRv2-S 512",
    "ltdetrv2_s_640": "LT-DETRv2-S 640",
    "pp_ocr_v6_det_s8": "PP-OCRv6 · 文字检测",
    "pp_ocr_v6_rec_s16": "PP-OCRv6 · 识别 S16 320",
    "pp_ocr_v6_rec_s16_w640": "PP-OCRv6 · 识别 S16 640",
    "sv_tdnn_tiny_3s": "TDNN Tiny · 声纹 3 s",
    "sv_tdnn_tiny_6s": "TDNN Tiny · 声纹 6 s",
}
for side in (512, 640):
    for package in ("p4", "s3"):
        EXTRA_LABELS[f"yolo26n_{side}_s8_{package}"] = f"YOLO26n {side} · COCO"


def load_data(path, dv=False):
    """Keep one TinyNPU observation per file, independent of ESP core settings."""
    field = "dv_cycles" if dv else "board_cycles"
    models = {}
    revisions = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            stem = row["name"].removeprefix("p4_")
            chip = CHIPS[row["target"]]
            mode = MODES[row["setting"]]
            cycles = int(row[field])
            s3_cycles = int(row["s3_" + field]) if row["s3_" + field] else None
            us = int(row["inference_us"])
            source = row["source"]
            if (
                row["status"] != "PASS"
                or row["name"] != f"p4_{stem}"
                or row["package_target"] != "p4"
                or not row["path"].endswith(f"/p4/{stem}.espdl")
                or row["s3_name"] != (f"s3_{stem}" if s3_cycles else "")
                or int(row["hz"]) != 54_000_000
                or min(cycles, us, s3_cycles or 1) < 1
                or not re.fullmatch(r"models/[a-z0-9_]+/README\.md#L[0-9]+", source)
                or not re.fullmatch(r"[0-9a-f]{40}", row["revision"])
            ):
                raise ValueError(f"Invalid timing or file mapping for {row['name']}")
            revisions.add(row["revision"])
            model = models.setdefault(
                stem,
                {"id": stem, "label": LABELS[stem], "cycles": cycles, "s3": s3_cycles, "p4": {}, "s31": {}},
            )
            p2 = int(row["p2_board_cycles"])
            if p2 <= 0 or model.setdefault("p2", p2) != p2:
                raise ValueError(f"Conflicting P2 measurements for {stem}")
            if (model["cycles"], model["s3"]) != (cycles, s3_cycles) or mode in model[chip]:
                raise ValueError(f"Conflicting or duplicated measurements for {stem}")
            model[chip][mode] = {"us": us, "source": source, "mode": mode}

    if models.keys() != LABELS.keys() or len(revisions) != 1:
        raise ValueError("Expected 17 pure P4 exports from one ESP-DL revision")
    for stem, model in models.items():
        expected = {"multi", "single"} if stem.startswith("imagenet_cls_") else {"default"}
        ocr = stem == "pp_ocr_v6_rec_s8"
        if (
            model["p4"].keys() != expected
            or model["s31"].keys() != (set() if ocr else expected)
            or (model["s3"] is None) != ocr
        ):
            raise ValueError(f"Incomplete or unexpected coverage for {stem}")
    return {"dv": dv, "revision": revisions.pop(), "models": [models[stem] for stem in LABELS]}


def inventory(path, comparison):
    """Check all files against the same export revision and the pure FPGA measurements."""
    pure = {
        f"{target}_{m['id']}": m[field]
        for m in comparison["models"]
        for target, field in (("p4", "cycles"), ("s3", "s3"))
        if m[field] is not None
    }
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            row = {k: item[k] for k in ("name", "path", "target", "scope", "blocker", "native_host_ops")}
            if row["native_host_ops"] and not re.fullmatch(r"[a-zA-Z0-9_= ]+", row["native_host_ops"]):
                raise ValueError("Invalid host operator counts")
            for k in (
                "nodes",
                "native_npu_nodes",
                "native_host_nodes",
                "native_delta_nodes",
                "board_npu_nodes",
                "board_cycles",
                "dv_cycles",
            ):
                row[k] = int(item[k]) if item[k] else None
            for k in ("board_mac_pct", "native_mac_pct", "esp_p4_ms", "esp_s31_ms", "esp_s3_ms"):
                row[k] = float(item[k]) if item[k] else None
                if row[k] is not None and (not math.isfinite(row[k]) or row[k] < 0):
                    raise ValueError(f"Invalid {k} in {row['name']}")
            stem = Path(row["path"]).stem
            target = row["target"]
            if (
                item["revision"] != comparison["revision"]
                or not re.fullmatch(r"models/\w+/models/\w+/\w+\.espdl", row["path"])
                or target != Path(row["path"]).parent.name
                or row["name"] != f"{target}_{stem}"
            ):
                raise ValueError(f"Invalid export or source revision for {row['name']}")
            if row["scope"] == "pure" and pure.pop(row["name"], -1) != row["board_cycles"]:
                raise ValueError(f"Pure measurement mismatch for {row['name']}")
            if row["scope"] == "deferred_float":
                if row["board_cycles"] or row["dv_cycles"]:
                    raise ValueError("Unexpected timing for deferred float model")
            elif (
                target not in ("p4", "s3")
                or (target == "s3" and (row["esp_p4_ms"] is not None or row["esp_s31_ms"] is not None))
                or (target == "p4" and row["esp_s3_ms"] is not None)
                or any(
                    row[k] is None
                    for k in ("nodes", "native_npu_nodes", "native_host_nodes", "board_npu_nodes")
                )
                or row["native_host_nodes"] + row["native_npu_nodes"] != row["nodes"]
                or not 0 < row["board_npu_nodes"] <= row["nodes"]
                or (row["board_mac_pct"] or 0) > 100
                or min(row["board_cycles"] or 0, row["dv_cycles"] or 0) <= 0
            ):
                raise ValueError(f"Invalid timing or schedule for {row['name']}")
            row["label"] = LABELS.get(stem) or EXTRA_LABELS.get(stem, stem)
            rows.append(row)
    if (
        pure
        or len({r["name"] for r in rows}) != len(rows)
        or len(rows) != 55
        or {r["scope"] for r in rows} != {"pure", "host_assisted", "deferred_float"}
    ):
        raise ValueError("Missing or inconsistent A+B exports")
    return rows


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TinyNPU v2 A+B · ESP-DL 模型复核 · __MODE__</title>
<style>
:root{--ink:#142c34;--muted:#506570;--line:#dce4e4;--paper:#fff;--bg:#f3f6f6;
  --tiny:#007158;--p4:#405fbc;--s31:#b85518;--soft:#e1f3ed}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;
  font-variant-numeric:tabular-nums}
main{width:min(1210px,94%);margin:0 auto;padding:24px 0 36px}
h1{font-size:clamp(24px,3vw,34px);margin:18px 0 4px;letter-spacing:-.03em}
p{color:var(--muted);margin:0}
a{color:#175e93;text-underline-offset:3px}
a:hover{color:#063459}
button,select,input{font:inherit;color:inherit;border:0;background:none}
button,select,input[type=range]{cursor:pointer}
button,select{border-radius:7px;padding:7px 12px;font-weight:600}
button:hover{background:#e7eeee}
button[aria-pressed=true]{background:var(--ink);color:#fff}
button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:3px solid #5f96eb;outline-offset:2px}
header,.bar,.brand,.tabs,.controls,.buttons,.clock{display:flex;align-items:center;gap:10px}
header,.bar,.clock{justify-content:space-between;flex-wrap:wrap}
.brand{font-size:16px;font-weight:780;letter-spacing:-.025em}
.brand span{font-weight:550;font-size:13px;color:var(--muted);border-left:1px solid #c4d2d3;padding-left:10px}
#download,select,.tabs{background:white;border:1px solid #cdd9dc}
#download:hover{background:#e5f0ee}
#download svg{vertical-align:-3px;margin-right:7px}
.box{border:1px solid var(--line);background:white;border-radius:13px}
.panel{display:grid;grid-template-columns:1.8fr 1fr 1fr;margin-top:20px;align-items:center}
.panel>div{padding:18px 22px;min-width:0}
.panel>div+div{border-left:1px solid var(--line)}
.metric{font-weight:650}
.metric strong,.clock output{font-size:clamp(24px,3vw,32px);letter-spacing:-.035em;line-height:1.4}
.metric strong{display:block;margin:3px 0}
.metric small,.note,footer{font-size:13px;color:var(--muted);font-weight:400}
.clock output{font-weight:750;color:var(--tiny)}
.clock small{font-size:16px;letter-spacing:0}
.buttons,.tabs{gap:3px;border-radius:9px}
.buttons{background:#f1f5f4;padding:3px}
.buttons button{font-size:13px;padding:6px 10px}
.tabs{padding:4px}
input[type=range]{display:block;width:100%;margin:10px 0 0;accent-color:var(--tiny)}
.bar{margin:24px 0 10px}
.controls{font-size:13px}
.note{margin:8px 0}
.tiny{color:var(--tiny)}.p4{color:var(--p4)}.s31{color:var(--s31)}
.dot{display:inline-block;vertical-align:.1em;width:8px;height:8px;background:currentColor;border-radius:2px;margin-right:6px}
.grid{overflow:auto;max-height:74vh}
table{border-spacing:0;width:100%;text-align:right;white-space:nowrap}
th{position:sticky;top:0;z-index:2;background:#f7fafa;font-size:13px;border-bottom:1px solid #d3dddd;padding:12px}
th button{padding:1px 2px;font-size:inherit}
th button::after{content:" ↕";font-weight:400;color:#748993}
th[aria-sort=ascending] button::after{content:" ↑";color:var(--tiny)}
th[aria-sort=descending] button::after{content:" ↓";color:var(--tiny)}
td{border-bottom:1px solid #e5ecec;padding:10px 14px;background:white;font-size:15px}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;padding-left:19px}
td:first-child{font-size:14px;font-weight:650;z-index:1}
th:first-child{z-index:3}
td small{display:block;color:var(--muted);font-size:12px;font-weight:400}
td a{color:inherit;text-decoration:underline dotted #96a5a9}
td.tiny{font-weight:700;background:#f3faf7}
td:last-child,th:last-child{padding-right:19px}
tr:last-child td{border-bottom:0}
tr:hover td{background:#eef5f6}
.ratio{font-size:14px;font-weight:600;display:inline-block}
.fast{color:var(--tiny);background:var(--soft);padding:2px 7px;border-radius:5px}
.missing{font-size:12px;color:var(--muted)}
.inventory td:first-child{max-width:235px;white-space:normal;overflow-wrap:anywhere}
.inventory td,.inventory th{padding-left:8px;padding-right:8px}
.scope{display:inline-block;font-weight:650;border-radius:5px;padding:2px 7px;font-size:13px}
.pure{color:var(--tiny);background:var(--soft)}
.host_assisted{color:#994307;background:#fff0dc}
.deferred_float{color:#4c596b;background:#edf0f6}
.inventory .mac{display:block;height:4px;margin:6px 0 0 auto;background:#dbe6e4;border-radius:4px;width:72px}
.mac i{display:block;background:var(--tiny);height:100%;border-radius:inherit}
.inventory .chip{display:block;font-size:13px}
.inventory details{margin-top:4px;font-weight:400;font-size:12px;color:var(--muted)}
.inventory summary{cursor:pointer;color:var(--tiny);font-weight:600}
.inventory tr[data-scope=host_assisted] td.tiny{background:#fff7ed;color:#994307}
.inventory tr[data-scope=deferred_float] td.tiny{background:#f3f5f6;color:var(--muted)}
#find{background:white;border:1px solid #cdd9dc;border-radius:7px;padding:7px;width:148px}
.controls{flex-wrap:wrap}
.plot{width:16%;min-width:122px;text-align:left}
.plot i{display:block;height:5px;border-radius:1px 3px 3px 1px;margin:4px 0;background:currentColor;min-width:2px}
footer{padding:16px 2px}
footer p{margin:4px 0}
[hidden]{display:none!important}
@media(max-width:1200px){
  td,th{padding:9px 7px}
  td:first-child,th:first-child{padding-left:10px}
  td:first-child{max-width:210px;white-space:normal;overflow-wrap:anywhere}
  .plot{min-width:90px;width:11%}
}
@media(max-width:1020px){
  .plot,.legend{display:none}
  .inventory td:first-child{max-width:175px}
  .inventory td,.inventory th{padding-left:5px;padding-right:5px}
}
@media(max-width:930px){
  .panel{grid-template-columns:1fr 1fr}
  .panel>div{padding:14px 16px}
  .panel>div:first-child{grid-column:1/-1;border-bottom:1px solid var(--line)}
  .panel>div:nth-child(2){border-left:0}
}
@media(max-width:890px){
  main{padding-top:14px}.brand span{display:none}
  .panel>div{padding:10px 12px}.metric{font-size:13px}
  .metric small,.note{font-size:12px}
  .clock{gap:4px}.clock output{font-size:23px}
  .clock small{font-size:13px}
  .buttons button{font-size:12px;padding:6px 4px}
  #download{font-size:12px;padding:6px 9px}
  .bar{margin:15px 0 0;gap:6px}
  .controls select{padding:6px 4px}
  .tabs{width:100%}.tabs button{flex:1;padding:7px 0;font-size:13px}
  .controls{width:100%;justify-content:space-between}
  .grid{overflow:visible;max-height:none;background:transparent;border:none}
  table{display:block}tbody{display:grid;gap:9px;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr))}
  thead{display:none}
  tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));padding:8px 12px;margin-bottom:9px;
    border:1px solid var(--line);background:white;border-radius:10px;align-items:stretch}
  td,td:first-child,td:last-child{position:static;border:0;padding:6px 4px;text-align:left}
  td:first-child,.inventory td:first-child{grid-column:1/-1;max-width:none;border-bottom:1px solid var(--line);margin-bottom:4px;white-space:normal}
  .inventory .mac{margin-left:0}
  #find{width:100%;order:3}
  td small{word-break:break-all}
  td[data-label]::before{content:attr(data-label);display:block;font-size:12px;font-weight:500;color:var(--muted)}
  td.tiny{border-radius:5px}
}
@media(max-width:400px){
  .controls label{display:grid}
  .metric strong{font-size:20px}
  .metric,.metric small{font-size:11px}
  h1{margin-top:12px}p{font-size:13px}
}
@media(min-width:891px){.mobile{display:none}}
@media print{
  main{width:100%;padding:0}.grid{max-height:none;overflow:visible}
  th,td,td:first-child,th:first-child{position:static;font-size:10px;padding:4px}
  .plot,.tabs,.controls,.buttons,#download,#slider{display:none}
  tr{break-inside:avoid}.panel>div{padding:5px}td small{font-size:9px}
}
</style>
</head>
<body>
<main>
<header>
<div class="brand">
<svg aria-hidden="true" width="30" height="30" viewBox="0 0 30 30" fill="none">
<rect width="30" height="30" rx="7" fill="#142c34"/>
<path d="M8 21V9h4l6 12h4V9" stroke="#91e6c2" stroke-width="3"/></svg>
TinyNPU v2 · A+B <span>Tang Nano 20K · __MODE__</span>
</div>
<button id="download" title="下载当前表格"><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
<path d="M8 1v9m-4-4 4 4 4-4M2 10v4h12v-4"/></svg>下载 CSV</button>
</header>
<h1 id="heading">整图推理耗时对比</h1>
<p id="pureIntro"><strong>__INTRO__</strong> P4 有 17 款可比模型，S31 有 16 款。P2 历史实板时间固定为 54 MHz，不参与 A+B 耗时比计算。</p>
<p id="allIntro" hidden>A+B 重新编译全部 55 份文件。优先下放方案比 P2 多覆盖 __ADDED__ 个节点。<strong>协同任务仅计实板执行的 NPU 段，不能与 ESP 整图耗时计算倍数。</strong></p>
<noscript>请开启 JavaScript 查看离线对照表。</noscript>
<section class="panel box" aria-label="频率和比较结果">
<div>
<div class="clock">
<output for="slider" id="freq"></output>
<div class="buttons" aria-label="频率预设" role="group">
<button data-f="54">54 MHz __BASIS__</button><button data-f="320">320 MHz 推算</button>
</div>
</div>
<input id="slider" type="range" aria-label="TinyNPU 假设时钟频率，单位 MHz" min="1" max="1000" value="54">
</div>
<div id="left" class="metric"></div><div id="right" class="metric"></div>
</section>
<p id="notice" class="note"></p>
<div class="bar">
<div class="tabs" role="group" aria-label="数据视图">
<button id="inventory" aria-pressed="false" hidden>全部 55 份</button>
<button id="compare" aria-pressed="true">ESP 芯片对比</button>
<button id="exports" aria-pressed="false">P4 / S3 导出</button>
</div>
<div class="controls">
<input type="search" id="find" placeholder="模型或主机算子" aria-label="查找模型、文件名或主机算子" hidden>
<label id="scopeLabel" hidden>执行方式
<select id="scope">
<option value="all">全部 55 份</option><option value="pure">整图 __PURE__</option>
<option value="host_assisted">协同 __HOST__</option><option value="deferred_float">暂缓 __FLOAT__</option>
</select></label>
<label id="modeLabel">ImageNet 设置
<select id="mode">
<option value="best">各芯片最快</option><option value="multi">多核</option>
<option value="single">单核</option><option value="all">单核和多核</option>
</select></label>
<label class="mobile">排序 <select id="sort"></select></label>
</div>
</div>
<p class="note" id="caption"></p>
<div class="grid box" tabindex="0">
<table aria-describedby="caption"><thead><tr id="head"></tr></thead><tbody id="rows"></tbody></table>
</div>
<footer>
<p>模型耗时单位为 ms。TinyNPU 计入取指、计算和数据等待，排除 UART 传输、预处理和后处理。公开数据采用 ESP-DL 的模型推理时间。硬件、存储与软件环境不同，单样本耗时无法代表同频效率或数据集精度。</p>
<p>在 ESP 芯片对比页点击 ESP 计时可查看原表。等时频率由 TinyNPU 的周期数除以对应公开耗时得到。P4 CPU 为 400 MHz，S31 CPU 为 320 MHz，两者 PSRAM 均为 250 MHz。ImageNet 单核与多核共用同一份 TinyNPU 计时。PP-OCRv6 的整图样例缺少 S31 公开耗时与 S3 导出，不计入对应汇总。</p>
<a id="source" target="_blank" rel="noopener">ESP-DL 公开数据</a>
</footer>
</main>
<script>
"use strict";
const data = __DATA__;
const origin = data.dv ? "RTL 仿真" : "FPGA 实测";
const basis = f => f===54 ? "__BASIS__" : "推算";
const $ = id => document.getElementById(id);
const base = "https://github.com/espressif/esp-dl/blob/" + data.revision + "/";
const modes = {default:"",multi:"多核",single:"单核"};
const ms = x => x == null ? "" : x.toFixed(3);
function ratio(x){
  const text=x.toFixed(3);
  if(x!==1 && text==="1.000") return x<1?"&lt; 1×":"&gt; 1×";
  return text+"×";
}
const count = x => x.toLocaleString("en-US");
const dot = key => '<i class="dot '+key+'"></i>';
const missing = '<span class="missing">无数据</span>';
const scopes={pure:"整图 NPU",host_assisted:"CPU 协同",deferred_float:"浮点暂缓"};
const scopeOrder=["host_assisted","pure","deferred_float"];
let allFiles=!!data.files, paired=false, sortKey=allFiles?"order":"tiny", ascending=allFiles, csvRows;
$("inventory").hidden=!data.files;
$("source").href = base.replace("/blob/","/tree/") + "models";
$("source").textContent += " · " + data.revision.slice(0,7);
function median(values){
  values.sort((a,b)=>a-b);
  return (values[Math.floor((values.length-1)/2)]+values[Math.floor(values.length/2)])/2;
}
function select(chip,mode){
  if(chip.default) return chip.default;
  if(mode!=="best") return chip[mode];
  return Object.values(chip).sort((a,b)=>a.us-b.us)[0];
}
function timings(f){
  if(allFiles){
    const q=$("find").value.trim().toLowerCase(), s=$("scope").value;
    return data.files.filter(r=>(s==="all"||s===r.scope)&&
      [r.name,r.label,r.path,r.native_host_ops,r.blocker].some(x=>x.toLowerCase().includes(q))).map(r=>({
        ...r, order:scopeOrder.indexOf(r.scope),
        tiny:r.board_cycles ? r.board_cycles/(f*1000) : null
      }));
  }
  return data.models.flatMap(m=>{
    const setting=paired ? "best" : $("mode").value;
    const configs=setting==="all" && m.p4.multi ? ["multi","single"] : [setting];
    return configs.map(c=>{
      const a=select(m.p4,c), b=select(m.s31,c);
      const tiny=m.cycles/(f*1000), s3=m.s3==null ? null : m.s3/(f*1000);
      return {...m,tiny,s3ms:s3,a,b,p4ms:a.us/1000,s31ms:b ? b.us/1000 : null,
        vs4:m.cycles/(f*a.us),vs31:b ? m.cycles/(f*b.us) : null};
    });
  });
}
function metric(title,value,note){
  return title+"<strong>"+value+"</strong><small>"+note+"</small>";
}
function summary(rows,f){
  $("notice").textContent=f===54
    ? "当前显示 54 MHz "+origin+"结果。拖动滑块可在固定周期数下推算其他频率的耗时。"
    : "当前为等周期推算，耗时 = 54 MHz "+origin+"周期 ÷（"+f+" × 1,000）。保留原等待周期，未计入升频后的额外带宽限制，实际可达频率取决于硬件。";
  if(allFiles){
    const n=k=>rows.filter(r=>r.scope===k).length;
    $("left").innerHTML=metric("当前筛选",rows.length+" / 55 份",n("deferred_float")+" 份暂缓");
    $("right").innerHTML=metric("完整 NPU 计时",n("pure")+" 份",n("host_assisted")+" 份另列 NPU 分段计时");
    $("caption").innerHTML="<b>优先下放</b>列出 C 模型验证的 NPU 和主机节点数，增量相对 P2 的 compute 调度。<b>实板</b>显示串口测试的 NPU 节点数 / 总节点数与 MAC 覆盖率。ESP 只列同一导出文件的最快公开配置。";
    return;
  }
  for(const [id,key,name] of [["left","vs4","P4"],["right","vs31","S31"]]){
    if(paired){
      const field=id==="left" ? "tiny" : "s3ms";
      const values=rows.map(r=>r[field]).filter(x=>x!=null);
      $(id).innerHTML=metric((id==="left"?"P4":"S3")+" 导出 · 耗时中位数",ms(median(values))+" ms",
        values.length+" 份整图文件");
    }else{
      const values=rows.map(r=>r[key]).filter(x=>x!=null);
      $(id).innerHTML=metric(dot(name.toLowerCase())+name+" 耗时比中位数",ratio(median(values)),
        "TinyNPU "+(f===54&&!data.dv?"":"预计")+"更快 "+values.filter(x=>x<1).length+" / "+values.length+" 项");
    }
  }
  $("caption").innerHTML=paired
    ? "同一 TinyNPU 分别运行 p4 和 s3 目录下的同名文件。S3 仅指模型导出版本。"
    : '耗时比 = TinyNPU ÷ ESP，小于 1 表示 TinyNPU 更快。<span class="legend">每行三条横线依次为 TinyNPU、P4、S31，以该行最长耗时为满格。</span>';
}
function esp(x){
  if(!x) return missing;
  return '<a target="_blank" rel="noopener" href="'+base+x.source+'">'+(x.us/1000).toFixed(1)+'</a>'+
    (modes[x.mode] ? "<small>"+modes[x.mode]+"</small>" : "");
}
function relative(v,f){
  if(v==null) return "—";
  return '<span class="ratio'+(v<1 ? " fast" : "")+'">'+ratio(v)+'</span><small>等时 '+(v*f).toFixed(1)+' MHz</small>';
}
function bars(r){
  const max=Math.max(r.tiny,r.p4ms,r.s31ms||0);
  return ["tiny","p4ms","s31ms"].map(k=>r[k]==null ? "" :
    '<i class="'+k.replace("ms","")+'" style="width:'+r[k]/max*100+'%"></i>').join("");
}
function scopeText(r){
  return r.scope==="host_assisted" ? "仅 NPU 段" : r.scope==="pure" ? "整图" : "暂缓";
}
function official(r){
  return ["p4","s31","s3"].map(k=>{
    const t=r["esp_"+k+"_ms"];
    return t==null ? "" : '<span class="chip">'+k.toUpperCase()+'　'+t+'</span>';
  }).join("")||"—";
}
function allColumns(time){
  return [
    ["label","模型文件",r=>{
      const note=r.blocker.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
      const ops = r.native_host_ops.split(" ").map(x=>x.replace("="," × ")).join("，");
      return r.label+"<small>"+r.path.split("/").slice(-2).join("/")+"</small>"+
        (note?"<small>"+note+"</small>":"")+
        (ops?"<details><summary>优先下放后剩余的主机算子</summary>"+ops+"</details>":"");
    }],
    ["order","执行方式",r=>'<span class="scope '+r.scope+'">'+scopes[r.scope]+'</span>'],
    ["native_npu_nodes","优先下放",r=>r.native_npu_nodes==null?"—":
      "NPU "+r.native_npu_nodes+"<small>主机 "+r.native_host_nodes+"</small>"+
      (r.native_delta_nodes==null?"":"<small>比 P2 "+(r.native_delta_nodes>=0?"+":"")+r.native_delta_nodes+"</small>")],
    ["board_npu_nodes","实板节点",r=>r.board_npu_nodes==null?"—":r.board_npu_nodes+" / "+r.nodes],
    ["board_mac_pct","实板 MAC",r=>r.board_mac_pct==null?"—":
      r.board_mac_pct.toFixed(2)+'%<span class="mac"><i style="width:'+r.board_mac_pct+'%"></i></span>'],
    ["board_cycles","实板周期",r=>r.board_cycles==null?"—":
      count(r.board_cycles)+"<small>DV "+count(r.dv_cycles)+"</small>"],
    ["tiny","A+B "+time,r=>r.tiny==null?"—":ms(r.tiny)+"<small>"+scopeText(r)+"</small>","tiny"],
    ["","ESP 整图 ms",official]
  ];
}
function columns(f){
  const time=basis(f)+" ms";
  if(allFiles) return allColumns(time);
  const model=["label",paired?"模型":"模型 · P4 导出",r=>r.label+"<small>"+(paired?"":"p4/")+r.id+".espdl</small>"];
  const col=["tiny","P4 导出 "+time,r=>ms(r.tiny),"tiny"];
  if(paired) return [
    model,["cycles","P4 导出周期",r=>count(r.cycles)],col,
    ["s3","S3 导出周期",r=>r.s3 ? count(r.s3) : "—"],
    ["s3ms","S3 导出 "+time,r=>r.s3 ? ms(r.s3ms) : missing]
  ];
  return [
    model,["cycles",data.dv?"仿真周期":"FPGA 周期",r=>count(r.cycles)],
    ["tiny","A+B "+time,r=>ms(r.tiny)+"<small>P2 实板 "+ms(r.p2/54000)+"</small>","tiny"],
    ["p4ms","P4 ms",r=>esp(r.a),"p4"],["vs4","对 P4",r=>relative(r.vs4,f)],
    ["s31ms","S31 ms",r=>esp(r.b),"s31"],["vs31","对 S31",r=>relative(r.vs31,f)],
    ["","耗时对比",bars,"plot"]
  ];
}
function downloadRows(rows,f){
  const t=basis(f);
  if(allFiles){
    const head=["文件路径","目标","执行方式","计时范围","总节点","优先下放 NPU 节点","优先下放主机节点",
      "串口策略 NPU 节点","串口策略 MAC 覆盖率 %","实板周期","DV 周期","频率 MHz","A+B "+t+" ms",
      "P4 整图 ms","S31 整图 ms","S3 整图 ms","限制","ESP-DL 版本","相对 P2 下放节点增量","优先下放 MAC 覆盖率 %","主机算子"];
    return [head,...rows.map(r=>[r.path,r.target,scopes[r.scope],scopeText(r),r.nodes,r.native_npu_nodes,
      r.native_host_nodes,r.board_npu_nodes,r.board_mac_pct,r.board_cycles,r.dv_cycles,r.tiny==null?"":f,
      ms(r.tiny),r.esp_p4_ms,r.esp_s31_ms,r.esp_s3_ms,r.blocker.replace(/^([=+@-])/,"'$1"),data.revision,
      r.native_delta_nodes,r.native_mac_pct,r.native_host_ops])];
  }
  const header=["模型","P4 导出文件","P4 导出 A+B "+origin+"周期","频率 MHz","TinyNPU "+t+" ms","P2 实板 54 MHz ms"];
  if(paired) header.push("S3 导出文件","S3 导出 A+B "+origin+"周期","S3 导出 TinyNPU "+t+" ms");
  else for(const chip of ["P4","S31"]) header.push(chip+" 核心配置",chip+" ms","TinyNPU / "+chip,"等时 "+chip+" MHz",chip+" 来源");
  return [header,...rows.map(r=>{
    const line=[r.label,"p4/"+r.id+".espdl",r.cycles,f,ms(r.tiny),ms(r.p2/54000)];
    if(paired) line.push(r.s3 ? "s3/"+r.id+".espdl" : "",r.s3,ms(r.s3ms));
    else for(const x of [r.a,r.b]){
      if(x) line.push(modes[x.mode],x.us/1000,(r.cycles/(f*x.us)).toFixed(6),(r.cycles/x.us).toFixed(3),base+x.source);
      else line.push("","","","","");
    }
    return line;
  })];
}
function render(){
  const f=Number($("slider").value), rows=timings(f), cols=columns(f);
  $("freq").innerHTML=f+" <small>MHz · "+basis(f)+"</small>";
  document.querySelectorAll("[data-f]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.f)===f));
  $("heading").textContent=allFiles?"ESP-DL 模型复核":"整图推理耗时对比";
  $("pureIntro").hidden=allFiles;
  $("allIntro").hidden=!allFiles;
  $("inventory").setAttribute("aria-pressed",allFiles);
  $("compare").setAttribute("aria-pressed",!allFiles&&!paired);
  $("exports").setAttribute("aria-pressed",paired);
  $("modeLabel").hidden=paired||allFiles;
  $("scopeLabel").hidden=$("find").hidden=!allFiles;
  document.querySelector("table").classList.toggle("inventory",allFiles);
  summary(rows,f);
  rows.sort((a,b)=>{
    const x=a[sortKey], y=b[sortKey];
    if(x==null||y==null) return Number(x==null)-Number(y==null);
    return (ascending?1:-1)*(sortKey==="label" ? x.localeCompare(y,"zh-CN") : x-y);
  });
  const prev=document.activeElement?.dataset.key;
  $("head").innerHTML=cols.map(([k,label,,cls])=>{
    const sorted=k===sortKey ? ' aria-sort="'+(ascending?"ascending":"descending")+'"' : "";
    const title=(cls&&cls!=="plot" ? dot(cls) : "")+label;
    return '<th scope="col" class="'+(cls||"")+'"'+sorted+'>'+
      (k ? '<button data-key="'+k+'">'+title+'</button>' : title)+'</th>';
  }).join("");
  if(prev) $("head").querySelector('[data-key="'+prev+'"]')?.focus({preventScroll:true});
  $("sort").innerHTML=cols.filter(c=>c[0]).map(([k,label])=>
    [false,true].map(dir=>'<option value="'+k+(dir?"+":"-")+'">'+label+(dir?" ↑":" ↓")+'</option>').join("")
  ).join("");
  $("sort").value=sortKey+(ascending?"+":"-");
  $("rows").innerHTML=rows.map(r=>'<tr data-scope="'+(r.scope||"pure")+'">'+cols.map(([k,label,fn,cls])=>
    '<td class="'+(cls||"")+'"'+(k!=="label" ? ' data-label="'+label+'"' : "")+'>'+fn(r)+'</td>'
  ).join("")+"</tr>").join("");
  csvRows=downloadRows(rows,f);
}
function switchView(view){
  if(allFiles!==(view==="inventory")){
    allFiles=view==="inventory";
    sortKey=allFiles?"order":"tiny";
    ascending=allFiles;
  }
  paired=view==="exports";
  document.querySelector(".grid").scrollTop=0;
  if(!columns(54).some(c=>c[0]===sortKey)){sortKey="tiny";ascending=false}
  render();
}
for(const id of ["inventory","compare","exports"]) $(id).onclick=()=>switchView(id);
$("scope").onchange=$("find").oninput=()=>switchView("inventory");
$("mode").onchange=render;
$("slider").oninput=render;
document.querySelectorAll("[data-f]").forEach(b=>b.onclick=()=>{$("slider").value=b.dataset.f;render()});
$("head").onclick=e=>{
  const key=e.target.closest("button")?.dataset.key;
  if(!key) return;
  ascending=sortKey===key ? !ascending : key==="label";
  sortKey=key;
  render();
};
$("sort").onchange=e=>{
  ascending=e.target.value.endsWith("+");
  sortKey=e.target.value.slice(0,-1);
  render();
};
$("download").onclick=()=>{
  const csv=csvRows.map(line=>line.map(v=>'"'+String(v??"").replaceAll('"','""')+'"').join(",")).join("\r\n");
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob(["\ufeff",csv],{type:"text/csv;charset=utf-8"}));
  const suffix=allFiles?"files-"+$("scope").value:paired?"exports":$("mode").value;
  link.download="TinyNPU-AB-"+(data.dv?"DV-":"FPGA-")+suffix+"-"+$("slider").value+"MHz.csv";
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
render();
</script>
</body>
</html>
"""


def render(path, dv=False, all_models=ALL_MODELS):
    data = load_data(path, dv)
    if not dv:
        data["files"] = inventory(all_models, data)
    counts = Counter(r["scope"] for r in data.get("files", []))
    added = sum(r["native_delta_nodes"] or 0 for r in data.get("files", []))
    embedded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    intro = (
        "本页使用 A+B 的 RTL 仿真周期，实板周期另见逐模型记录。"
        if dv
        else "33 份 ESP-DL 文件均已在 A+B 位流上完成整图实测。"
    )
    return (
        PAGE.replace("__DATA__", embedded)
        .replace("__ADDED__", str(added))
        .replace("__PURE__", str(counts["pure"]))
        .replace("__HOST__", str(counts["host_assisted"]))
        .replace("__FLOAT__", str(counts["deferred_float"]))
        .replace("__INTRO__", intro)
        .replace("__MODE__", "RTL 仿真" if dv else "FPGA 实测")
        .replace("__BASIS__", "仿真" if dv else "实测")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--all-models", type=Path, default=ALL_MODELS, help="55-file A+B execution inventory")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dv", action="store_true", help="use only A+B RTL simulation cycles for TinyNPU")
    parser.add_argument("--check", action="store_true", help="verify the generated HTML without rewriting it")
    args = parser.parse_args()
    if args.dv and args.output.resolve() == OUTPUT:
        parser.error("Use --output to save the RTL simulation view separately")
    page = render(args.input, args.dv, args.all_models)
    if args.check:
        if args.output.read_text(encoding="utf-8") != page:
            parser.error(f"Stale comparison page: {args.output}")
    else:
        args.output.write_bytes(page.encode("utf-8"))
    print(f"{args.output} · {'DV' if args.dv else 'FPGA / 55 files'} · 17 P4 / 16 S3 pure")


if __name__ == "__main__":
    main()
