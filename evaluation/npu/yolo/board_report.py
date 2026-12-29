"""Verify the saved readbacks and render real detections over unmodified photos."""
import base64
import hashlib
import json
import statistics
import zlib
from pathlib import Path
from decode import proposals, iou, nms

ROOT = Path(__file__).resolve().parents[3]/"work/ped"
BOARD = ROOT/"board-yolo32"


def load(path):
    return json.loads(path.read_text())


def original(xyxy, c):
    nw, nh, dx, dy = c["resize"]
    w, h = c["size"]
    sx, sy = w/nw, h/nh
    return [round(max(0, min(bound, (v-d)*s)), 1)
            for v, d, s, bound in zip(xyxy, [dx, dy]*2, [sx, sy]*2, [w, h]*2)]


def decode_case(c, plan, log):
    key = c["name"]
    outputs, timings = [], {}
    for mode in ("base", "ped"):
        model = plan["models"][mode]
        name = key+"-"+mode
        raw = (BOARD/(name+".raw")).read_bytes()
        assert raw == (ROOT/(key+".gold")).read_bytes()
        stats = load(BOARD/(name+".json"))
        assert stats["cycles"] == stats["fetch"]+stats["exec"]+model["count"]
        assert stats["status"] == 2 and stats["index"] == model["count"]-1
        stats["ms"] = stats["cycles"]*1000/stats["hz"]
        stats["cpu_ms"] = stats["cpu_ticks"]/27000
        assert abs(stats["ms"]-stats["cpu_ms"]) < .1
        timings[mode] = stats
        candidates = []
        lines = log.split(name+" rc=0 ", 1)[1].splitlines()
        for i, h in enumerate(model["heads"]):
            block, raw = raw[:h["bytes"]], raw[h["bytes"]:]
            assert f"crc={zlib.crc32(block):08X}" in lines[i+1]
            candidates.extend(proposals(5, 1, h, block, plan["conf"]))
        assert not raw
        outputs.append(nms(candidates, plan["iou"], 100))
    assert outputs[0] == outputs[1]
    detections = outputs[-1]
    taken = set()
    for d in detections:
        overlap, idx = max(((iou(d["xyxy"], b), i) for i, b in enumerate(c["truth"])
                            if i not in taken), default=(0., -1))
        d["iou"] = overlap
        d["hit"] = overlap >= .5
        if d["hit"]:
            taken.add(idx)
        d["original"] = original(d["xyxy"], c)
    for part in (c["image"], c["png"]):
        crc = zlib.crc32((ROOT/part["file"]).read_bytes())
        assert crc == part["crc"]
        assert any(line.startswith("C "+part["file"]+" ") and f"crc={crc:08X} PASS" in line
                   for line in log.splitlines())
    return dict(name=key, png_address=hex(c["png"]["offset"]+0x30000000),
                png_bytes=c["png_bytes"], size=c["size"], timings=timings, tp=len(taken),
                targets=[original(b, c) for b in c["truth"]], detections=detections)


def overlay(xyxy, w, h, label, kind):
    x, y, x2, y2 = xyxy
    size = max(w/45, h/40)
    width = max(1, size*.17)
    box = f'<rect x="{x}" y="{y}" width="{x2-x}" height="{y2-y}" fill="none" stroke="currentColor" stroke-width="{width}"/>'
    if label:
        left, top = min(x, w-size*5.5), max(0, y-size*1.4)
        box += f'<rect x="{left}" y="{top}" width="{size*5.5}" height="{size*1.4}" fill="currentColor"/><text x="{left+size*.3}" y="{top+size*1.05}" font-size="{size}" font-weight="bold" fill="#101f31">{label}</text>'
    return f'<g class="{kind}">{box}</g>'


def render(c):
    key = c["name"]
    data = base64.b64encode((ROOT/(key+".png")).read_bytes()).decode()
    w, h = c["size"]
    marks, rows = "", ""
    for i, d in enumerate(c["detections"], 1):
        score = f'{d["score"]:.1%}'
        kind = "hit" if d["hit"] else "extra"
        marks += overlay(d["original"], w, h, f"{i}　{score}", kind)
        rows += f'<tr><td>{i}</td><td>{score}</td><td>{d["stride"]}</td><td>{d["iou"]:.2f}</td></tr>'
    for b in c["targets"]:
        marks += overlay(b, w, h, "", "gt")
    tp = c["tp"]
    return f"""<article><h2>{key} <small>{w} × {h}　·　{c["png_address"]}</small></h2>
<div class="grid"><svg viewBox="0 0 {w} {h}" aria-label="{key} 检测框和标注">
<image width="{w}" height="{h}" href="data:image/png;base64,{data}"/>{marks}</svg>
<div><strong>{tp} 匹配　{len(c['detections'])-tp} 未匹配　{len(c['targets'])-tp} 漏检</strong>
<p>融合前 {c["timings"]["base"]["ms"]:.3f} ms<br>融合后 {c["timings"]["ped"]["ms"]:.3f} ms</p>
<table><thead><tr><th>编号</th><th>分数</th><th>步幅</th><th>IoU</th></tr></thead><tbody>{rows}</tbody></table>
<p>融合前后各 20,580 字节，与 C 参考逐字节一致。</p></div></div></article>"""


def main():
    plan = load(ROOT/"plan.json")
    log = (BOARD/"uart.log").read_text()
    assert "sram+yolo tick PASS" in log
    cases = [decode_case(c, plan, log) for c in plan["cases"]]
    before, after = [statistics.mean(c["timings"][mode]["ms"] for c in cases) for mode in ("base", "ped")]
    digest = hashlib.sha256((ROOT/"ped.cmd.params").read_bytes()).hexdigest()
    result = dict(weights_sha256=digest, base_ms=before, fused_ms=after, cases=cases)
    (BOARD/"detections.json").write_text(json.dumps(result, indent=2)+"\n")
    print("means", before, after, "ms")
    for c in cases:
        print(c["name"], c["tp"], "matched of", len(c["targets"]), "GT,", len(c["detections"]), "proposals after NMS")
    header = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>行人检测 · Tang Nano 20K 板测</title><style>
*{box-sizing:border-box}body{margin:0;background:#eef3f6;font:16px/1.65 "Segoe UI","Microsoft Yahei",sans-serif;color:#173352}
main{max-width:1100px;padding:22px;margin:auto}header,article{border-radius:14px;padding:28px;margin:0 0 24px;background:white}
header{background:#133451;color:#e7f7ff}h1{font-size:clamp(24px,4vw,36px);line-height:1.35;margin:12px 0}
h2{margin:0 0 14px;font-size:22px}small{font-size:14px;color:#50728a;font-weight:500;margin-left:12px}
.grid{display:grid;grid-template-columns:1.7fr 1fr;gap:24px}svg{width:100%;border-radius:6px;max-height:590px;background:#152a40}
table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right}
th,td{padding:5px 8px;border-bottom:1px solid #d3e4ef}strong{font-size:18px}
.hit{color:#49f9af}.extra{color:#ffbd58}.gt{color:#72caff;stroke-dasharray:6 4}
a{color:#167894}label{margin-right:18px;cursor:pointer}input{accent-color:#4adea7}
body:has(#truth:not(:checked)) .gt,body:has(#pred:not(:checked)) .hit,body:has(#pred:not(:checked)) .extra{display:none}
@media(max-width:740px){.grid{display:block}header,article{padding:14px}main{padding:9px}small{display:block;margin:0}}
@media print{article{break-inside:avoid}*{print-color-adjust:exact}main{padding:0}article{margin:0;padding:16px}}
</style><main><header>TANG NANO 20K　 /　 GW2AR-18C　 /　 32 MAC　 /　 54 MHz
<h1>MobileNetV2 0.35 + YOLOv5 行人检测</h1>"""
    header += f"""<p>224 × 224 INT8　·　3 张真实照片　·　平均 {before:.3f} → {after:.3f} ms　·　仅计 NPU</p>
<label><input type="checkbox" id="pred" checked> 显示预测框</label>
<label><input type="checkbox" id="truth"> 显示标注框</label>
<span style="color:#49f9af">绿色匹配</span>　<span style="color:#ffbd58">橙色未匹配</span>　<span style="color:#72caff">蓝色标注</span></header>"""
    foot = """<p>仅从 FPGA 串口读回的 P3、P4、P5 解码。置信度门限 0.35，同类 NMS 0.45，按分数从高到低一对一匹配，IoU ≥ 0.5 计为匹配。IoU 列取尚未匹配的标注，匹配在网络输入坐标系进行。图中坐标已逆变换到原图。</p>
<p>照片及标注来自 <a href="https://www.cis.upenn.edu/~jshi/ped_html/">Penn-Fudan Pedestrian Database</a>，三张均未参与训练。硬件时间不含主机缩放、UART 传输或解码。</p></main></html>"""
    (BOARD/"report.html").write_text(header+"".join(map(render, cases))+foot, encoding="utf-8")


if __name__ == "__main__":
    main()
