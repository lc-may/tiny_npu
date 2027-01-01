"""Build the offline comparison from verified board CSVs and Gowin reports."""
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "evaluation/npu/reports"
REPORTS.mkdir(parents=True, exist_ok=True)


def hardware(variant):
    path = ROOT / "fpga" / variant / "impl/pnr"
    resources = next(path.glob("*.rpt.txt")).read_text(errors="replace")
    timing = next(path.glob("*_tr_content.html")).read_text(errors="replace")
    timing = " ".join(re.sub("<[^>]*>", " ", timing).split())
    def used(key):
        return re.search(r"(?m)^  "+key+r"\s+\|\s+([\d.]+/\d+)", resources)[1]
    def slack(kind):
        section = timing.split(kind+" Paths Table", 1)[1]
        return re.search(r"Data Delay 1 (-?[\d.]+) ", section)[1]
    fmax = re.search(r"CLKOUT.default_gen_clk 54.000\(MHz\) ([\d.]+)\(MHz\)", timing)[1]
    return dict(resources=[used(k) for k in ("Logic", "Register", "CLS", "DSP", "BSRAM")],
                setup=slack("Setup"), hold=slack("Hold"), mhz=fmax,
                sha=hashlib.sha256(next(path.glob("*.fs")).read_bytes()).hexdigest())


def dataset():
    data = []
    for step, title, variant, mode in [
            (1, "基线 · DENSE3", "silu", "ped"),
            (1, "01 · 融合 SiLU", "silu", "silu"),
            (2, "02 · 提前写回", "early", "silu"),
            (3, "03 · 窗口模式寄存", "route_reg", "silu")]:
        with (REPORTS / f"npu_step{step:02}.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["variant"] == variant and r["mode"] == mode]
        assert len(rows) == 12 and all(r["rc"] == "0" and r["status"] == "2" for r in rows)
        data.append(dict(title=title, step=step, hw=hardware(variant if mode=="silu" else "yolo32"),
                         rows=[[r["image"], int(r["trial"]), int(r["cycles"]), int(r["reads"]),
                                int(r["writes"]), int(r["index"])+1] for r in rows]))
    return data

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TinyNPU · 三步板测对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f5;color:#192f40;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1070px;margin:auto;padding:38px 20px}header{padding:8px 0 12px}h1{font-size:clamp(27px,4vw,40px);margin:4px 0}h2{font-size:20px;margin:0 0 10px}
small,p{color:#496272}p{margin:6px 0}.kicker{font-weight:700;letter-spacing:.09em;font-size:13px;color:#086459}
section{margin-top:16px;padding:22px;background:white;border:1px solid #d5dfdf;border-radius:12px}
.top,.line{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
select{border:1px solid #b1c3cb;border-radius:7px;padding:7px;background:white;color:inherit;font:inherit}
a{color:#00665f;text-underline-offset:3px}#headline{font-size:22px;font-weight:bold;color:#00665f;margin:12px 0 18px}
.bar{display:grid;grid-template-columns:155px 1fr 122px;gap:12px;align-items:center;margin:14px 0}.bar strong{text-align:right}
.track{background:#e8eff1;border-radius:3px}.fill{background:#36718d;height:17px;border-radius:3px}.bar:last-child .fill{background:#078172}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{text-align:right;padding:8px;border-bottom:1px solid #e4ebec}th{font-weight:600;color:#486373;font-size:13px}td:first-child,th:first-child{text-align:left;padding-left:0}tbody tr:last-child{color:#00665f}
footer{margin:18px 4px}.links{display:flex;gap:15px;flex-wrap:wrap}
@media(max-width:620px){section{padding:14px}main{padding:22px 10px}.bar{font-size:13px;gap:6px;grid-template-columns:119px 1fr 88px}#headline{font-size:18px}}
</style></head><body><p style="margin:12px auto;max-width:1000px;padding:0 16px;color:#555">历史评估记录，数据对应页面所列测试条件。<a href="../../../docs/npu/v1/npu_verification_zh.md">当前验证指南</a></p><main>
<header><div class="kicker">TANG NANO 20K　/　GW2AR-18C　/　2026-12-28</div>
<h1>TinyNPU 三步板测对照</h1>
<p>YOLOv5 + MobileNetV2 0.35　·　224 × 224 行人检测　·　32 路 INT8 MAC　·　NPU 54 MHz</p>
</header>
<section><div class="top"><h2>单张推理时间</h2><label>测试图片　<select id="photo"><option value="">全部三张</option></select></label></div>
<div id="headline"></div><div id="bars"></div>
<p id="note"></p><p>每图四轮，柱长从 0 ms 起算。计时包含取指、计算和 SDRAM 访问，排除预处理、UART、解码和 NMS。</p></section>
<section><h2>板上计数器</h2><div class="scroll"><table><thead><tr><th>版本</th><th>指令</th><th>平均周期</th><th>读 / 字</th><th>写 / 字</th><th>帧/秒</th><th>极差 / µs</th></tr></thead><tbody id="perf"></tbody></table></div>
<p>一个数据字为 4 字节。第 1 步少写、少读各 30,184 字。第 2 步在写回早期结果的同时量化后续通道。第 3 步检查时序裕量。</p>
</section>
<section><h2>布局布线后的整个 SoC</h2><div class="scroll"><table><thead><tr><th>版本</th><th>Logic</th><th>Register</th><th>CLS</th><th>DSP</th><th>BSRAM</th><th>Fmax / MHz</th><th>Setup / ns</th><th>Hold / ns</th></tr></thead><tbody id="hw"></tbody></table></div>
<p>资源栏列出已用量和总量。Fmax 来自 Gowin 同域时序分析。各版本均保留 PR1014 通用时钟布线警告。</p></section>
<section><h2>测试依据</h2><p>性能基线采用第 1 步位流运行原 128 条指令的 12 次实测，便于隔离融合效果。资源基线采用原 yolo32 位流。第 2、3 步比较完全相同的 99 条指令。每次回读三个尺度合计 20,580 字节，与 CPU 标量结果逐字节对照。</p>
<div id="refs"></div></section>
<footer class="links"><a href="yolo_ped.html">照片与检测框</a><a href="../../../docs/npu/v1/npu_design_zh.md">当前设计说明</a></footer>
</main>
<script>
const data=__DATA__, el=id=>document.getElementById(id);
const opt=el('photo'), fmt=(n,d=0)=>n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
for(const name of new Set(data[0].rows.map(r=>r[0])))opt.add(new Option(name,name));
function table(cells){return '<tr>'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>'}
function display(){
  const sets=data.map(s=>s.rows.filter(r=>!opt.value||r[0]===opt.value));
  const avg=sets.map(rows=>rows.reduce((sum,r)=>sum+r[2],0)/rows.length/54000);
  el('headline').textContent=fmt(avg[0],3)+' → '+fmt(avg[3],3)+' ms　耗时下降 '+fmt(100*(1-avg[3]/avg[0]),2)+'%';
  el('note').textContent='每组 '+sets[0].length+' 次实测，累计每张节省 '+fmt(avg[0]-avg[3],3)+' ms。';
  el('bars').innerHTML=data.map((s,i)=>'<div class="bar"><span>'+s.title+'</span><div class="track"><div class="fill" style="width:'+avg[i]/3.2+'%"></div></div><strong>'+fmt(avg[i],3)+' ms</strong></div>').join('');
  el('perf').innerHTML=data.map((s,i)=>{
    const group=sets[i], c=group.map(r=>r[2]), first=group[0];
    return table([s.title,first[5],fmt(avg[i]*54000,2),fmt(first[3]),fmt(first[4]),fmt(1000/avg[i],3),fmt((Math.max(...c)-Math.min(...c))/54,2)]);
  }).join('');
}
opt.onchange=display;display();
el('hw').innerHTML=data.map(s=>table([s.title,...s.hw.resources,s.hw.mhz,s.hw.setup,s.hw.hold])).join('');
el('refs').innerHTML=data.slice(1).map(s=>{
  const base='npu_step0'+s.step;
  return '<p class="links"><strong>'+s.title+'</strong><a href="'+base+'.csv">逐次 CSV</a><a href="'+base+'_uart.txt">串口日志</a></p>';
}).join('');
</script></body></html>"""


if __name__ == "__main__":
    output = REPORTS / "npu_steps.html"
    output.write_text(PAGE.replace("__DATA__", json.dumps(dataset(), ensure_ascii=False)), encoding="utf-8")
    print(output)
