"""Capacity and traffic study only. No SoC integration or hardware speed claim."""
import csv
import xml.etree.ElementTree as ET
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "evaluation/npu/reports"
REPORTS.mkdir(parents=True, exist_ok=True)
WORK = ROOT/"work/owlet_eval"


def memories(pages):
    tree = ET.parse(WORK/f"p{pages}/impl/gwsynthesis/stripe_memory_syn_rsc.xml")
    used = int(tree.getroot().get("T_Bsram").split("(")[0])
    assert used == 4+4*pages
    return used


def groups(model):
    with (REPORTS/"npu_dw_pw_layers.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == model and r["variant"] == "post_overlap"]
    for i, d in enumerate(rows):
        if d["op"] == "DW":
            p = rows[i+1]
            assert p["op"] == "PW" and p["layer"] == d["layer"].replace(".depthwise", ".project")
            assert d["cout"] == p["cin"] and d["hout"] == p["hin"]
            yield d, p


def local_write(pixels, service):
    # Keep the existing state machine. For 3/4 pixels YREQ starts after
    # eight issues, word j first visible at issue clock 11+4*j. For 1/2
    # pixels DRAIN already waited for all four lanes of the last word.
    t = 0
    for j in range(pixels):
        if pixels >= 3:
            t = max(t, 11+4*j-8)
        t += service
    return t


def estimate(d, p, kib, service=2, switch=224):
    h, w, c, o = map(int, (d["hin"], d["hout"], d["cin"], p["cout"]))
    assert h <= 112 and h in (w, 2*w) and c%4 == o%4 == 0
    s = h//w
    old_tiles = ceil(w*w/(4*(4096//c)))
    y = w*w*o
    skip = y if p["post"] == "ADD" else 0
    inter = w*w*c
    wp, wd = (c+12)*o, 21*c
    assert int(d["reads"])*4 == h*h*c+wd and int(d["writes"])*4 == inter
    assert int(p["reads"])*4 == inter+wp*old_tiles+skip and int(p["writes"])*4 == y
    orig = h*h*c+wd+2*inter+wp*old_tiles+skip+y
    mac = sum(int(r["mac"]) for r in (d,p))
    clocks = sum(float(r["board_cycles"]) for r in (d,p))
    # Bank = pixel modulo 4, word index = floor(pixel/4)*(C/4)+group.
    t = min(w, (4*(kib*256//c))//w)
    row = dict(model=d["model"], block=d["layer"].rsplit(".",1)[0], tile_KiB=kib,
               out_w=w, channels=c, stride=s, project_c=o, mac=mac, board_cycles=clocks,
               old_PW_tiles=old_tiles, stripe_h=t, baseline_B=orig, intermediate_B=inter,
               stripes=0, halo_B=0, param_delta_B=0, candidate_save_B=0,
               candidate_save_cycles=0, use_stripe=0)
    if not t:
        return row
    lengths = [min(t, w-y0) for y0 in range(0,w,t)]
    nt = len(lengths)
    assert all(ceil(n*w/4)*(c//4) <= kib*64 for n in lengths)
    # Check the actual input row intervals with one top padding row.
    rows = sum(min(h, (y0+n-1)*s+2)-max(0, y0*s-1)
               for y0,n in zip(range(0,w,t), lengths))
    assert rows == h+(nt-1)*(3-s)
    halo = (rows-h)*h*c
    weights = (nt-1)*wd+(nt-old_tiles)*wp
    saved = 2*inter-halo-weights
    # Scenarios, not measured cycles: replace DW output and PW input states,
    # scale halo/parameter traffic by the observed cycles of this same layer.
    local = (w//4*local_write(4,service)+local_write(w%4,service))*w*(c//4)
    extra = (rows-h)/h*int(d["sim_input"])+(nt-1)*int(d["sim_weights"])
    extra += (nt/old_tiles-1)*int(p["sim_weights"])
    extra += (nt-1)*(switch+c//4)+(nt-old_tiles)*(1+o//4)
    # Extra partially filled spatial groups cost at most one more group per strip.
    tail = sum(ceil(n*w/4) for n in lengths)-ceil(w*w/4)
    extra += tail*sum(int(p["sim_"+k]) for k in ("dot","post","skip","output","other"))/ceil(w*w/4)
    delta = int(d["sim_output"])+int(p["sim_input"])-local-extra
    row.update(stripes=nt, halo_B=halo, param_delta_B=weights, candidate_save_B=saved,
               candidate_save_cycles=round(delta,1), use_stripe=int(saved>0 and delta>0))
    return row


def save(name, data):
    with (REPORTS/("owlet_"+name+".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def run():
    full, summary = [], []
    for model in ("ped","full"):
        pairs = list(groups(model))
        assert len(pairs) == 17
        for pages in range(1,5):
            ram = memories(pages)
            kb = pages*8
            results = [estimate(d,p,kb) for d,p in pairs]
            slow = [estimate(d,p,kb,service=4,switch=448) for d,p in pairs]
            full.extend(results)
            old = sum(r["baseline_B"] for r in results)
            old_clk = sum(r["board_cycles"] for r in results)
            mac = sum(r["mac"] for r in results)
            active = [r for r in results if r["use_stripe"]]
            saved = sum(r["candidate_save_B"] for r in active)
            cycles = old_clk-sum(r["candidate_save_cycles"] for r in active)
            slow_cycles = old_clk-sum(s["candidate_save_cycles"] for r,s in zip(results, slow) if r["use_stripe"])
            util = lambda c: round(100*mac/(32*c), 3)
            row = dict(model=model, tile_KiB=kb, probe_BSRAM=ram, added_KiB=kb-8,
                       soc_BSRAM_est=29-8+ram, selected=len(active), old_B=old,
                       saved_B=saved, saved_pct=round(100*saved/old,2),
                       board_ms=round(old_clk/54000,3), board_util_pct=util(old_clk),
                       scenario_ms=round(cycles/54000,3), scenario_util_pct=util(cycles),
                       slower_ms=round(slow_cycles/54000,3), slower_util_pct=util(slow_cycles))
            summary.append(row)
            print(*row.values())
    save("stripes", full)
    save("capacity", summary)


if __name__ == "__main__":
    run()
