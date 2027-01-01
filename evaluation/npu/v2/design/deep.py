"""Offline design study. No package emission, RTL, quantization or board access."""
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from math import ceil

from tools.tinynpu.v2.perf_model.resources import Bus, Config, dot_demand, transfer
from tools.tinynpu.v2.perf_model.schedule import evaluate, frontend, tiles
from tools.tinynpu.v2.perf_model.workload import ARCHIVE, align, ceildiv, read_csv, replay
from .trace import HERE, REPORTS, save

CFG = Config(retain=False, pair_rgb=False)


@dataclass(frozen=True)
class Scenario:
    # DMA delay per grant, micro-tile turnover, scalar issue interval.
    gap: int = 0
    turn: int = 1
    ii: int = 1
    pipe: bool = True
    overlap: bool = True
    rgb_pair: bool = False


BASE = Scenario()
LOAD = Scenario(gap=4, turn=3)
TESTS = dict(base=BASE, pressure=LOAD, pressure_serial=replace(LOAD, pipe=False, overlap=False),
             no_dma_overlap=Scenario(overlap=False),
             no_post_overlap=Scenario(pipe=False), serial=Scenario(pipe=False, overlap=False),
             old_turn=Scenario(turn=6), slower_post=Scenario(ii=2),
             rgb_pair=Scenario(rgb_pair=True))


def shortlist(a):
    # P1 provides a cheap filter only. Keep both loop orders and low-traffic
    # alternatives. Final selection uses the ordered, finite-buffer cost.
    demand = dot_demand(a, CFG)
    assert demand[1] == 0
    options = []
    for t, x, w in tiles(a, CFG, False, False):
        extent = t.pixels if a.op in ("PW", "FC") else t.pixels//a.ow
        if extent > 4096 or t.oc > 256:
            continue
        r = evaluate(a, CFG, t, x, w, False, False, demand)
        options.append((t, r["est_cycles"], r["dma_cycles"]))
    keep = {}
    for order in ("act", "weight"):
        group = [r for r in options if r[0].order == order]
        for key in (1, 2):
            for t, _, _ in sorted(group, key=lambda r: r[key])[:4]:
                keep[t] = None
                keep[replace(t, order="weight" if order == "act" else "act")] = None
    return list(keep)


@lru_cache(maxsize=32768)
def stream(offset, pixels, width, pitch, write=False):
    return transfer(pixels*width, write, width, pitch, offset % 1024)


def ordered(a, t, planar=False):
    # One X index plus one W index per tile. Resident W is loaded in full
    # once. Depthwise X is distinct for each channel group.
    ci, co = align(a.ci), align(a.co)
    resident = co*(align(a.k, 2)+12) <= CFG.weights
    pos = range(0, a.positions, t.pixels)
    chan = range(0, co, t.oc)
    order = product(pos, chan) if t.order == "act" else ((p, c) for c, p in product(chan, pos))
    prev_x = prev_w = None
    for p, c in order:
        np, nc = min(t.pixels, a.positions-p), min(t.oc, co-c)
        x_key = (p, c if a.dw else 0)
        w_key = 0 if resident else c
        x = w = Bus()
        if x_key != prev_x:
            if a.op in ("PW", "FC"):
                x = stream((a.x+p*ci) % 1024, np, ci, ci)
            else:
                assert p % a.ow == np % a.ow == 0
                lo = max(0, p//a.ow*a.sy-a.top)
                hi = min(a.ih, ((p+np)//a.ow-1)*a.sy-a.top+(a.kh-1)*a.dy+1)
                start = a.x+lo*a.iw*ci+(c if a.dw else 0)
                if planar:
                    assert a.dw and nc == 4
                    x = stream((a.x+c*a.ih*a.iw+lo*a.iw*4) % 1024, (hi-lo)*a.iw, 4, 4)
                else:
                    x = stream(start % 1024, (hi-lo)*a.iw, nc if a.dw else ci, ci)
        if w_key != prev_w:
            width = co if resident else nc
            w = transfer(width*a.k, page_offset=(a.weight+w_key*a.k) % 1024)
            w += transfer(width*12, page_offset=(a.quant+w_key*12) % 1024)
        prev_x, prev_w = x_key, w_key
        yield x, w, p, np, c, nc


@lru_cache(maxsize=65536)
def stripes(a, n, width, offset, planar=False):
    # Split at full row boundaries or split a single row into horizontal
    # groups of 4. A 1 KiB half must hold every valid byte in the stripe.
    cap = CFG.output//2//width
    flat = a.op in ("PW", "FC")
    pos = 0
    parts = []
    while pos < n:
        if flat:
            count = min(n-pos, cap//4*4)
            groups = ceildiv(count, 4)
        elif cap >= a.ow:
            count = min(n-pos, cap//a.ow*a.ow)
            groups = count//a.ow*ceildiv(a.ow, 4)
        else:
            count = min(a.ow-pos % a.ow, cap//4*4)
            groups = ceildiv(count, 4)
        assert 0 < count and count*width <= CFG.output//2
        if planar:
            assert a.op == "PW" and not a.residual
            y = Bus()
            for j in range(0, width, 4):
                y += stream((offset+j*a.positions+pos*4) % 1024, count, 4, 4, True)
        else:
            y = stream((offset+pos*align(a.co)) % 1024, count, width, align(a.co), True)
        rhs = stream((a.rhs-a.y+offset+pos*align(a.co)) % 1024, count, width, align(a.co)) if a.residual else Bus()
        parts.append((groups*width//4, y, rhs))
        pos += count
    return parts


def can_roll(a, t):
    return (a.op == "PW" and a.k == 1152 and not a.residual and t.oc == 4 and
            t.order == "act" and t.pixels == 12 and t.x_copies == t.w_copies == 1)


def score(a, t, s, roll=False, planar=False):
    # ATOMIC MICRO-TILE = 4 pixels x OC4. Two snapshot credits. Fixed
    # stripe prologue / drain, no idealized cross-layer or cross-stripe DOT.
    single = a.dw or (a.op == "RGB" and not s.rgb_pair)
    d = (a.k if single else ceildiv(a.k, 2)) + s.turn
    q = (4 if a.op == "FC" else 16)*(1+2*a.residual)*s.ii
    if roll:
        assert can_roll(a, t)
    if planar:
        assert not roll and (a.op == "PW" or a.dw)
    plan = list(ordered(a, t, planar and a.dw))
    pending_y = Bus()
    tiles_n = stripes_n = mac_groups = qload = mac_post = dma = covered = grant = 0
    x_bytes = w_bytes = 0
    for i, (x, w, p, n, c, nc) in enumerate(plan):
        tiles_n += 1
        x_bytes += x.words*4
        w_bytes += w.words*4
        if roll and c:
            # The preceding OC4 made room for this weight packet. Split
            # before wrapping into the still-live slot, including page costs.
            prefix, suffix = refill(a, c)
            assert prefix.words+suffix.words == w.words
            w = prefix+suffix
            dma += x.cycles(s.gap)+prefix.cycles(s.gap)+suffix.cycles(s.gap)
        else:
            dma += x.cycles(s.gap)+w.cycles(s.gap)
        grant += x.grants+w.grants
        prefetch = 0
        if i+1 < len(plan) and s.overlap:
            xn, wn = plan[i+1][:2]
            if t.x_copies == 2:
                prefetch += xn.cycles(s.gap)
            if t.w_copies == 2:
                prefetch += wn.cycles(s.gap)
        planar_y = planar and a.op == "PW"
        address = a.y+(p*4+c*a.positions if planar_y else p*align(a.co)+c)
        for g, y, rhs in stripes(a, n, nc, address % 1024, planar_y):
            stripes_n += 1
            mac_groups += g
            # A W-bank read pair provides two of 12 words of Q per clock.
            # Charge 6+1 per OC4, including the reload at a stripe boundary.
            load = 7*(nc//4)
            qload += load
            work = g*(d+q) - ((g-1)*min(d, q) if s.pipe else 0)
            work += load+6+8
            mac_post += work
            dma += y.cycles(s.gap)+rhs.cycles(s.gap)
            grant += y.grants+rhs.grants
            # Drain the preceding Y half first. Residual stripes serialize
            # the drain and RHS fill before POST to avoid an extra RAM port.
            drain = pending_y.cycles(s.gap)
            if roll and s.overlap and c+nc < a.co:
                # Serialize Y in this mode. Load the prefix before the last
                # micro-tile. Its first 144 issues free 288 words. Keep two
                # more cycles for synchronous read alignment before reuse.
                prefix, suffix = refill(a, c+nc)
                covered += min(prefix.cycles(s.gap), (g-1)*(a.k//2))
                covered += min(suffix.cycles(s.gap), a.k//2-146)
            elif not roll and s.overlap and not a.residual:
                covered += min(work, drain)
                work = max(0, work-drain)
            if prefetch:
                # A partial read window can lose up to one strided grant.
                use = prefetch if prefetch <= work else max(0, work-76-s.gap)
                covered += use
                prefetch -= use
            pending_y = y
    # Each output stripe is charged once, including the final drain.
    assert covered <= dma and covered <= mac_post
    setup = frontend(a.v20_cmd_B+4, Config(gap=s.gap)) + 8*tiles_n + 4*stripes_n
    return dict(cycles=setup+mac_post+dma-covered, setup=setup, compute=mac_post,
                dma=dma, hidden=covered, grants=grant, qreload=qload, groups=mac_groups,
                tiles=tiles_n, stripes=stripes_n, x_B=x_bytes, wq_B=w_bytes,
                rhs_B=a.y_bytes*a.residual, y_B=a.y_bytes)


def refill(a, c):
    start = a.weight+c*a.k
    prefix = transfer(884*4, page_offset=start % 1024)
    suffix = transfer(268*4, page_offset=(start+884*4) % 1024)
    suffix += transfer(48, page_offset=(a.quant+c*12) % 1024)
    return prefix, suffix


def encode(a, t, roll):
    p = t.pixels if a.op in ("PW", "FC") else t.pixels//a.ow
    resident = align(a.co)*(align(a.k, 2)+12) <= CFG.weights
    assert 1 <= p <= 4096 and 1 <= t.oc//4 <= 64
    word = (0xA0000000 | ((p-1) << 12) | ((t.oc//4-1) << 6) |
            ((t.order == "weight") << 5) | ((t.x_copies == 2) << 4) |
            ((t.w_copies == 2) << 3) | (resident << 2) | int(roll))
    return f"0x{word:08X}"


def layout_probe(nets, rows):
    """Hold both tiles fixed. Compare writing directly in plane order."""
    result = []
    for model in ("mbv2", "lite0"):
        layers = nets[model]
        a, b = layers[3:5]
        assert a.y == b.x and a.y != b.rhs and a.y_bytes == b.x_bytes
        for later in layers[5:]:
            assert a.y not in (later.x, later.rhs)
            if a.y == later.y:
                break
        else:
            raise ValueError("Cannot prove the temporary is dead")
        for layer in (a, b):
            ref, = [r for r in rows if r["model"] == model and r["index"] == layer.index]
            t, = [t for t in shortlist(layer) if encode(layer, t, False) == ref["tile"]]
            for planar in (False, True):
                r = score(layer, t, LOAD, planar=planar)
                serial = score(layer, t, TESTS["pressure_serial"], planar=planar)
                assert all(r[k] == ref[k] for k in ("x_B", "wq_B", "rhs_B", "y_B"))
                budget = serial["cycles"]-(serial["cycles"]-r["cycles"])*65//100
                if not planar:
                    assert budget == ref["budget"]
                result.append(dict(model=model, index=layer.index, layout="C4HW4" if planar else "NHWC4",
                                   grants=r["grants"], dma=r["dma"], pressure=r["cycles"],
                                   serial=serial["cycles"], budget=budget))
    save("layout.csv", result)


def main():
    nets = replay(ARCHIVE/"workload.csv")
    refs = {r["model"]: r for r in read_csv(REPORTS/"v2_benchmark_summary.csv")}
    measured = {(r["model"], int(r["index"])): r for r in read_csv(HERE/"measured.csv")}
    rows, summary = [], []
    for model, layers in nets.items():
        total = defaultdict(int)
        for a in layers:
            dv = measured[model, a.index]
            row = dict(model=model, index=a.index, op=a.op, dv20=float(dv["ticks"]))
            if a.vector:
                row.update(tile="-", order="legacy")
                # Keep the audited vector/route path and its measured cost.
                # Pressure treats every vector data word as a separate grant.
                for k, s in TESTS.items():
                    row[k] = ceil(float(dv["ticks"])+s.gap*(float(dv["reads"])+float(dv["writes"])))
            else:
                choices = shortlist(a)
                def rank(t):
                    load = score(a, t, LOAD)
                    return (load["cycles"], score(a, t, BASE)["cycles"],
                            load["x_B"]+load["wq_B"], load["grants"])
                t = min(choices, key=rank)
                roll = can_roll(a, t)
                base = score(a, t, BASE, roll)
                row.update(tile=encode(a, t, roll), order=t.order, pixels=t.pixels, oc=t.oc,
                           x_slots=t.x_copies, w_slots=t.w_copies, act_B=t.x_reserved,
                           weight_B=8192 if roll else t.w_reserved)
                for k, s in TESTS.items():
                    row[k] = score(a, t, s, roll)["cycles"]
                row.update({k: v for k, v in base.items() if k != "cycles"})
                assert row["base"] <= min(row["no_dma_overlap"], row["no_post_overlap"], row["pressure"])
            row["pressure_no_roll"] = (score(a, t, LOAD)["cycles"] if not a.vector and roll
                                       else row["pressure"])
            margin = row["pressure_serial"]-row["pressure"]
            assert margin >= 0
            # A sensitivity envelope, not additional scheduler trials.
            row["half_gain"] = row["pressure_serial"]-margin//2
            row["budget"] = row["pressure_serial"]-margin*65//100
            rows.append(row)
            for k in (*TESTS, "pressure_no_roll", "half_gain", "budget"):
                total[k] += row[k]
        ref = refs[model]
        deep = int(ref["deep_cycles"])
        b = float(ref["board_cycles"])
        record = dict(model=model, board20=b, deep=deep, gap=round(b-deep, 3),
                      cut_pct=round(100*(1-deep/b), 3), **total,
                      base_ratio=round(total["base"]/deep, 5), pressure_ratio=round(total["pressure"]/deep, 5),
                      pressure_headroom=deep-total["pressure"], budget_ratio=round(total["budget"]/deep, 5),
                      headroom=deep-total["budget"],
                      required_gain_pct=round(100*max(0,total["pressure_serial"]-deep)/
                                              (total["pressure_serial"]-total["pressure"]), 3))
        print(record, flush=True)
        summary.append(record)
    save("tile_budget.csv", rows)
    save("deep_budget.csv", summary)
    layout_probe(nets, rows)


if __name__ == "__main__":
    main()
