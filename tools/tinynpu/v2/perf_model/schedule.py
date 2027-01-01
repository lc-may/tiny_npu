"""Enumerate spatial/OC tiles and select the fastest SRAM-feasible traversal."""

from dataclasses import dataclass
from functools import lru_cache

from .resources import Bus, Config, dot_demand, transfer
from .workload import Layer, align, ceildiv


def sizes(limit, unit):
    """Include powers of two and the tightest fit, with a masked last tile."""
    if limit < unit:
        return []
    vals = {limit // unit * unit}
    n = unit
    while n <= limit:
        vals.add(n)
        n *= 2
    return sorted(vals)


def command_cost(a):
    # Reserve two extra words for the proposed tile/traversal fields.
    return a.v20_cmd_B + (0 if a.vector else 8)


def frontend(cmd, cfg):
    # 16-word line fills, NEXT_WORD/ISSUE per word, CHECK and drain margin.
    lines, tail = divmod(cmd, 64)
    fetch = transfer(64)*lines + transfer(tail)
    return fetch.cycles(cfg.gap) + 2*(cmd//4) + 8


@dataclass(frozen=True)
class Tile:
    order: str
    pixels: int
    oc: int
    spatial_tiles: int
    oc_tiles: int
    x_copies: int
    w_copies: int
    x_reserved: int
    w_reserved: int
    retained: int


@lru_cache(maxsize=4096)
def footprints(a, oc, p, swizzle):
    """Return IFM bank reservation, padded halo traffic and stripe count."""
    if a.op in ("PW", "FC"):
        return align(p, 4) * align(a.ci), a.x_bytes, ceildiv(a.positions, p)
    rows = p // a.ow
    span = (a.kh-1) * a.dy + 1
    needed = min(a.ih, (rows-1)*a.sy + span)
    pitch = align(a.iw, 4 * (a.sx if swizzle else 1))
    buf = needed * pitch * (oc if a.dw else align(a.ci))
    read_rows = 0
    for y in range(0, a.oh, rows):
        first = max(0, y*a.sy - a.top)
        last = min(a.ih, (min(a.oh, y+rows)-1)*a.sy + span - a.top)
        read_rows += max(0, last - first)
    return buf, read_rows * a.iw * align(a.ci), ceildiv(a.oh, rows)


def tiles(a, cfg, local_in, local_out):
    """Only complete-K tiles: max K of 1280 fits OC4 in one 8 KiB bank pair."""
    storage = align(a.co)
    # Start each OC4 on the even K bank, retaining an unused 32-bit word
    # for odd K. No on-chip alignment filler is fetched from SDRAM.
    bpc = align(a.k, 2) + 12
    kept = align(a.positions)*storage if local_out else 0
    if local_in and align(a.positions)*align(a.ci) > cfg.act:
        return
    # Each output half must hold at least one 4-position micro-tile.
    for oc in sizes(min(storage, cfg.weights//bpc, cfg.output//8), 4):
        oc_tiles = ceildiv(storage, oc)
        # Keep the complete W+Q package when all groups fit, even if a
        # narrower OC slice is chosen to limit IFM demand for depthwise.
        resident_w = storage*bpc <= cfg.weights
        w_slot = (storage if resident_w else oc) * bpc
        w_copies = 2 if (cfg.prefetch and not resident_w and 2*w_slot <= cfg.weights) else 1
        if a.op in ("PW", "FC"):
            limit = min(align(a.positions), cfg.act // align(a.ci))
            positions = sizes(limit, 4)
            if cfg.prefetch:
                positions = sorted(set(positions + sizes(min(limit, cfg.act//(2*align(a.ci))), 4)))
            if local_in:
                positions = [align(a.positions)]
        else:
            positions = [h*a.ow for h in sizes(a.oh, 1)]
        for p in positions:
            x_slot, read, spatial = footprints(a, oc, p, cfg.swizzle)
            if x_slot + kept > cfg.act:
                continue
            x_copies = 2 if (cfg.prefetch and not local_in and
                             (spatial > 1 or (a.dw and oc_tiles > 1))
                             and 2*x_slot + kept <= cfg.act) else 1
            for order in ("act", "weight"):
                if cfg.order not in ("auto", order):
                    continue
                tile = Tile(order, min(p, a.positions), oc, spatial, oc_tiles,
                            x_copies, w_copies, x_copies*x_slot + kept, w_slot*w_copies, kept)
                # DW groups are independent. For a dense rotation, IFM is
                # reread for each W sweep unless it can stay in place.
                x_passes = oc_tiles if (order == "weight" and not a.dw and spatial > 1) else 1
                w_passes = spatial if (order == "act" and not resident_w) else 1
                yield tile, (0 if local_in else read*x_passes), storage*(a.k+12)*w_passes


@lru_cache(maxsize=16384)
def slices(offset, pixels, oc, pitch, write):
    """Issue a stripe in successive OC groups, including the final tail."""
    if oc == pitch:
        return transfer(pixels*pitch, write, page_offset=offset)
    cost = Bus()
    for start in range(0, pitch, oc):
        width = min(oc, pitch-start)
        cost += transfer(pixels*width, write, width, pitch, (offset+start) % 1024)
    return cost


@lru_cache(maxsize=16384)
def activation_traffic(a, p, oc):
    """Read each spatial stripe independently, including overlapping halos."""
    pitch = align(a.ci)
    total = Bus()
    if a.op in ("PW", "FC"):
        for start in range(0, a.positions, p):
            count = min(p, a.positions-start)
            total += transfer(count*pitch, page_offset=(a.x + start*pitch) % 1024)
        return total
    rows = p // a.ow
    span = (a.kh-1)*a.dy + 1
    for y in range(0, a.oh, rows):
        first = max(0, y*a.sy - a.top)
        end = min(a.ih, (min(a.oh, y+rows)-1)*a.sy + span - a.top)
        offset = (a.x + first*a.iw*pitch) % 1024
        total += slices(offset, max(0, end-first)*a.iw, oc if a.dw else pitch, pitch, False)
    return total


@lru_cache(maxsize=8192)
def parameter_traffic(a, oc):
    """Weight and quantization sections are separate arrays in P7."""
    cost = Bus()
    for first in range(0, align(a.co), oc):
        count = min(oc, align(a.co)-first)
        cost += transfer(count*a.k, page_offset=(a.weight+first*a.k) % 1024)
        cost += transfer(count*12, page_offset=(a.quant+first*12) % 1024)
    return cost


@lru_cache(maxsize=16384)
def output_traffic(base_offset, pixels, p, oc, pitch, half, write):
    """Do not merge across tile boundaries or through a ping-pong switch."""
    # A final short OC slice uses the same conservative stripe shape.
    capacity = (half//(4*oc))*4
    if capacity < 4:
        raise ValueError("One output micro-tile does not fit")
    cost = Bus()
    stripes = 0
    for start in range(0, pixels, p):
        end = min(start+p, pixels)
        for pos in range(start, end, capacity):
            count = min(end-pos, capacity)
            offset = (base_offset+pos*pitch) % 1024
            stripes += ceildiv(pitch, oc)
            cost += slices(offset, count, oc, pitch, write)
    return cost, stripes


def evaluate(a, cfg, tile, x, w, local_in, local_out, demand):
    dots, stalls, groups = demand
    dots_with_control = dots + stalls + groups  # 1 cycle/micro-tile for accumulator turnover
    post = ceildiv(a.y_bytes * (1 + 2*a.residual), cfg.post_lanes)
    y = 0 if local_out else a.y_bytes
    rhs = a.y_bytes * a.residual
    oc = tile.oc
    x_sweeps = tile.oc_tiles if (tile.order == "weight" and
                               not a.dw and tile.spatial_tiles > 1) else 1
    x_parts = tile.spatial_tiles*x_sweeps
    x_bus = Bus() if local_in else activation_traffic(a, tile.pixels, oc)*x_sweeps
    w_sweeps = w // ((a.k+12)*align(a.co))
    w_parts = w_sweeps*tile.oc_tiles
    w_bus = parameter_traffic(a, oc)*w_sweeps
    # The OFM ping-pong half holds up to 1024 B. Residual occupies the same
    # slot before postprocessing. Its input is consumed before writeback.
    args = a.positions, tile.pixels, oc, align(a.co), cfg.output//2
    out_bus, stripes = output_traffic(a.y % 1024, *args, True)
    if local_out:
        out_bus = Bus()
    rhs_bus = output_traffic(a.rhs % 1024, *args, False)[0] if rhs else Bus()
    dma = x_bus + w_bus + rhs_bus + out_bus
    if (x_bus.words*4, w_bus.words*4, rhs_bus.words*4, out_bus.words*4) != (x, w, rhs, y):
        raise ValueError(f"Traffic mismatch for {a.model}/{a.index} and {tile}")
    dma_cycles = dma.cycles(cfg.gap)
    # Unbuffered input and weights serialize with the MAC. Remaining port
    # service shares a single resource, including reads AND writes. The
    # overlap discount is limited by the shallower stream's average prologue.
    serial = Bus()
    rounds = stripes
    if tile.x_copies == 1:
        serial += x_bus
    else:
        rounds = min(rounds, x_parts * (tile.oc_tiles if a.dw else 1))
    if tile.w_copies == 1:
        serial += w_bus
    else:
        rounds = min(rounds, w_parts)
    mac_post = dots_with_control + post
    hidden_post = 0
    hidden_dma = 0
    if cfg.overlap:
        shared = min(dots_with_control, post)
        hidden_post = (shared - ceildiv(shared, groups)) // cfg.overlap_divisor
        shared = min(mac_post - hidden_post, dma_cycles - serial.cycles(cfg.gap))
        hidden_dma = (shared - ceildiv(shared, rounds)) // cfg.overlap_divisor
    # Fetch/predecode and drain. Each tile pays a launch and a drain budget.
    cmd = command_cost(a)
    setup = frontend(cmd, cfg) + 4*tile.spatial_tiles*tile.oc_tiles
    cycles = setup + dma_cycles + mac_post - hidden_dma - hidden_post
    floor = cmd//4 + max(dma.ticks, dots + stalls, post)
    return dict(order=tile.order, pixels=tile.pixels, oc=oc, tile_count=tile.spatial_tiles*tile.oc_tiles,
                x_slots=tile.x_copies, w_slots=tile.w_copies, local_in=int(local_in),
                local_out=int(local_out), reserved_act_B=tile.x_reserved,
                reserved_weight_B=tile.w_reserved, reserved_out_B=cfg.output, reserved_aux_B=cfg.control,
                x_B=x, wq_B=w, rhs_B=rhs, y_B=y, cmd_B=cmd, grants=dma.grants, dma_cycles=dma_cycles,
                dot_cycles=dots, bank_stalls=stalls, post_cycles=post, setup_cycles=setup,
                hidden_dma=hidden_dma, hidden_post=hidden_post, floor_cycles=floor, est_cycles=cycles)


def vector(a, cfg):
    cmd = command_cost(a)
    x = a.x_bytes * (3 if a.op == "SOFTMAX" else 1)
    rhs = a.x_bytes if a.op == "ADD" else 0
    table = 1024 if a.op == "SOFTMAX" else 0
    if a.op == "GAP":
        post = x // 4 + 8*a.co
    elif a.op == "ADD":
        post = ceildiv(2*x, cfg.post_lanes)
    else:
        post = a.ci * (3+32)  # 3 passes and restoring division
    # One int32 per GAP channel across four IFM banks. The GAP and vector
    # phases do not overlap a live DW -> PW pair.
    partial = align(a.co)*4 if a.op == "GAP" else 0
    if partial > cfg.act or table > cfg.weights:
        raise ValueError(f"Insufficient vector storage for {a.model}/{a.index}")
    dma = transfer(a.x_bytes, page_offset=a.x % 1024)*(3 if a.op == "SOFTMAX" else 1)
    dma += transfer(rhs, page_offset=a.rhs % 1024) + transfer(table, page_offset=a.weight % 1024)
    dma += transfer(a.y_bytes, True, page_offset=a.y % 1024)
    setup = frontend(cmd, cfg)
    # Vector stages are treated conservatively, without compute/IO overlap.
    return dict(order="vector", pixels=a.positions, oc=align(a.co), tile_count=1, x_slots=1,
                w_slots=int(bool(table)), local_in=0, local_out=0, reserved_act_B=partial,
                reserved_weight_B=table, reserved_out_B=cfg.output, reserved_aux_B=cfg.control,
                x_B=x, wq_B=table, rhs_B=rhs, y_B=a.y_bytes, cmd_B=cmd, grants=dma.grants,
                dma_cycles=dma.cycles(cfg.gap), dot_cycles=0, bank_stalls=0, post_cycles=post,
                setup_cycles=setup, hidden_dma=0, hidden_post=0,
                floor_cycles=cmd//4 + max(dma.ticks, post),
                est_cycles=setup + dma.cycles(cfg.gap) + post)


@lru_cache(maxsize=8192)
def choose(a: Layer, cfg: Config, local_in=False, local_out=False):
    if a.vector:
        return vector(a, cfg)
    demand = dot_demand(a, cfg)
    choices = (evaluate(a, cfg, tile, x, w, local_in, local_out, demand)
               for tile, x, w in tiles(a, cfg, local_in, local_out))
    return min(choices, key=lambda t: (t["est_cycles"], t["dma_cycles"],
               t["reserved_act_B"] + t["reserved_weight_B"]), default=None)


def standalone(layers, cfg):
    chosen = []
    for a in layers:
        best = choose(a, cfg)
        if best is None:
            raise ValueError(f"No complete-K tile fits {a.model}/{a.index}")
        chosen.append(best)
    return chosen


def single_use(layers, i):
    a, b = layers[i:i+2]
    if not (a.dw and b.op == "PW" and a.y == b.x and a.y != b.rhs and
            (a.oh, a.ow, a.co) == (b.ih, b.iw, b.ci)):
        return False
    # P7 streams have fixed, non-overlapping tensor slots, no views.
    for c in layers[i+2:]:
        if a.y in (c.x, c.rhs):
            return False
        if c.y == a.y:
            break
    return True


def schedule(layers, cfg=Config()):
    plans = standalone(layers, cfg)
    if cfg.retain:
        for i in range(len(layers)-1):
            if not single_use(layers, i):
                continue
            a = choose(layers[i], cfg, local_out=True)
            b = choose(layers[i+1], cfg, local_in=True)
            if a and b and (a["est_cycles"] + b["est_cycles"] <
                            plans[i]["est_cycles"] + plans[i+1]["est_cycles"]):
                plans[i:i+2] = [a, b]
    return plans
