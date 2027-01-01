"""Resource demands for the proposed 4-bank IFM and existing BL4 bus."""

from dataclasses import dataclass
from functools import lru_cache

from .workload import align, ceildiv


@dataclass(frozen=True)
class Config:
    act: int = 16384
    weights: int = 8192
    output: int = 2048
    control: int = 1024
    post_lanes: int = 1
    swizzle: bool = True
    overlap: bool = True
    overlap_divisor: int = 1
    prefetch: bool = True
    pair_rgb: bool = True
    retain: bool = True
    order: str = "auto"
    gap: int = 0

    def __post_init__(self):
        if self.act + self.weights + self.output + self.control > 27648:
            raise ValueError("P1 storage budget exceeded")
        if min(self.act, self.weights, self.output, self.control, self.post_lanes,
               self.overlap_divisor) < 1:
            raise ValueError("Invalid architecture")
        if self.order not in ("auto", "act", "weight") or self.gap < 0:
            raise ValueError("Invalid traversal or backpressure")


@dataclass(frozen=True)
class Bus:
    """Demand on the shared port, including row closure and tail beats."""
    words: int = 0
    grants: int = 0
    ticks: int = 0

    def __add__(self, other):
        return Bus(self.words + other.words, self.grants + other.grants,
                   self.ticks + other.ticks)

    def __mul__(self, n):
        return Bus(self.words * n, self.grants * n, self.ticks * n)

    def cycles(self, gap=0):
        # REF cmd + 4 REFRESH cycles, due once every 360 cycles.
        return ceildiv((self.ticks + self.grants * gap) * 360, 355)


@lru_cache(maxsize=65536)
def transfer(payload, write=False, width=0, pitch=0, page_offset=0):
    """Charge row breaks, burst gaps and arbitration for one DMA request.

    Input sizes and addresses are in bytes. Requests may cover one continuous
    slab or a stream of 32-bit words at constant pitch. Multiword NHWC4
    slices require a new request per pixel. Assumes queued writes are ready
    for chaining. Refresh and any optional arbitration stalls are separate.
    """
    if not payload:
        return Bus()
    width = width or payload
    pitch = pitch or width
    if (payload < 0 or payload % width or width % 4 or pitch % 4
            or pitch < width or page_offset % 4):
        raise ValueError("Unaligned traffic")
    n = payload // 4
    col = page_offset // 4 % 256
    if pitch == width:
        # Only the initial row may start mid-page. A command starting at
        # column 3 mod 4 triggers a GAP on a continued transfer (wrap && cmd).
        first = min(n, 256 - col)
        grants = ceildiv(first, 32) + ceildiv(n - first, 32)
        gaps = ceildiv(first-1, 32) if col % 4 == 3 else 0
    elif width == 4:
        stride = pitch // 4
        if stride >= 256:
            grants = n
        else:
            grants = 0
            remaining = n
            while remaining:
                run = min(remaining, 32, ceildiv(256-col, stride))
                grants += 1
                remaining -= run
                col = (col + run*stride) % 256
        gaps = n - grants
    else:
        cost = Bus()
        for i in range(payload//width):
            cost += transfer(width, write, page_offset=(page_offset + i*pitch) % 1024)
        return cost
    # IDLE -> ACT, TRANSFER, CLOSE_ROW (4/5), AHB active clear.
    return Bus(n, grants, n + gaps + grants * (7 if write else 6))


@lru_cache(maxsize=4096)
def bank_cost(ow, iw, sx, kw, dx, left, swizzle):
    """Horizontal read conflict model. Count one IFM word per position.

    Four 1R1W banks. A row is striped in groups of sx columns if swizzled.
    All input addresses remain distinct, so each bank's largest collision
    group is the service time. Padded samples require no read.
    """
    groups = ceildiv(ow, 4)
    extra = 0
    for first in range(0, ow, 4):
        for tap in range(kw):
            counts = [0]*4
            for ox in range(first, min(first+4, ow)):
                x = ox*sx + tap*dx - left
                if 0 <= x < iw:
                    counts[(x // (sx if swizzle else 1)) % 4] += 1
            extra += max(0, max(counts)-1)
    return groups*kw, extra


def dot_demand(a, cfg):
    """Cycles issuing MACs, IFM conflict stalls and 4x4 result group count."""
    oc_groups = ceildiv(a.co, 4)
    if a.vector:
        return 0, 0, 0
    if a.op in ("PW", "FC"):
        groups = ceildiv(a.positions, 4) * oc_groups
        return groups * ceildiv(a.k, 2), 0, groups
    _, extra = bank_cost(a.ow, a.iw, a.sx, a.kw, a.dx, a.left, cfg.swizzle)
    groups = a.oh * ceildiv(a.ow, 4) * oc_groups
    # RGB retains the unused byte from each RGBX fetch across a K pair.
    paired = not a.dw and (a.op != "RGB" or cfg.pair_rgb)
    dots = groups * (ceildiv(a.k, 2) if paired else a.k)
    # One fetch per tap per IC4. Padded rows are excluded.
    valid = sum(0 <= oy*a.sy + ky*a.dy - a.top < a.ih
                for oy in range(a.oh) for ky in range(a.kh))
    conflicts = extra * valid * oc_groups * (1 if a.dw else ceildiv(a.ci, 4))
    return dots, conflicts, groups


def bank_examples():
    """No software-generated probes or external model files are required."""
    for ow, iw, sx, kw, dx, left in [(7, 7, 1, 3, 1, 1), (7, 13, 2, 3, 1, 1),
                                      (9, 17, 2, 3, 2, 2), (5, 6, 1, 2, 1, 0)]:
        for swizzle in (False, True):
            issue, stall = bank_cost(ow, iw, sx, kw, dx, left, swizzle)
            yield dict(output_w=ow, input_w=iw, stride=sx, kernel_w=kw,
                       dilation=dx, pad_left=left, swizzle=int(swizzle),
                       issues=issue, bank_stalls=stall, padded_row_pixels=align(iw, 4*(sx if swizzle else 1)))
