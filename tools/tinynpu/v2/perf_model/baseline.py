"""Rebuild P6/P7 tensor DMA counts and issue bounds independently of v2."""

from .resources import transfer
from .workload import align, ceildiv


def valid_taps(out, size, step, kernel, dilation, before):
    return sum(0 <= n * step + k * dilation - before < size
               for n in range(out) for k in range(kernel))


def reference(layer):
    """Traffic in bytes, minimum issue cycles and a serialized stress scenario.

    One full OC4 can be reused across the entire spatial sweep on RGB and DW.
    P7 reloads each OC4 and 12 qparam words on each PW/DENSE input tile.
    Only the fixed, short-row DENSE path caches incoming rows.
    """
    a = layer
    write = a.y_bytes
    dot = post = 0
    launch = 23 + 1 + 12  # FETCH, CHECK, geometry/launch and final drain
    if a.op == "ADD":
        read = 2 * write
        post = 2 * write
        body = (write//4) * (8 + 7 + 3)  # JOIN, scale and pack, V/R/Y
    elif a.op == "GAP":
        read = a.x_bytes
        post = read // 4
        body = transfer(read, False, 4, a.ci if a.ci > 64 else 4).cycles() + 12*a.ci
    elif a.op == "SOFTMAX":
        read = 1024 + 3 * write
        post = a.ci * 3
        body = transfer(1024).cycles() + 3*(write//4)*7 + 35*a.ci
    else:
        spatial = a.dw or a.op == "RGB"
        if spatial:
            tiles = 1
            rows = a.ih
            if a.explicit:
                rows = min(rows, (a.oh - 1)*a.sy + (a.kh - 1)*a.dy + 1 - a.top)
            read = rows * a.iw * align(a.co)
            dot = a.oh * ceildiv(a.ow, 4) * (align(a.co)//4) * a.k
        else:
            tile = 4 * ((2048 if a.k > 4 else 1024) // (a.k // 4))
            tiles = ceildiv(a.positions, tile)
            if a.op == "DENSE" and (a.explicit or a.iw * a.ci > 512):
                h = valid_taps(a.oh, a.ih, a.sy, a.kh, a.dy, a.top)
                w = valid_taps(a.ow, a.iw, a.sx, a.kw, a.dx, a.left)
                read = h * w * a.ci
            else:
                read = a.x_bytes
            dot = ceildiv(a.positions, 4) * (align(a.co)//4) * ceildiv(a.k, 2)
        read += tiles * align(a.co) * (a.k + 12) + a.residual * write
        post = (1 + 2 * a.residual) * write
        groups = tiles * (align(a.co)//4)
        blocks = dot // (a.k if spatial else ceildiv(a.k, 2))
        x = read - groups*(a.k+12)*4 - a.residual*write
        if spatial:
            # PATCH request per row and OC4. PAD fills borders locally.
            lines = rows * groups
            fill = transfer(a.iw*4, False, 4, align(a.ci)).cycles()*lines
            fill += (a.ih + a.kh - 1)*groups*a.kw + (a.kh - 1)*a.iw*groups
        elif a.op == "DENSE":
            # One locally expanded word per clock on the short-row path.
            # The explicit KWS window uses individual requests for taps.
            fill = 7*(x//4) if a.explicit else transfer(x).cycles() + a.positions*(a.k//4)
        else:
            fill = transfer(x).cycles() + 6*ceildiv(a.positions, 4)
        weight = transfer(4*a.k).cycles()*groups
        if a.op in ("PW", "DENSE") and not a.residual:
            # Trigger at most two pixel groups before OC4 completion.
            weight -= (groups-tiles)*min(2, ceildiv(a.positions, 4))*(a.k//2)
        # Six controller cycles per micro-tile (ZERO, PRIME, PIPE1/2,
        # REDUCE, ADV). YREQ overlaps the last POST tags when possible.
        body = fill + weight + groups*(transfer(48).cycles()+1)
        body += dot + post + blocks*(6+7) + a.residual*(write//4)*8
    # The FIFO can hide writes only up to available issue time.
    nominal = launch + max(body, transfer(read).cycles()+transfer(write, True).cycles())

    # Descriptor FETCH and CHECK precede execution. With one shared port and
    # a single quantizer, none of these ideal resource demands can be avoided.
    lower = 17 + max((read + write)//4, dot, post)
    # Pressure reference only: one transfer/word, no computation overlap,
    # plus a per-element margin for division or a drained MAC micro-tile.
    stress = 23 + 7*(read//4) + 8*(write//4) + dot + post + (
        32 * write if a.op in ("SOFTMAX", "GAP") else 8 * ceildiv(write, 4))
    return dict(v1_read_B=read, v1_write_B=write, v1_floor=lower, v1_serial=stress,
                v1_est_cycles=nominal)


def verify(model, layers, baseline, board, summary):
    """All trials must agree in both directions, not just in the byte sum."""
    if len(layers) != int(summary["p7_ops"]) or len(board) != int(summary["trials"]):
        raise ValueError(f"{model} command or trial count mismatch")
    read = sum(row["v1_read_B"] for row in baseline)
    write = sum(row["v1_write_B"] for row in baseline)
    if read + write != int(summary["p7_dma_B"]):
        raise ValueError(f"{model} P7 DMA mismatch, calculated {read}+{write} B")
    for b in board:
        if (b["result"] != "PASS" or int(b["commands"]) != len(layers)
                or int(b["reads"]) * 4 != read or int(b["writes"]) * 4 != write
                or int(b["hz"]) != 54_000_000
                or any(a.cmd_sha256 != b["cmd_sha256"] for a in layers)):
            raise ValueError(f"Invalid trial {model}/{b['case']}/{b['trial']}")
    actual = sum(int(row["cycles"]) for row in board) / len(board)
    floor = sum(r["v1_floor"] for r in baseline)
    serial = sum(r["v1_serial"] for r in baseline)
    if abs(actual - float(summary["p7_cycles"])) > 0.0001 or actual < floor:
        raise ValueError(f"{model} inconsistent P7 cycle reference")
    nominal = sum(r["v1_est_cycles"] for r in baseline)
    return dict(v1_read_B=read, v1_write_B=write, v1_floor=floor, v1_serial=serial,
                v1_est_cycles=nominal, v1_cycle_error_pct=round(100*(nominal/actual-1), 3),
                p7_trials=len(board), p7_board_cycles=round(actual, 4),
                v1_dma_error_B=read+write-int(summary["p7_dma_B"]))
