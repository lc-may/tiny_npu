"""Map a private flatten + fully-connected edge to the fixed v2 DENSE3.

One row of K input codes becomes a 3x3 tile. Only the center output sees
exactly that tile. Stack independent tiles vertically and gather the center
pixels with MOVE. Every dot product, bias and requantization still runs once
for each retained output, with no partial sums passing through INT8.
"""

from math import prod

from ...v1 import abi as a
from ...v1.validation import require
from . import compiler as c


def _pad_rows(rows, width, pitch):
    """Copy full words and explicitly zero-fill the tail of every row.

    The MOVE outer increment is relative to the last word of a row. The
    corresponding extra FC weight columns are zero even for asymmetric x.
    """
    copies = []
    for offset in range(0, width, 320):
        n = min(width - offset, 320)
        copies.append(
            dict(
                rows=rows,
                width_words=n,
                src_outer=width - n + 1,
                dst_outer=pitch - n + 1,
                src_offset=offset,
                dst_offset=offset,
            )
        )
    tail = pitch - width
    if tail:
        copies.append(
            dict(
                rows=rows,
                width_words=tail,
                src_outer=width - tail + 1,
                dst_outer=pitch - tail + 1,
                dst_offset=width,
                zero=True,
            )
        )
    return copies


def lower_wide_fc(m, g, nodes, i, alias, emit, copy, temp, flags, skip, tensors):
    """Called after _reshape checks the original tensor, target and domain."""
    if i + 1 >= len(nodes) or nodes[i + 1][0] != "FULLY_CONNECTED":
        return False
    t = g.Tensors
    reshape, fc = nodes[i][1], nodes[i + 1][1]
    x, flat = reshape.Inputs(0), reshape.Outputs(0)
    dims = c.shape(t(flat))
    if len(dims) not in (2, 3, 4) or dims[0] != 1 or dims[-1] <= 1280:
        return False
    if fc.InputsLength() not in (2, 3) or fc.Inputs(0) != flat or fc.OutputsLength() != 1:
        return False
    require(
        all(g.Outputs(k) != flat for k in range(g.OutputsLength()))
        and all(flat not in op.InputsAsNumpy() for _, op in nodes[i + 2 :]),
        "Wide FC requires a private reshape",
    )
    y = fc.Outputs(0)
    oh, ow, out = c.hwc(t(y))
    rows, k = prod(dims[:-1]), dims[-1]
    require(
        fc.Inputs(1) >= 0
        and c.shape(t(fc.Inputs(1))) == (out, k)
        and oh * ow == rows
        and not t(y).IsVariable()
        and out <= 1280
        and k <= 9 * 1280
        and 3 * rows <= 224,
        "Unsupported wide FC geometry",
    )
    cfg = c.options(fc, c.FullyConnectedOptions) if fc.BuiltinOptions() else None
    require(not cfg or cfg.WeightsFormat() == 0, "Unsupported wide FC weight format")
    act = c.ACTS[cfg.FusedActivationFunction()] if cfg else "NONE"
    source = alias(x)
    h, w, cin = c.hwc(t(x))
    if source in tensors:
        # A preceding temporal convolution can already have folded adjacent
        # time samples into C, preserving the original linear byte order.
        _, cin, h, w = tensors[source]["shape"]
    ins = (h, w, a.align4(cin))
    require(prod(ins) == rows * k and k % 4 == 0, "Wide FC input contains interleaved channel padding")
    sx, zx = c.q(t(x))
    sy, zy = c.q(t(y))
    ci, co = a.align4((k + 8) // 9), a.align4(out)
    tile = (3 * rows, 3, ci)
    if 9 * ci != k:
        expanded = temp()
        copy(source, expanded, ins, tile, _pad_rows(rows, k // 4, 9 * ci // 4))
        source = expanded
    # FC weights retain their original single-rounding format. The fixed
    # 3x3 path supports K up to 9*1280; explicit windows have a smaller cap.
    rec = c._pack_weights(m, t, fc, 9 * ci, co, False, sx, sy, flags)
    result = temp()
    outs = (3 * rows, 3, co)
    emit(a.DENSE3, source, result, tile, outs, zx, zy, record=rec, act=act, sy=sy, pad=(1, 1, 1, 1))
    words = co // 4
    center = dict(rows=rows, width_words=words, src_offset=4 * words, src_outer=8 * words + 1, dst_outer=1)
    copy(result, y, outs, (oh, ow, co), [center])
    skip.add(i + 1)
    flags["wide_fc"] += 1
    return True
