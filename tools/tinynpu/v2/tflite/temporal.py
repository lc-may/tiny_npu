"""Fold four adjacent time points into channels for long 1xK convolutions."""

import numpy as np

from ...v1 import abi as a
from ...v1.validation import require
from . import compiler as c


def _fold_record(record, cin, cout, spacing, taps, dilation, offset, left, width):
    """Preserve the time-major order within each group, including the FC input."""
    weights, quant = record
    # Unpack the OC4 rows, dropping only the *output* channel padding.
    raw = np.frombuffer(weights, "i1").reshape(-1, taps * cin, 4).transpose(0, 2, 1)
    raw = raw.reshape(-1, taps, cin)[:cout]
    folded = np.zeros((4, cout, width, 4, spacing), dtype="i1")
    for phase in range(4):
        for k in range(taps):
            # TFLite tap k of output 4*p+phase reads input
            # 4*(p+delta)+lane. divmod also handles negative offsets.
            delta, lane = divmod(phase + k * dilation - offset, 4)
            folded[phase, :, left + delta, lane, :cin] = raw[:, k, :]
    # Each phase retains its own copy of the original bias and Q31 scales.
    packed = folded.reshape(cout, 4, -1).transpose(0, 2, 1)
    return packed.tobytes(), quant[: cout * 12] * 4


def _compact_consumers(g, nodes, i, key):
    """An unaligned per-point channel count changes the physical tensor ABI."""
    if any(g.Outputs(j) == key for j in range(g.OutputsLength())):
        return False
    used = False
    for kind, op in nodes[i + 1 :]:
        for j in range(op.InputsLength()):
            if op.Inputs(j) != key:
                continue
            if j != 0 or kind not in ("SHAPE", "CONV_2D", "RESHAPE"):
                return False
            if kind == "RESHAPE":
                # The ordinary reshape pass still checks its static dimensions
                # and quantization. A contiguous row may not need tail lanes.
                dims = c.shape(g.Tensors(op.Outputs(0)))
                if not dims or dims[-1] % 4:
                    return False
            used |= kind != "SHAPE"
    return used


def lower_temporal(m, g, nodes, i, image, emit, aliases, const, folded, flags):
    """Lower one SAME Conv2D, recording its tightly packed output for the next."""
    kind, op = nodes[i]
    if kind != "CONV_2D":
        return False
    t = g.Tensors
    x, y = op.Inputs(0), op.Outputs(0)
    if x in aliases or (x != image and x not in folded):
        return False
    dims = c.shape(t(x))
    if len(dims) != 4 or dims[2] <= 224 or dims[2] % 4 or len(c.shape(t(y))) != 4:
        return False
    h, w, cin = c.hwc(t(x))
    oh, ow, cout = c.hwc(t(y))
    if (h, w) != (oh, ow) or h > 224 or w // 4 > 224:
        return False
    if op.InputsLength() not in (2, 3) or op.Inputs(1) < 0:
        return False
    kernel = c.shape(t(op.Inputs(1)))
    if len(kernel) != 4 or kernel[:2] != (cout, 1) or kernel[3] != cin or kernel[2] <= 0:
        return False
    cfg = c.options(op, c.Conv2DOptions)
    if cfg.Padding() != c.Padding.SAME or cfg.StrideH() != 1 or cfg.StrideW() != 1:
        return False
    taps, dilation = kernel[2], cfg.DilationWFactor()
    require(min(dilation, cfg.DilationHFactor()) >= 1, "Invalid temporal dilation")
    if cout % 4 and not _compact_consumers(g, nodes, i, y):
        return False

    # Only the external image has NHWC4 padding after each time point.
    # Subsequent convolutions store 4*cout lanes with no gaps.
    spacing = cin if x in folded else a.align4(cin)
    offset, end = c._pad_pair(w, taps, 1, dilation, True)
    left, right = (offset + 3) // 4, (end + 3) // 4
    width = left + 1 + right
    require(
        max(left, right) <= 7 and 4 * max(spacing, cout) <= 1280 and 4 * spacing * width <= 2044,
        "Folded temporal kernel exceeds DENSE3 limits",
    )
    sx, zx = c.q(t(x))
    sy, zy = c.q(t(y))
    record = c._pack_weights(m, t, op, cin, cout, False, sx, sy, flags)
    record = _fold_record(record, cin, cout, spacing, taps, dilation, offset, left, width)
    emit(
        a.DENSE3,
        x,
        y,
        (h, w // 4, spacing * 4),
        (h, w // 4, cout * 4),
        zx,
        zy,
        act=c.ACTS[cfg.FusedActivationFunction()],
        sy=sy,
        record=record,
        pad=(0, 0, left, right),
        window={"kh": 1, "kw": width, "sx": 1, "dx": 1, "dy": 1},
    )
    folded.add(y)
    flags["temporal_convs"] += 1
    return True
