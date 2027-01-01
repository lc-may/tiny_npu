"""Fold 2x2 input blocks into the four physical lanes for mono stride-2 Conv."""

import numpy as np

from ..abi import DENSE3, F_WINDOW


def mono_layout(h, w, pads):
    # Keep whole pairs of padding in the hardware and materialize the odd
    # pixel on each side. An unpaired final row/column is never sampled.
    top, bottom, left, right = (int(p) & 1 for p in pads)
    return dict(
        format="mono2x2",
        height=h,
        width=w,
        borders=[top, bottom, left, right],
        physical_shape=[(h + top + bottom) // 2, (w + left + right) // 2, 4],
    )


def pack_mono(image, layout, zero):
    """Map logical row-major INT8 bytes to [Y/2,X/2,dy,dx] in lane order."""
    h, w = layout["height"], layout["width"]
    top, bottom, left, right = layout["borders"]
    oh, ow, _ = layout["physical_shape"]
    x = np.frombuffer(image, dtype=np.int8).reshape(h, w)
    x = np.pad(x, ((top, bottom), (left, right)), constant_values=zero)[: 2 * oh, : 2 * ow]
    return x.reshape(oh, 2, ow, 2).transpose(0, 2, 1, 3).tobytes()


def mono_weights(weights):
    """Convert [OC,Kh,Kw,4] to [OC,Kh/2,Kw/2,dy*2+dx]."""
    co, kh, kw, _ = weights.shape
    if np.any(weights[..., 1:]):
        raise ValueError("mono2x2 requires zero weights in the unused input lanes")
    return weights[..., 0].reshape(co, kh // 2, 2, kw // 2, 2).transpose(0, 1, 3, 2, 4).reshape(co, -1)


def fold_mono_input(steps, tensors, input_name, outputs):
    """Change only the wire layout. Keep the original graph input for PTQ."""
    first = steps[0]
    shape = tensors[input_name]["shape"]
    win = first.get("window", {})
    if (
        len(shape) != 4
        or shape[1] != 1
        or first["code"] != DENSE3
        or not first["flags"] & F_WINDOW
        or first["stride"] != 2
        or win["sx"] != 2
        or win["dy"] != 1
        or win["dx"] != 1
        or win["kh"] % 2
        or win["kw"] % 2
        or input_name in outputs
        or sum(s[k] == input_name for s in steps for k in ("x", "rhs")) != 1
    ):
        return steps, tensors, None
    layout = mono_layout(*shape[2:], first["pads"])
    h, w, c = layout["physical_shape"]
    coeffs = first["weights"].reshape(first["cout"], win["kh"], win["kw"], 4)
    packed = dict(
        first,
        hin=h,
        win=w,
        stride=1,
        weights=mono_weights(coeffs),
        pads=tuple(p // 2 for p in first["pads"]),
        window=dict(win, kh=win["kh"] // 2, kw=win["kw"] // 2, sx=1),
    )
    wire = dict(tensors)
    wire[input_name] = dict(tensors[input_name], shape=(1, c, h, w))
    return [packed, *steps[1:]], wire, layout
