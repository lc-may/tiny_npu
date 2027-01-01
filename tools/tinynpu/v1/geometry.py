"""Static ONNX dimensions and window geometry shared by lowering and rewrites."""

from onnx import helper

from .abi import SLOT_BYTES, align4, hwc


def logical_dims(shape, *, cpu=False):
    """Check static NC/NCHW shape and storage. The backend checks per-op limits."""
    height, width, channels = hwc({"shape": shape})
    if cpu:
        if max(height, width, channels) > 65535:
            raise ValueError(f"Shape {shape} exceeds CPU stage uint16 dimensions")
    elif channels > 1280 or height > 448 or width > 448:
        raise ValueError(f"Shape {shape} exceeds the TinyNPU dimension limits")
    # UP2/BILINEAR2 use a full-width output span, even above 65535 pixels.
    if height * width * align4(channels) > SLOT_BYTES:
        raise ValueError(f"Shape {shape} exceeds one tensor slot")
    return height, width, channels


def attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def pad_for_window(a, ih, iw, oh, ow, kh, kw, stride, stride_w=None):
    """Convert ONNX pad order into the descriptor's T,B,L,R order."""
    stride_w = stride if stride_w is None else stride_w
    auto = a.get("auto_pad", b"NOTSET")
    if auto in (b"SAME_UPPER", b"SAME_LOWER"):
        py = max(0, (oh - 1) * stride + kh - ih)
        px = max(0, (ow - 1) * stride_w + kw - iw)
        top = (py + (auto == b"SAME_LOWER")) // 2
        left = (px + (auto == b"SAME_LOWER")) // 2
        return top, py - top, left, px - left
    if auto not in (b"NOTSET", b"VALID", b""):
        raise ValueError(f"Unsupported auto_pad {auto}")
    pads = a.get("pads", [0, 0, 0, 0]) if auto != b"VALID" else [0] * 4
    if len(pads) != 4 or min(pads) < 0:
        raise ValueError(f"Illegal window pads {pads}")
    return int(pads[0]), int(pads[2]), int(pads[1]), int(pads[3])


def check_window(ih, iw, oh, ow, kh, kw, stride, pads, stride_w=None):
    stride_w = stride if stride_w is None else stride_w
    top, bottom, left, right = pads
    if (ih + top + bottom - kh) // stride + 1 != oh or (iw + left + right - kw) // stride_w + 1 != ow:
        raise ValueError("Window shape does not match ONNX floor output geometry")
