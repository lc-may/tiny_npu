"""Allocate tensor slots and emit the TinyNPU v1 wire ABI."""
import math
import struct

import numpy as np


# sdk/include/tiny_npu_ops.h and rtl/npu/tn_geometry.sv
BASE = 0x30000000
A = 0x30390000
B = 0x304D0000
C = 0x30610000
PARAM2 = 0x30630000
LIST = 0x30750000
SCRATCH = 0x30760000
SLOT_BYTES = 0x140000
SCRATCH_BYTES = 0x10000
MAX_COMMANDS = 1024
I32_MAX = (1 << 31) - 1
F_RELU = 1 << 8
F_ADD = 1 << 9
F_SILU = 1 << 10
F_WINDOW = 1 << 12

OP_NAMES = ("", "CONV3", "PW", "DW", "ADD", "CLIP", "GAP", "FC", "UP2",
            "CONCAT", "SLICE", "MAX5", "IM2COL3", "SILU", "DENSE3",
            "MAXPOOL", "AVGPOOL", "DW5", "LUT", "MUL", "SOFTMAX", "BILINEAR2", "EW")
WEIGHTED = {1, 2, 3, 7, 14, 17}
# Hybrid runtime consumes an aligned header, stage records, and NPU descriptors.
# Each CPU stage uses the descriptor layout with a separate opcode namespace.
HYBRID_MAGIC = 0x59484E54
HYBRID_VERSION = 1
CPU_NAMES = ("", "RESIZE_LINEAR", "RESIZE_NEAREST", "PAD_CONSTANT", "SUB",
             "TRANSPOSE", "MAXPOOL", "AVGPOOL", "IM2COL")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _align4(channels):
    return (channels + 3) & ~3


def _hwc(tensor):
    shape = tuple(map(int, tensor["shape"]))
    _require(len(shape) in (2, 4) and shape[0] == 1 and min(shape) > 0,
             f"Expected a static batch-1 NC or NCHW tensor, got {shape}")
    if len(shape) == 2:
        return 1, 1, shape[1]
    return shape[2], shape[3], shape[1]


def _bytes(tensor):
    h, w, c = _hwc(tensor)
    return h * w * _align4(c)


def _same_domain(a, b):
    return a["zero"] == b["zero"] and math.isclose(a["scale"], b["scale"], rel_tol=1e-12)


def _scaled_bound(bound, mul, shift):
    # Same nearest / ties-away-from-zero magnitude arithmetic as the C oracle.
    return (int(bound) * int(mul) + ((1 << int(shift)) // 2)) >> int(shift)


def _validate_quant(tensor, name):
    _hwc(tensor)
    _require(math.isfinite(tensor["scale"]) and tensor["scale"] > 0,
             f"{name}: invalid quantization scale")
    _require(-128 <= tensor["zero"] <= 127 and int(tensor["zero"]) == tensor["zero"],
             f"{name}: invalid INT8 zero point")


def _window_word(step):
    """D11[31:16]. D0 retains the vertical stride."""
    if not step["flags"] & F_WINDOW:
        return 0
    w = step["window"]
    return ((w["kw"] - 1) | ((w["kh"] - 1) << 4) | ((w["sx"] - 1) << 8)
            | ((w["dx"] - 1) << 9) | ((w["dy"] - 1) << 10))


def _validate_step(step, tensors, *, p6=False, p7=False):
    p6 = p6 or p7
    code = int(step["code"])
    _require(1 <= code < len(OP_NAMES) and (code != 22 or p7), f"Unknown opcode {code}")
    x = tensors[step["x"]]
    y = tensors[step["y"]]
    rhs = tensors[step["rhs"]] if step["rhs"] is not None else None
    h, w, ci = (int(step[k]) for k in ("hin", "win", "cin"))
    oh, ow, co = (int(step[k]) for k in ("hout", "wout", "cout"))
    s = int(step["stride"])
    flags = int(step["flags"])
    top, bottom, left, right = step["pads"]
    zx, zm, zr, zy = (int(step[k]) for k in ("zx", "zm", "zr", "zy"))
    lo, hi = step["clip"]
    lm, ls, rm, rs = map(int, step["scales"])

    xh, xw, xc = _hwc(x)
    yh, yw, yc = _hwc(y)
    wire_ci = _align4(xc) if p7 and code not in (1, 20) else xc
    wire_co = _align4(yc) if p7 and code not in (7, 20) else yc
    _require((xh, xw, wire_ci) == (h, w, ci) and (yh, yw, wire_co) == (oh, ow, co),
             "Descriptor dimensions disagree with tensor metadata")
    _require(1 <= h <= 224 and 1 <= w <= 224 and 0 < oh * ow <= 65535
             and oh > 0 and ow > 0 and 1 <= ci <= 1280 and 1 <= co <= 1280,
             "Geometry exceeds RTL H/W/C or 16-bit output-pixel limit")
    _require(_bytes(x) <= SLOT_BYTES and _bytes(y) <= SLOT_BYTES,
             "Tensor exceeds a main slot (1.25 MiB); spatial tiling is needed")
    _require(ci == 3 if code == 1 else code == 20 or ci % 4 == 0,
             "Input channels must form OC4 groups (except RGB CONV3 and Softmax)")
    _require(code in (7, 20) or co % 4 == 0, "Output channels must form OC4 groups")
    _require(s == 1 or (s == 2 and code in (1, 3, 12, 14, 15, 16, 17)),
             "Unsupported stride for opcode")
    window = bool(flags & F_WINDOW)
    add = bool(flags & F_ADD)
    _require(window == ("window" in step), "Window flag and metadata disagree")
    if p6:
        _require(not flags & ~(F_WINDOW | F_RELU | F_ADD | F_SILU), "Unsupported P6 flags")
        _require(not window or code in (3, 14), "P6 window requires DW or DENSE3")
    else:
        _require(flags in (0, F_RELU, F_ADD, F_SILU), "Invalid/exclusive fusion flags")
    conv = (1, 2, 3, 14, 17)
    post = (*conv, 4, 7, 19, 22) if p6 else conv
    _require(not flags & F_RELU or code in post,
             "Fused clipping is unsupported for this opcode")
    _require(not add or code in (conv if p6 else (2,)), "Fused ADD requires a supported convolution")
    _require(not flags & F_SILU or (code in (post if p6 else (2, 3, 14, 17))
             and (code not in WEIGHTED or add or zm == 0) and zy == 0),
             "Fused SiLU requires a supported operation in Q4.4")
    _require(all(-128 <= v <= 127 for v in (zx, zm, zr, zy, lo, hi)),
             "Zero points and clipping bounds must be signed INT8")
    _require(zx == x["zero"] and zy == y["zero"],
             "Descriptor quantization disagrees with tensor metadata")
    _require(not flags & F_RELU or lo <= hi, "Invalid fused clipping interval")
    _require(all(0 <= v <= 255 for v in step["pads"]), "Invalid padding bytes")
    _require(0 <= lm < 1 << 32 and 0 <= rm < 1 << 32 and 0 <= ls < 1 << 32
             and 0 <= rs < 1 << 32, "Invalid scale or auxiliary fields")

    needs_rhs = code in (4, 9, 19, 22) or add
    _require(needs_rhs == (rhs is not None), "Missing or superfluous RHS tensor")
    if rhs is not None:
        _require(zr == rhs["zero"] and _bytes(rhs) <= SLOT_BYTES,
                 "Invalid RHS zero point or size")
    if code == 4 or add or (code == 22 and (top & 7) < 2):
        if code != 22:
            _require(_hwc(rhs) == (oh, ow, yc), "ADD RHS must match output shape")
        _require(0 <= lm <= I32_MAX and 0 <= rm <= I32_MAX and ls <= 31 and rs <= 31,
                 "ADD/SUB multipliers and shifts must fit positive INT31 and shift 0..31")
        _require(add or zx == zm, "Standalone ADD/SUB requires zx == zm")
        bound_l = _scaled_bound(max(abs(-128-zm), abs(127-zm)), lm, ls)
        bound_r = _scaled_bound(max(abs(-128-zr), abs(127-zr)), rm, rs)
        _require(bound_l + bound_r + abs(zy) <= I32_MAX,
                 "ADD/SUB may overflow the INT32 scalar reference")

    if window:
        kh, kw, sx, dy, dx = (step["window"][k] for k in ("kh", "kw", "sx", "dy", "dx"))
        _require(all(isinstance(v, (int, np.integer)) for v in (kh, kw, sx, dy, dx))
                 and 1 <= kh <= 16 and 1 <= kw <= 16 and all(v in (1, 2) for v in (sx, dy, dx)),
                 "P6 kernel must be 1..16, stride and dilation 1..2")
        eh, ew = (kh - 1) * dy + 1, (kw - 1) * dx + 1
        if code == 3:
            _require(kh <= 8 and kw <= 8 and (eh <= 8 or w <= 114),
                     "P6 DW kernel exceeds 8x8 or effective height >8 with input width >114")
        else:
            _require(kh * kw * ci <= 2044, "P6 dense window requires Kh*Kw*Cin <= 2044")
        _require(max(step["pads"]) <= 7 and max(top, bottom) < eh and max(left, right) < ew,
                 "P6 padding must be <=7 and smaller than the effective kernel on each axis")
        _require(oh <= 224 and ow <= 224 and oh == (h + top + bottom - eh) // s + 1
                 and ow == (w + left + right - ew) // sx + 1, "Invalid P6 window output geometry")
    elif code in (1, 3, 12, 14, 17):
        radius = 2 if code == 17 else 1
        _require((top, bottom) == (radius, radius)
                 or (s == 2 and h % 2 == 0 and (top, bottom) == (radius-1, radius)),
                 "Illegal fixed convolution padding on H")
        _require((left, right) == (radius, radius)
                 or (s == 2 and w % 2 == 0 and (left, right) == (radius-1, radius)),
                 "Illegal fixed convolution padding on W")
    elif code == 11:
        _require((top, bottom, left, right) == (2, 2, 2, 2), "MAX5 requires pad 2")
    elif code == 22:
        mode = top & 7
        _require(top < 64 and mode <= 4 and bottom == left == right == 0,
                 "Invalid EW mode or reserved bits")
        expected = tuple(1 if top & (8 << i) else n for i, n in enumerate((h, w, xc)))
        _require(_hwc(rhs) == expected, "EW broadcast flags disagree with RHS shape")
        if mode == 2:
            _require(lm <= I32_MAX and ls <= 31 and not rm and not rs,
                     "Invalid EW MUL multiplier, shift or reserved scales")
        elif mode in (3, 4):
            _require((lm, ls, rm, rs) == (1, 0, 0, 0) and zx == zr == zy
                     and x["scale"] == rhs["scale"] == y["scale"],
                     "EW MIN/MAX requires identical quantization and unit scaling")
    elif code not in (15, 16):
        _require((top, bottom, left, right) == (0, 0, 0, 0), "Expected zero padding")

    if code in (15, 16):
        kh, kw = (lm >> 8) & 255, lm & 255
        _require(lm <= 0xFFFF and 1 <= kh <= 5 and 1 <= kw <= 5,
                 "Pooling kernel must be 1..5 on both axes")
        _require(top < kh and bottom < kh and left < kw and right < kw
                 and max(top, bottom, left, right) <= 2,
                 "Pooling padding exceeds hardware range")
        _require(oh == (h + top + bottom - kh) // s + 1
                 and ow == (w + left + right - kw) // s + 1
                 and oh <= 224 and ow <= 224, "Pooling output shape mismatch")
        _require(ci == co, "Pooling channel count mismatch")
    elif code == 6:
        _require(oh == 1 and ow == 1, "GAP output must be 1x1")
    elif code in (8, 21):
        _require(oh == 2*h and ow == 2*w, "Resize must double both axes")
        if code == 21:
            _require(w * (ci // 4) <= 2047 and not any((lm, ls, rm, rs)),
                     "BILINEAR2 needs a row of at most 2047 words and zero D12..D15")
    elif not window:
        _require(oh == (h + s - 1) // s and ow == (w + s - 1) // s,
                 "Output must follow hardware SAME geometry")

    if code in (3, 4, 5, 6, 8, 11, 13, 15, 16, 17, 18, 19, 20, 21, 22):
        _require(ci == co and xc == yc, "Input and output channel counts must match")
    if code in (5, 6, 8, 9, 10, 11, 12, 13, 15, 16, 21):
        _require(_same_domain(x, y), "This opcode requires identical input/output quantization")
    if code == 5:
        _require(zm == zx and lo <= hi, "CLIP requires zm == zx and an ordered interval")
    if code == 7:
        _require(h == w == 1, "FC input must be a 1x1 vector")
    if code == 9:
        _require(ci == xc and co == yc and co > ci and _hwc(rhs) == (h, w, co-ci) and _same_domain(x, rhs),
                 "CONCAT requires equal spatial shapes and identical quantization")
    if code == 10:
        _require(lm % 4 == 0 and lm + co <= xc, "SLICE channel offset or length is invalid")
    if code == 12:
        _require(co == ci * 9, "IM2COL3 requires 9x output channels")
    if code == 13 or flags & F_SILU:
        _require(y["zero"] == 0 and y["scale"] == 1/16,
                 "SiLU output must use signed Q4.4")
        if code == 13:
            _require(x["zero"] == 0 and x["scale"] == 1/16, "SiLU input must use signed Q4.4")
    if code == 18:
        _require(lm == 0 or (lm == 16 and ci == 16), "Invalid LUT mode")
    if code == 19:
        _require(lm <= I32_MAX and ls <= 31 and 0 <= rm <= 2 and rs == 0,
                 "Invalid MUL multiplier, shift or RHS broadcast mode")
        rhs_shape = {0: (h, w, xc), 1: (1, 1, xc), 2: (1, 1, 1)}[rm]
        _require(_hwc(rhs) == rhs_shape, f"Invalid broadcast RHS shape for mode {rm}")
    if code == 20:
        _require(h == w == oh == ow == 1 and zy == -128 and y["scale"] == 1/256
                 and (lm, ls, rm, rs) == (0, 0, 0, 0),
                 "Invalid Softmax vector geometry or Q0.8 output parameters")

    if code in WEIGHTED and not add:
        _require(zm == zy, "Unfused weighted operation requires zm == zy")


def _validate_cpu_step(step, tensors):
    code = int(step["code"])
    _require(1 <= code < len(CPU_NAMES), f"Unknown CPU fallback opcode {code}")
    _require(isinstance(step.get("cpu_op"), str) and step["cpu_op"]
             and isinstance(step.get("fallback_reason"), str) and step["fallback_reason"],
             "CPU fallback must identify its operation and reason")
    x, y = tensors[step["x"]], tensors[step["y"]]
    rhs = tensors[step["rhs"]] if step["rhs"] is not None else None
    h, w, ci = (int(step[k]) for k in ("hin", "win", "cin"))
    oh, ow, co = (int(step[k]) for k in ("hout", "wout", "cout"))
    _require(_hwc(x) == (h, w, ci) and _hwc(y) == (oh, ow, co),
             "CPU stage dimensions disagree with tensor metadata")
    _require(all(1 <= v <= 65535 for v in (h, w, ci, oh, ow, co)),
             "CPU stage dimensions must fit unsigned 16-bit fields")
    _require(_bytes(x) <= SLOT_BYTES and _bytes(y) <= SLOT_BYTES,
             "CPU stage tensor exceeds a main slot (1.25 MiB)")
    _require(step["stride"] == 1 and step["flags"] == 0,
             "CPU stage uses a bare opcode, stride and fusion flags must be neutral")
    _require(step["weights"] is None and step["qparams"] is None and step["table"] is None,
             "CPU stage cannot carry NPU constants")
    top, bottom, left, right = map(int, step["pads"])
    _require(all(0 <= v <= 255 for v in step["pads"]), "CPU stage padding exceeds uint8")
    zx, zm, zr, zy = (int(step[k]) for k in ("zx", "zm", "zr", "zy"))
    lo, hi = step["clip"]
    _require(all(-128 <= v <= 127 for v in (zx, zm, zr, zy, lo, hi)),
             "CPU stage zero points and pad value must fit INT8")
    _require(zx == x["zero"] and zy == y["zero"],
             "CPU stage zero points disagree with tensor metadata")
    d12, d13, d14, d15 = map(int, step["scales"])
    _require(all(0 <= v < 1 << 32 for v in (d12, d13, d14, d15)),
             "CPU stage auxiliary fields must fit uint32")

    if code == 4:
        _require(rhs is not None and _hwc(rhs) == _hwc(x) == _hwc(y),
                 "CPU SUB requires two equal-shaped input/output tensors")
        _require(zr == rhs["zero"] and _bytes(rhs) <= SLOT_BYTES,
                 "CPU SUB RHS zero point or size is invalid")
        _require(d12 <= I32_MAX and d14 <= I32_MAX and d13 <= 31 and d15 <= 31,
                 "CPU SUB multipliers and shifts exceed INT31 and shift 0..31")
        bound_l = _scaled_bound(max(abs(-128-zx), abs(127-zx)), d12, d13)
        bound_r = _scaled_bound(max(abs(-128-zr), abs(127-zr)), d14, d15)
        _require(bound_l + bound_r + abs(zy) <= I32_MAX,
                 "CPU SUB may overflow signed INT32")
    else:
        _require(rhs is None, "Only CPU SUB accepts an RHS tensor")
        _require(_same_domain(x, y), "CPU operation requires identical input/output quantization")
    if code not in (3, 6, 7, 8):
        _require((top, bottom, left, right) == (0, 0, 0, 0),
                 "Unexpected CPU stage padding")
    if code in (1, 2):
        _require(len(x["shape"]) == len(y["shape"]) == 4 and ci == co,
                 "CPU RESIZE requires rank-4 NCHW and unchanged channels")
        _require(d12 <= 3 and d14 == d15 == 0
                 and (d13 == 0 if code == 1 else d13 <= 3),
                 "CPU RESIZE coordinate transform or nearest rounding mode is invalid")
    elif code == 3:
        _require(len(x["shape"]) == len(y["shape"]) == 4 and ci == co
                 and oh == h+top+bottom and ow == w+left+right,
                 "CPU PAD_CONSTANT accepts nonnegative spatial padding only")
        _require((d12, d13, d14, d15) == (0, 0, 0, 0),
                 "Unexpected CPU PAD_CONSTANT auxiliary fields")
    elif code == 5:
        perm = [(d12 >> (8*i)) & 255 for i in range(4)]
        _require(perm[0] == 0 and sorted(perm) == list(range(4))
                 and d13 == d14 == d15 == 0,
                 "CPU TRANSPOSE requires a complete permutation with batch axis preserved")
        _require(len(x["shape"]) == len(y["shape"]) == 4
                 and tuple(y["shape"]) == tuple(x["shape"][i] for i in perm),
                 "CPU TRANSPOSE output shape does not match the permutation")
    elif code in (6, 7):
        kh, kw = (d12 >> 8) & 255, d12 & 255
        sh, sw = (d13 >> 8) & 255, d13 & 255
        _require(d12 <= 0xFFFF and d13 <= 0xFFFF and min(kh, kw, sh, sw) >= 1
                 and d14 == 0 and (d15 == 0 if code == 6 else d15 <= 1),
                 "CPU pooling kernel/stride or average include_pad flag is invalid")
        _require(top < kh and bottom < kh and left < kw and right < kw,
                 "CPU pooling padding must be smaller than the corresponding kernel")
        _require(len(x["shape"]) == len(y["shape"]) == 4 and ci == co
                 and oh == (h+top+bottom-kh)//sh+1
                 and ow == (w+left+right-kw)//sw+1,
                 "CPU pooling output shape does not match floor window geometry")
    elif code == 8:
        kh, kw = (d12 >> 8) & 255, d12 & 255
        sh, sw = (d13 >> 8) & 255, d13 & 255
        _require(d12 <= 0xFFFF and d13 <= 0xFFFF and min(kh, kw, sh, sw) >= 1
                 and d14 == d15 == 0, "CPU IM2COL requires byte-sized kernel and stride")
        _require(co == kh*kw*ci and oh == (h+top+bottom-kh)//sh+1
                 and ow == (w+left+right-kw)//sw+1,
                 "CPU IM2COL shape does not match the packed window geometry")


def _constant_record(step):
    """Return weight bytes, quantization bytes (or one LUT record)."""
    code = int(step["code"])
    ci, co = step["cin"], step["cout"]
    if code in WEIGHTED:
        _require(step["weights"] is not None and step["qparams"] is not None
                 and step["table"] is None, "Weighted operator requires weights and qparams")
        k = {1: 27, 2: ci, 3: 9, 7: ci, 14: 9*ci, 17: 25}[code]
        if step["flags"] & F_WINDOW:
            k = step["window"]["kh"] * step["window"]["kw"] * (1 if code == 3 else ci)
        weights = np.asarray(step["weights"])
        params = np.asarray(step["qparams"])
        _require(weights.shape == (co, k) and np.issubdtype(weights.dtype, np.integer)
                 and np.all(weights >= -128) and np.all(weights <= 127),
                 f"Expected signed INT8 weights of shape {(co, k)}")
        _require(params.shape == (co, 3) and np.issubdtype(params.dtype, np.integer),
                 f"Expected integer qparams of shape {(co, 3)}")
        _require(np.all(params[:, 0] >= -(1 << 31)) and np.all(params[:, 0] <= I32_MAX)
                 and np.all(params[:, 1] >= 0) and np.all(params[:, 1] <= I32_MAX)
                 and np.all(params[:, 2] >= 0) and np.all(params[:, 2] <= 31),
                 "Bias, multiplier or shift exceeds the descriptor field range")
        bound = (np.maximum(abs(-128-step["zx"]), abs(127-step["zx"]))
                 * np.abs(weights.astype(np.int64)).sum(axis=1)
                 + np.abs(params[:, 0].astype(np.int64)))
        _require(np.all(bound <= I32_MAX), "MAC + bias may overflow signed INT32")
        _require(all(_scaled_bound(b, m, s) + abs(step["zm"]) <= I32_MAX
                     for b, m, s in zip(bound, params[:, 1], params[:, 2])),
                 "Requantization may overflow the scalar reference")
        padded_co = _align4(co)
        packed_weights = np.zeros((padded_co, k), dtype=np.int8)
        packed_weights[:co] = weights
        packed_params = np.zeros((padded_co, 3), dtype="<i4")
        packed_params[:co] = params
        # OC4 group, inner K, output lane. Bias/mul/shift records stay OC-major.
        return packed_weights.reshape(-1, 4, k).transpose(0, 2, 1).tobytes(), packed_params.tobytes()
    _require(step["weights"] is None and step["qparams"] is None,
             "Unexpected weights or quantization records")
    if code in (18, 20):
        _require(step["table"] is not None, "Lookup operation requires a table")
        data = bytes(step["table"])
        size = (4096 if step["scales"][0] == 16 else 256) if code == 18 else 1024
        _require(len(data) == size, f"Lookup table must contain exactly {size} bytes")
        if code == 20:
            values = np.frombuffer(data, dtype="<u4")
            _require(values[0] == 1 << 20 and np.all(values <= 1 << 20)
                     and np.all(values[1:] <= values[:-1]),
                     "Softmax requires a monotone Q20 exponential table")
        return data, b""
    _require(step["table"] is None, "Unexpected lookup table")
    return b"", b""


def _second_bank(steps, records):
    """Select complete weighted records for bank 2 if bank 1 would overflow.

    Tables stay in bank 1. Bitset subset sum minimizes moved words, and a
    reconstruction in command order makes the result deterministic.
    """
    sizes = [(len(weight) + len(quant)) // 4 for weight, quant in records]
    total = sum(sizes)
    cap1, cap2 = (A-BASE)//4, (LIST-PARAM2)//4
    deficit = total-cap1
    if deficit <= 0:
        return set()
    _require(deficit <= cap2, "Constants exceed the combined SDRAM parameter banks")
    candidates = [(i, size) for i, size in enumerate(sizes)
                  if steps[i].get("device", "npu") == "npu"
                  and steps[i]["code"] in WEIGHTED and size <= cap2]
    mask = (1 << (cap2+1)) - 1
    history = [1]
    for _, size in candidates:
        old = history[-1]
        history.append(old | ((old << size) & mask))
    choices = history[-1] >> deficit
    _require(choices != 0, "Cannot place complete weighted records in the two parameter banks")
    target = deficit + ((choices & -choices).bit_length()-1)
    moved = set()
    for position in range(len(candidates)-1, -1, -1):
        if history[position] & (1 << target):
            continue
        index, size = candidates[position]
        moved.add(index)
        target -= size
    _require(target == 0, "Internal constant placement reconstruction error")
    return moved


def _allocate(steps, tensors, input_name, output_names, use_second_bank):
    slots = {A: SLOT_BYTES, B: SLOT_BYTES, C: PARAM2-C if use_second_bank else SLOT_BYTES}
    slots.update({SCRATCH + SCRATCH_BYTES*i: SCRATCH_BYTES for i in range(10)})
    last_use = {}
    for i, step in enumerate(steps):
        for name in (step["x"], step["rhs"]):
            if name is not None:
                last_use[name] = i
    for name in output_names:
        last_use[name] = len(steps)

    _require(_bytes(tensors[input_name]) <= slots[A], "Input exceeds TN_A")
    live = {input_name: A}
    produced = {input_name}
    addresses = []
    for i, step in enumerate(steps):
        x, rhs, y = (step[k] for k in ("x", "rhs", "y"))
        _require(x in live and (rhs is None or rhs in live),
                 f"Command {i}: reads an address before its tensor is defined")
        _require(y not in produced, f"Command {i}: output tensor is not single assignment")
        size = _bytes(tensors[y])
        available = [addr for addr, capacity in slots.items() if capacity >= size
                     and addr not in live.values()]
        _require(available, f"Command {i} ({y}): no free slot for {size} bytes; "
                 "reduce tensor sizes or simultaneous live branches")
        dst = min(available, key=lambda addr: (slots[addr], addr))
        addresses.append((live[x], live[rhs] if rhs is not None else 0, dst))
        live[y] = dst
        produced.add(y)
        for name in {x, rhs, y} - {None}:
            if last_use.get(name, i) <= i:
                del live[name]
    _require(all(name in live for name in output_names), "Graph output tensor was never produced")
    return addresses, {name: live[name] for name in output_names}


def _compile_ir(steps, tensors, input_name, output_names, hybrid, *, p6=False, p7=False):
    _require(1 <= len(steps) <= MAX_COMMANDS, "Expected 1..1024 TinyNPU descriptors")
    _require(input_name in tensors and steps[0]["x"] == input_name,
             "First descriptor must consume the single graph input")
    _require(output_names and all(name in tensors for name in output_names),
             "Graph output metadata missing")
    for name, tensor in tensors.items():
        _validate_quant(tensor, name)
    records = []
    for i, step in enumerate(steps):
        try:
            device = step.get("device", "npu")
            if device == "npu":
                _validate_step(step, tensors, p6=p6, p7=p7)
                records.append(_constant_record(step))
                if p7 and step["code"] in (2, 7, 14):
                    xc = _hwc(tensors[step["x"]])[2]
                    if xc < step["cin"]:
                        taps = np.asarray(step["weights"]).reshape(step["cout"], -1, step["cin"])
                        _require(not np.any(taps[:, :, xc:]), "Nonzero weight on padded input lane")
            elif hybrid and device == "cpu":
                _validate_cpu_step(step, tensors)
                records.append((b"", b""))
            else:
                raise ValueError(f"Unsupported device {device!r} in this plan")
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Command {i} ({step.get('y', '?')}): {exc}") from exc

    moved = _second_bank(steps, records)
    addresses, output_addresses = _allocate(steps, tensors, input_name, output_names, bool(moved))
    params, params2, descriptors = bytearray(), bytearray(), bytearray()
    schedule = []
    stages = []
    stage_records = []
    npu_count = cpu_count = 0
    for i, (step, record, (src, rhs, dst)) in enumerate(zip(steps, records, addresses)):
        weight, quant = record
        wp = qp = 0
        if weight:
            base, bank = (PARAM2, params2) if i in moved else (BASE, params)
            wp = base + len(bank)
            # LUT and Softmax share D4 and D5, weighted ops store the
            # quantization records immediately after the weight bytes.
            qp = wp + (len(weight) if quant else 0)
            bank.extend(weight)
            bank.extend(quant)
        code = int(step["code"])
        is_cpu = step.get("device", "npu") == "cpu"
        # CPU opcodes are bare stage commands; NPU descriptors remain ABI v1.
        cmd = code if is_cpu else (1 << 24) | (int(step["stride"]) << 16) | int(step["flags"]) | code
        packed = struct.pack(
            "<6I6H4B6bH4I", cmd, src, rhs, dst, wp, qp,
            *(int(step[k]) for k in ("hin", "win", "cin", "cout", "hout", "wout")),
            *map(int, step["pads"]),
            *(int(step[k]) for k in ("zx", "zm", "zr", "zy")),
            *map(int, step["clip"]), _window_word(step), *map(int, step["scales"]))
        name = step["y"]
        tensor = tensors[name]
        entry = dict(index=i, code=code, op=CPU_NAMES[code] if is_cpu else OP_NAMES[code],
                     x=src, y=dst, rhs=rhs, weights=wp, qparams=qp,
                     input=step["x"], output=name, rhs_tensor=step["rhs"],
                     bytes=_bytes(tensor), shape=list(tensor["shape"]),
                     scale=float(tensor["scale"]), zero=int(tensor["zero"]))
        if is_cpu:
            cpu_count += 1
            # Each CPU operator gets exactly one stage in graph order.
            reason = step["fallback_reason"]
            stage = dict(index=len(stages), device="cpu", op=CPU_NAMES[code],
                         cpu_op=step["cpu_op"], fallback_reason=reason, step_indices=[i])
            stages.append(stage)
            stage_records.append(packed)
            entry.update(device="cpu", stage_index=stage["index"], stage_offset=0,
                         descriptor_index=None, fallback_reason=reason, cpu_op=step["cpu_op"])
        else:
            descriptors.extend(packed)
            if hybrid:
                # Adjacent NPU operators share a single tn_submit command.
                if not stages or stages[-1]["device"] != "npu":
                    stages.append(dict(index=len(stages), device="npu", first=npu_count,
                                       count=0, step_indices=[]))
                    stage_records.append(None)
                stage = stages[-1]
                entry.update(device="npu", stage_index=stage["index"], stage_offset=stage["count"],
                             descriptor_index=npu_count, fallback_reason=None)
                stage["count"] += 1
                stage["step_indices"].append(i)
            npu_count += 1
        schedule.append(entry)

    _require(len(params) <= A-BASE and len(params2) <= LIST-PARAM2,
             "Internal parameter bank overflow")
    _require(len(descriptors) == 64*npu_count and npu_count+cpu_count == len(steps),
             "Internal descriptor layout mismatch")
    outputs = []
    for name in output_names:
        info = tensors[name]
        outputs.append(dict(name=name, address=output_addresses[name], bytes=_bytes(info),
                            shape=list(info["shape"]), scale=float(info["scale"]),
                            zero=int(info["zero"])))
    input_info = tensors[input_name]
    package = dict(commands=bytes(descriptors), params=bytes(params), params2=bytes(params2),
                   schedule=schedule, input_address=A, input_bytes=_bytes(input_info),
                   outputs=outputs)
    if hybrid:
        for stage in stages:
            if stage["device"] == "npu":
                stage_records[stage["index"]] = struct.pack(
                    "<16I", 0, stage["first"], stage["count"], *([0]*13))
        desc_offset = 64*(1+len(stages))
        total_bytes = desc_offset+len(descriptors)
        _require(total_bytes <= SCRATCH-LIST,
                 f"Hybrid header, stages and NPU descriptors exceed 64 KiB ({total_bytes} bytes)")
        header = struct.pack("<16I", HYBRID_MAGIC, HYBRID_VERSION, len(stages),
                             npu_count, desc_offset, total_bytes, int(bool(params2)),
                             *([0]*9))
        package.update(commands=header+b"".join(stage_records)+bytes(descriptors),
                       hybrid=True, stages=stages, stage_count=len(stages),
                       npu_count=npu_count, cpu_count=cpu_count)
    else:
        _require(len(descriptors) <= SCRATCH-LIST, "Descriptor list exceeds 64 KiB")
    return package


def compile_ir(steps, tensors, input_name, output_names, *, p6=False, p7=False):
    """Emit a pure NPU v1 command stream with statically allocated slots.

    Each parameter bank stays contiguous in descriptor order for packed RTL tests.
    """
    return _compile_ir(steps, tensors, input_name, output_names, hybrid=False, p6=p6, p7=p7)


def compile_hybrid_ir(steps, tensors, input_name, output_names):
    """Emit a hybrid plan with CPU stages and maximal adjacent NPU segments.

    Address allocation and parameter banks are shared over the entire model.
    """
    return _compile_ir(steps, tensors, input_name, output_names, hybrid=True)
