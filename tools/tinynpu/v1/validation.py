"""Check lowered NPU descriptors and hybrid CPU stages before allocation.

Checks compare logical ONNX dimensions with physical channel padding and
enforce the quantization, window and fusion limits of TinyNPU v1.
"""

import math

import numpy as np

from . import abi
from .abi import (
    F_ADD,
    F_RELU,
    F_SILU,
    F_WINDOW,
    I32_MAX,
    SLOT_BYTES,
    WEIGHTED,
    align4,
    hwc,
    tensor_bytes,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _same_domain(a, b):
    return a["zero"] == b["zero"] and math.isclose(a["scale"], b["scale"], rel_tol=1e-12)


def scaled_bound(bound, mul, shift):
    # Same nearest / ties-away-from-zero magnitude arithmetic as the C oracle.
    return (int(bound) * int(mul) + ((1 << int(shift)) // 2)) >> int(shift)


def validate_quant(tensor, name):
    """Validate an activation tensor before its first use in the graph."""
    hwc(tensor)
    require(math.isfinite(tensor["scale"]) and tensor["scale"] > 0, f"{name}: invalid quantization scale")
    require(
        -128 <= tensor["zero"] <= 127 and int(tensor["zero"]) == tensor["zero"],
        f"{name}: invalid INT8 zero point",
    )


def _validate_npu_shape(step, x, y):
    """Account for logical tails in NHWC4, except the ABI's RGB and vector cases."""
    code = int(step["code"])
    h, w, ci = (int(step[k]) for k in ("hin", "win", "cin"))
    oh, ow, co = (int(step[k]) for k in ("hout", "wout", "cout"))
    s = int(step["stride"])

    xh, xw, xc = hwc(x)
    yh, yw, yc = hwc(y)
    wire_ci = align4(xc) if code not in (abi.CONV3, abi.SOFTMAX) else xc
    wire_co = align4(yc) if code not in (abi.FC, abi.SOFTMAX) else yc
    require(
        (xh, xw, wire_ci) == (h, w, ci) and (yh, yw, wire_co) == (oh, ow, co),
        "Descriptor dimensions disagree with tensor metadata",
    )
    require(
        1 <= h <= 224 and 1 <= w <= 224 and oh > 0 and ow > 0 and 1 <= ci <= 1280 and 1 <= co <= 1280,
        "Geometry exceeds RTL H/W/C limits",
    )
    require(
        tensor_bytes(x) <= SLOT_BYTES and tensor_bytes(y) <= SLOT_BYTES,
        "Tensor exceeds a main slot (1.25 MiB); spatial tiling is needed",
    )
    require(
        ci == 3 if code == abi.CONV3 else code == abi.SOFTMAX or ci % 4 == 0,
        "Input channels must form OC4 groups (except RGB CONV3 and Softmax)",
    )
    require(code in (abi.FC, abi.SOFTMAX) or co % 4 == 0, "Output channels must form OC4 groups")
    require(
        s == 1
        or (
            s == 2 and code in (abi.CONV3, abi.DW, abi.IM2COL3, abi.DENSE3, abi.MAXPOOL, abi.AVGPOOL, abi.DW5)
        ),
        "Unsupported stride for opcode",
    )


def _validate_fusion(step):
    """Match op_dispatch: convolution, optional residual, clip, then SiLU."""
    code = int(step["code"])
    flags = int(step["flags"])
    zm, zy = int(step["zm"]), int(step["zy"])
    window = bool(flags & F_WINDOW)
    add = bool(flags & F_ADD)
    require(window == ("window" in step), "Window flag and metadata disagree")
    require(not flags & ~(F_WINDOW | F_RELU | F_ADD | F_SILU), "Unsupported IR flags")
    require(not window or code in (abi.DW, abi.DENSE3), "Explicit window requires DW or DENSE3")
    post = (*abi.CONVOLUTIONS, abi.ADD, abi.FC, abi.MUL, abi.EW)
    require(not flags & F_RELU or code in post, "Fused clipping is unsupported for this opcode")
    require(not add or code in abi.CONVOLUTIONS, "Fused ADD requires a supported convolution")
    require(
        not flags & F_SILU or (code in post and (code not in WEIGHTED or add or zm == 0) and zy == 0),
        "Fused SiLU requires a supported operation in Q4.4",
    )


def _validate_operands(step, x, rhs, y):
    """Check zero points, side inputs and the accumulator bounds for residual ADD/SUB."""
    code = int(step["code"])
    flags = int(step["flags"])
    add = bool(flags & F_ADD)
    top = step["pads"][0]
    zx, zm, zr, zy = (int(step[k]) for k in ("zx", "zm", "zr", "zy"))
    lo, hi = step["clip"]
    lm, ls, rm, rs = map(int, step["scales"])
    require(
        all(-128 <= v <= 127 for v in (zx, zm, zr, zy, lo, hi)),
        "Zero points and clipping bounds must be signed INT8",
    )
    require(zx == x["zero"] and zy == y["zero"], "Descriptor quantization disagrees with tensor metadata")
    require(not flags & F_RELU or lo <= hi, "Invalid fused clipping interval")
    require(all(0 <= v <= 255 for v in step["pads"]), "Invalid padding bytes")
    require(
        0 <= lm < 1 << 32 and 0 <= rm < 1 << 32 and 0 <= ls < 1 << 32 and 0 <= rs < 1 << 32,
        "Invalid scale or auxiliary fields",
    )

    needs_rhs = code in (abi.ADD, abi.CONCAT, abi.MUL, abi.EW) or add
    require(needs_rhs == (rhs is not None), "Missing or superfluous RHS tensor")
    if rhs is not None:
        require(zr == rhs["zero"] and tensor_bytes(rhs) <= SLOT_BYTES, "Invalid RHS zero point or size")
    if code == abi.ADD or add or (code == abi.EW and (top & 7) < 2):
        if code != abi.EW:
            require(hwc(rhs) == hwc(y), "ADD RHS must match output shape")
        require(
            0 <= lm <= I32_MAX and 0 <= rm <= I32_MAX and ls <= 31 and rs <= 31,
            "ADD/SUB multipliers and shifts must fit positive INT31 and shift 0..31",
        )
        require(add or zx == zm, "Standalone ADD/SUB requires zx == zm")
        bound_l = scaled_bound(max(abs(-128 - zm), abs(127 - zm)), lm, ls)
        bound_r = scaled_bound(max(abs(-128 - zr), abs(127 - zr)), rm, rs)
        # tn_quant saturates each term to INT32. tn_post sign-extends both
        # terms to 34 bits before adding/subtracting them and the output zero.
        require(
            max(bound_l, bound_r) <= I32_MAX,
            "ADD/SUB operand may overflow INT32 during requantization",
        )


def _validate_ew(step, x, rhs, y):
    """EW stores the operation and H/W/C broadcast mask in D9."""
    top, bottom, left, right = step["pads"]
    zx, zr, zy = (int(step[k]) for k in ("zx", "zr", "zy"))
    lm, ls, rm, rs = map(int, step["scales"])
    mode = top & 7
    require(top < 64 and mode <= 4 and bottom == left == right == 0, "Invalid EW mode or reserved bits")
    expected = tuple(1 if top & (8 << i) else n for i, n in enumerate(hwc(x)))
    require(hwc(rhs) == expected, "EW broadcast flags disagree with RHS shape")
    if mode == abi.EW_MODES["Mul"]:
        require(
            lm <= I32_MAX and ls <= 31 and not rm and not rs,
            "Invalid EW MUL multiplier, shift or reserved scales",
        )
    elif mode in (abi.EW_MODES["Min"], abi.EW_MODES["Max"]):
        require(
            (lm, ls, rm, rs) == (1, 0, 0, 0) and zx == zr == zy and x["scale"] == rhs["scale"] == y["scale"],
            "EW MIN/MAX requires identical quantization and unit scaling",
        )


def _validate_spatial(step, x, rhs, y):
    """Check the window or padding encoding before checking the output geometry."""
    code = int(step["code"])
    window = bool(step["flags"] & F_WINDOW)
    lm, ls, rm, rs = map(int, step["scales"])
    top, bottom, left, right = step["pads"]
    h, w, ci = (int(step[k]) for k in ("hin", "win", "cin"))
    oh, ow, co = (int(step[k]) for k in ("hout", "wout", "cout"))
    s = int(step["stride"])

    if window:
        kh, kw, sx, dy, dx = (step["window"][k] for k in ("kh", "kw", "sx", "dy", "dx"))
        require(
            all(isinstance(v, (int, np.integer)) for v in (kh, kw, sx, dy, dx))
            and 1 <= kh <= 16
            and 1 <= kw <= 16
            and all(v in (1, 2) for v in (sx, dy, dx)),
            "kernel must be 1..16, stride and dilation 1..2",
        )
        eh, ew = (kh - 1) * dy + 1, (kw - 1) * dx + 1
        if code == abi.DW:
            require(
                kh <= 8 and kw <= 8 and (eh <= 8 or w <= 114),
                "DW kernel exceeds 8x8 or effective height >8 with input width >114",
            )
        else:
            require(kh * kw * ci <= 2044, "dense window requires Kh*Kw*Cin <= 2044")
        require(
            max(step["pads"]) <= 7 and max(top, bottom) < eh and max(left, right) < ew,
            "padding must be <=7 and smaller than the effective kernel on each axis",
        )
        require(
            oh <= 224
            and ow <= 224
            and oh == (h + top + bottom - eh) // s + 1
            and ow == (w + left + right - ew) // sx + 1,
            "Invalid window output geometry",
        )
    elif code in (abi.CONV3, abi.DW, abi.IM2COL3, abi.DENSE3, abi.DW5):
        radius = 2 if code == abi.DW5 else 1
        require(
            (top, bottom) == (radius, radius)
            or (s == 2 and h % 2 == 0 and (top, bottom) == (radius - 1, radius)),
            "Illegal fixed convolution padding on H",
        )
        require(
            (left, right) == (radius, radius)
            or (s == 2 and w % 2 == 0 and (left, right) == (radius - 1, radius)),
            "Illegal fixed convolution padding on W",
        )
    elif code == abi.MAX5:
        require((top, bottom, left, right) == (2, 2, 2, 2), "MAX5 requires pad 2")
    elif code == abi.EW:
        _validate_ew(step, x, rhs, y)
    elif code not in (abi.MAXPOOL, abi.AVGPOOL):
        require((top, bottom, left, right) == (0, 0, 0, 0), "Expected zero padding")

    if code in (abi.MAXPOOL, abi.AVGPOOL):
        kh, kw = (lm >> 8) & 255, lm & 255
        require(lm <= 0xFFFF and 1 <= kh <= 5 and 1 <= kw <= 5, "Pooling kernel must be 1..5 on both axes")
        require(
            top < kh and bottom < kh and left < kw and right < kw and max(top, bottom, left, right) <= 2,
            "Pooling padding exceeds hardware range",
        )
        require(
            oh == (h + top + bottom - kh) // s + 1
            and ow == (w + left + right - kw) // s + 1
            and oh <= 224
            and ow <= 224,
            "Pooling output shape mismatch",
        )
        require(ci == co, "Pooling channel count mismatch")
    elif code == abi.GAP:
        require(oh == 1 and ow == 1, "GAP output must be 1x1")
    elif code in (abi.UP2, abi.BILINEAR2):
        require(oh == 2 * h and ow == 2 * w, "Resize must double both axes")
        if code == abi.BILINEAR2:
            require(
                w * (ci // 4) <= 2047 and not any((lm, ls, rm, rs)),
                "BILINEAR2 needs a row of at most 2047 words and zero D12..D15",
            )
    elif not window:
        require(
            oh == (h + s - 1) // s and ow == (w + s - 1) // s, "Output must follow hardware SAME geometry"
        )


def _validate_op(step, x, rhs, y):
    """Check operation-specific channel, layout and quantization constraints."""
    code = int(step["code"])
    flags = int(step["flags"])
    add = bool(flags & F_ADD)
    xc, yc = hwc(x)[2], hwc(y)[2]
    h, w, ci = (int(step[k]) for k in ("hin", "win", "cin"))
    oh, ow, co = (int(step[k]) for k in ("hout", "wout", "cout"))
    zm, zy = int(step["zm"]), int(step["zy"])
    lo, hi = step["clip"]
    lm, ls, rm, rs = map(int, step["scales"])
    if code not in (abi.CONV3, abi.PW, abi.FC, abi.CONCAT, abi.SLICE, abi.IM2COL3, abi.DENSE3):
        require(ci == co and xc == yc, "Input and output channel counts must match")
    if code not in WEIGHTED and code not in (abi.ADD, abi.LUT, abi.MUL, abi.SOFTMAX, abi.EW):
        require(_same_domain(x, y), "This opcode requires identical input/output quantization")
    if code == abi.CLIP:
        # CLIP clamps input bytes directly. Only ADD/SUB use zm as the LHS zero point.
        require(lo <= hi, "CLIP requires an ordered interval")
    if code == abi.FC:
        require(h == w == 1, "FC input must be a 1x1 vector")
    if code == abi.CONCAT:
        require(
            ci == xc and co == yc and co > ci and hwc(rhs) == (h, w, co - ci) and _same_domain(x, rhs),
            "CONCAT requires equal spatial shapes and identical quantization",
        )
    if code == abi.SLICE:
        require(lm % 4 == 0 and lm + co <= xc, "SLICE channel offset or length is invalid")
    if code == abi.IM2COL3:
        require(co == ci * 9, "IM2COL3 requires 9x output channels")
    if code == abi.SILU or flags & F_SILU:
        require(y["zero"] == 0 and y["scale"] == 1 / 16, "SiLU output must use signed Q4.4")
        if code == abi.SILU:
            require(x["zero"] == 0 and x["scale"] == 1 / 16, "SiLU input must use signed Q4.4")
    if code == abi.LUT:
        require(lm == 0 or (lm == 16 and ci == 16), "Invalid LUT mode")
    if code == abi.MUL:
        require(
            lm <= I32_MAX and ls <= 31 and 0 <= rm <= 2 and rs == 0,
            "Invalid MUL multiplier, shift or RHS broadcast mode",
        )
        rhs_shape = {0: (h, w, xc), 1: (1, 1, xc), 2: (1, 1, 1)}[rm]
        require(hwc(rhs) == rhs_shape, f"Invalid broadcast RHS shape for mode {rm}")
    if code == abi.SOFTMAX:
        require(
            h == w == oh == ow == 1
            and zy == -128
            and y["scale"] == 1 / 256
            and (lm, ls, rm, rs) == (0, 0, 0, 0),
            "Invalid Softmax vector geometry or Q0.8 output parameters",
        )

    if code in WEIGHTED and not add:
        require(zm == zy, "Unfused weighted operation requires zm == zy")


def validate_step(step, tensors, *, hybrid=False):
    """Validate one TinyNPU v1 operation before address assignment and view folding."""
    code = int(step["code"])
    require(1 <= code < len(abi.OP_NAMES), f"Unknown opcode {code}")
    if hybrid:
        # sdk/bsp/tiny_npu_hybrid.c valid_npu() guards TNHY segments.
        # Unlike pure NPU UP2 and BILINEAR2, the plan reader limits output area.
        require(code <= abi.BILINEAR2, "TNHY does not support EW descriptors")
        require(
            not step["flags"] & (F_WINDOW | abi.F_VIEW), "TNHY requires fixed windows and compact tensors"
        )
        require(int(step["hout"]) * int(step["wout"]) <= 65535, "TNHY output exceeds 65535 pixels")
    x, y = tensors[step["x"]], tensors[step["y"]]
    rhs = tensors[step["rhs"]] if step["rhs"] is not None else None

    _validate_npu_shape(step, x, y)
    _validate_fusion(step)
    _validate_operands(step, x, rhs, y)
    _validate_spatial(step, x, rhs, y)
    _validate_op(step, x, rhs, y)


def validate_cpu_step(step, tensors):
    """Verify an explicitly requested CPU fallback and its separate opcode domain."""
    code = int(step["code"])
    require(1 <= code < len(abi.CPU_NAMES), f"Unknown CPU fallback opcode {code}")
    require(
        isinstance(step.get("cpu_op"), str)
        and step["cpu_op"]
        and isinstance(step.get("fallback_reason"), str)
        and step["fallback_reason"],
        "CPU fallback must identify its operation and reason",
    )
    x, y = tensors[step["x"]], tensors[step["y"]]
    rhs = tensors[step["rhs"]] if step["rhs"] is not None else None
    h, w, ci = (int(step[k]) for k in ("hin", "win", "cin"))
    oh, ow, co = (int(step[k]) for k in ("hout", "wout", "cout"))
    require(
        hwc(x) == (h, w, ci) and hwc(y) == (oh, ow, co), "CPU stage dimensions disagree with tensor metadata"
    )
    require(
        all(1 <= v <= 65535 for v in (h, w, ci, oh, ow, co)),
        "CPU stage dimensions must fit unsigned 16-bit fields",
    )
    require(
        tensor_bytes(x) <= SLOT_BYTES and tensor_bytes(y) <= SLOT_BYTES,
        "CPU stage tensor exceeds a main slot (1.25 MiB)",
    )
    require(
        step["stride"] == 1 and step["flags"] == 0,
        "CPU stage uses a bare opcode, stride and fusion flags must be neutral",
    )
    require(
        step["weights"] is None and step["qparams"] is None and step["table"] is None,
        "CPU stage cannot carry NPU constants",
    )
    top, bottom, left, right = map(int, step["pads"])
    require(all(0 <= v <= 255 for v in step["pads"]), "CPU stage padding exceeds uint8")
    zx, zm, zr, zy = (int(step[k]) for k in ("zx", "zm", "zr", "zy"))
    lo, hi = step["clip"]
    require(
        all(-128 <= v <= 127 for v in (zx, zm, zr, zy, lo, hi)),
        "CPU stage zero points and pad value must fit INT8",
    )
    require(zx == x["zero"] and zy == y["zero"], "CPU stage zero points disagree with tensor metadata")
    d12, d13, d14, d15 = map(int, step["scales"])
    require(all(0 <= v < 1 << 32 for v in (d12, d13, d14, d15)), "CPU stage auxiliary fields must fit uint32")

    if code == abi.CPU_SUB:
        require(
            rhs is not None and hwc(rhs) == hwc(x) == hwc(y),
            "CPU SUB requires two equal-shaped input/output tensors",
        )
        require(
            zr == rhs["zero"] and tensor_bytes(rhs) <= SLOT_BYTES, "CPU SUB RHS zero point or size is invalid"
        )
        require(
            d12 <= I32_MAX and d14 <= I32_MAX and d13 <= 31 and d15 <= 31,
            "CPU SUB multipliers and shifts exceed INT31 and shift 0..31",
        )
        bound_l = scaled_bound(max(abs(-128 - zx), abs(127 - zx)), d12, d13)
        bound_r = scaled_bound(max(abs(-128 - zr), abs(127 - zr)), d14, d15)
        require(bound_l + bound_r + abs(zy) <= I32_MAX, "CPU SUB may overflow signed INT32")
    else:
        require(rhs is None, "Only CPU SUB accepts an RHS tensor")
        require(_same_domain(x, y), "CPU operation requires identical input/output quantization")
    if code not in (abi.CPU_PAD, abi.CPU_MAXPOOL, abi.CPU_AVGPOOL, abi.CPU_IM2COL):
        require((top, bottom, left, right) == (0, 0, 0, 0), "Unexpected CPU stage padding")
    # The ONNX handler already checks logical rank. A 1x1 NCHW input can
    # alias an NC tensor. TNHY addresses both by the same H, W, C fields.
    if code in (abi.CPU_RESIZE_LINEAR, abi.CPU_RESIZE_NEAREST):
        require(ci == co, "CPU RESIZE requires unchanged channels")
        require(
            d12 <= 3 and d14 == d15 == 0 and (d13 == 0 if code == abi.CPU_RESIZE_LINEAR else d13 <= 3),
            "CPU RESIZE coordinate transform or nearest rounding mode is invalid",
        )
    elif code == abi.CPU_PAD:
        require(
            ci == co and oh == h + top + bottom and ow == w + left + right,
            "CPU PAD_CONSTANT accepts nonnegative spatial padding only",
        )
        require((d12, d13, d14, d15) == (0, 0, 0, 0), "Unexpected CPU PAD_CONSTANT auxiliary fields")
    elif code == abi.CPU_TRANSPOSE:
        perm = [(d12 >> (8 * i)) & 255 for i in range(4)]
        require(
            perm[0] == 0 and sorted(perm) == list(range(4)) and d13 == d14 == d15 == 0,
            "CPU TRANSPOSE requires a complete permutation with batch axis preserved",
        )
        source = (1, ci, h, w)
        require(
            (1, co, oh, ow) == tuple(source[i] for i in perm),
            "CPU TRANSPOSE output shape does not match the permutation",
        )
    elif code in (abi.CPU_MAXPOOL, abi.CPU_AVGPOOL):
        kh, kw = (d12 >> 8) & 255, d12 & 255
        sh, sw = (d13 >> 8) & 255, d13 & 255
        require(
            d12 <= 0xFFFF
            and d13 <= 0xFFFF
            and min(kh, kw, sh, sw) >= 1
            and d14 == 0
            and (d15 == 0 if code == abi.CPU_MAXPOOL else d15 <= 1),
            "CPU pooling kernel/stride or average include_pad flag is invalid",
        )
        require(
            top < kh and bottom < kh and left < kw and right < kw,
            "CPU pooling padding must be smaller than the corresponding kernel",
        )
        require(
            ci == co and oh == (h + top + bottom - kh) // sh + 1 and ow == (w + left + right - kw) // sw + 1,
            "CPU pooling output shape does not match floor window geometry",
        )
    elif code == abi.CPU_IM2COL:
        kh, kw = (d12 >> 8) & 255, d12 & 255
        sh, sw = (d13 >> 8) & 255, d13 & 255
        require(
            d12 <= 0xFFFF and d13 <= 0xFFFF and min(kh, kw, sh, sw) >= 1 and d14 == d15 == 0,
            "CPU IM2COL requires byte-sized kernel and stride",
        )
        require(
            co == kh * kw * ci
            and oh == (h + top + bottom - kh) // sh + 1
            and ow == (w + left + right - kw) // sw + 1,
            "CPU IM2COL shape does not match the packed window geometry",
        )


def validate_weights(step, k, logical_channels):
    """Check OC-major constants and reject accumulator overflow before packing."""
    co = step["cout"]
    weights = np.asarray(step["weights"])
    params = np.asarray(step["qparams"])
    require(
        weights.shape == (co, k)
        and np.issubdtype(weights.dtype, np.integer)
        and np.all(weights >= -128)
        and np.all(weights <= 127),
        f"Expected signed INT8 weights of shape {(co, k)}",
    )
    require(
        params.shape == (co, 3) and np.issubdtype(params.dtype, np.integer),
        f"Expected integer qparams of shape {(co, 3)}",
    )
    require(
        np.all(params[:, 0] >= -(1 << 31))
        and np.all(params[:, 0] <= I32_MAX)
        and np.all(params[:, 1] >= 0)
        and np.all(params[:, 1] <= I32_MAX)
        and np.all(params[:, 2] >= 0)
        and np.all(params[:, 2] <= 31),
        "Bias, multiplier or shift exceeds the descriptor field range",
    )
    bound = np.maximum(abs(-128 - step["zx"]), abs(127 - step["zx"])) * np.abs(weights.astype(np.int64)).sum(
        axis=1
    ) + np.abs(params[:, 0].astype(np.int64))
    require(np.all(bound <= I32_MAX), "MAC + bias may overflow signed INT32")
    require(
        all(
            scaled_bound(b, m, s) + abs(step["zm"]) <= I32_MAX
            for b, m, s in zip(bound, params[:, 1], params[:, 2])
        ),
        "Requantization may overflow the INT32 range before final output clipping",
    )
    if step["code"] in (abi.PW, abi.FC, abi.DENSE3) and logical_channels < step["cin"]:
        taps = weights.reshape(co, -1, step["cin"])
        require(not np.any(taps[:, :, logical_channels:]), "Nonzero weight on padded input lane")
    return weights, params
