"""Lower ESP-DL quantized NHWC graphs to a pure TinyNPU v2 command stream."""

from dataclasses import dataclass
from math import gcd, prod

import numpy as np

from ...v1 import abi
from ..isa import encode
from . import activation, prelu, reduction, residual, views, weights
from .reader import Graph


class Unsupported(ValueError):
    """A graph property that cannot be represented by this backend."""


def require(test, message):
    if not test:
        raise Unsupported(message)


def scale(shift):
    require(-30 <= shift and shift != 32, f"unrepresentable right shift {shift}")
    # For |acc| <= 2**31, shifts >=33 always round to zero.
    return (0, 0) if shift > 32 else (1 << max(0, -shift), max(shift, 0))


def physical(shape):
    if len(shape) == 3:
        shape = (shape[0], 1, *shape[1:])
    if len(shape) == 2:
        shape = (shape[0], 1, 1, shape[-1])
    require(
        len(shape) == 4 and shape[0] == 1,
        f"expected static single NHWC image, got {shape}",
    )
    return (*shape[1:3], abi.align4(shape[3]))


@dataclass
class Step:
    op: int
    x: str
    y: str
    shape: tuple
    rhs: str | None = None
    stride: int = 1
    flags: int = 0
    pads: tuple = (0, 0, 0, 0)
    clip: tuple = (-128, 127)
    window: int = 0
    scales: tuple = (0, 0, 0, 0)
    w: int = 0
    q: int = 0
    view: tuple | None = None
    x_offset: int = 0
    table: int = 0

    def pack(self, addresses, shapes):
        h, w, ci = self.view or shapes[self.x]
        oh, ow, co = self.shape
        if self.op == abi.CONV3:
            ci = 3
        return abi.DESC_FIELDS.pack(
            abi.npu_header(self.op, self.stride, self.flags),
            addresses[self.x] + self.x_offset,
            self.table or addresses.get(self.rhs, 0),
            addresses[self.y],
            self.w,
            self.q,
            h,
            w,
            ci,
            co,
            oh,
            ow,
            *self.pads,
            0,
            0,
            0,
            0,
            *self.clip,
            self.window,
            *self.scales,
        )


@dataclass
class Program:
    cmd: bytes
    params: bytes
    heads: list
    steps: list
    input_shape: tuple
    folded: bool
    params2: bytes = b""
    target: str = "p4"

    def image(self, feed):
        if feed.dtype != np.int8 or feed.shape != self.input_shape:
            raise ValueError(f"expected INT8 {self.input_shape}")
        if self.folded:
            _, h, w, c = feed.shape
            return feed.reshape(h // 2, 2, w // 2, 2, c).transpose(0, 2, 1, 3, 4).tobytes()
        c = feed.shape[-1]
        return np.pad(feed.reshape(-1, c), ((0, 0), (0, abi.align4(c) - c))).tobytes()


class Compiler:
    def __init__(self, g, target):
        self.g = g
        self.target = target
        require(len(g.inputs) == 1, f"expected one model input, got {len(g.inputs)}")
        self.src = g.inputs[0]
        self.folded = False
        self.shapes = {self.src: physical(g.shapes[self.src])}
        self.alias = {}
        self.steps = []
        self.parts = {}
        self.heads = {name: dict(name=name) for name in g.outputs}
        self.params = bytearray()
        self.serial = 0

    def tmp(self):
        self.serial += 1
        name = f"__tn2_{self.serial}"
        require(name not in self.g.shapes, "reserved internal tensor name")
        return name

    def exp(self, t):
        ex = self.g.exponents.get(t, ())
        require(
            len(ex) == 1 and -63 <= ex[0] <= 63,
            f"expected a single activation exponent for {t}",
        )
        return ex[0]

    def emit(self, op, x, y, shape=None, **kw):
        shape = shape or physical(self.g.shapes[y])
        if kw.get("view"):
            require(prod(kw["view"]) == prod(self.shapes[x]), "view changes input byte count")
        require(y not in self.shapes, f"tensor {y} has multiple producers")
        require(
            min(shape) > 0 and max(shape[:2]) <= 224 and shape[2] <= 1280,
            f"activation {shape} exceeds 224x224x1280",
        )
        self.steps.append(Step(op, x, y, shape, **kw))
        self.shapes[y] = shape

    def lut(self, x, y, table):
        addr = abi.BASE + len(self.params)
        self.params.extend(np.asarray(table, dtype=np.int8).reshape(256).tobytes())
        self.emit(abi.LUT, x, y, w=addr, q=addr)

    def requant(self, x, y, d):
        values = np.arange(256, dtype=np.uint8).view(np.int8).astype(float) * 2.0 ** (-d)
        rounded = np.floor(values + 0.5) if self.target == "s3" else np.rint(values)
        self.lut(x, y, rounded.clip(-128, 127))

    def mac_scale(self, shift):
        # Q31 high multiplication rounds toward +infinity at an exact tie.
        # Zero post-shift avoids a second rounding. This matches ESP32-S3.
        if self.target == "s3" and 1 <= shift <= 31:
            return 1 << (31 - shift), 32
        return scale(shift)

    def mac(
        self,
        x,
        y,
        kernel,
        bias,
        shifts,
        *,
        dw=False,
        fc=False,
        strides=(1, 1),
        dilation=(1, 1),
        pads=(0, 0, 0, 0),
        relu=False,
        view=None,
        shape=None,
        ratio=None,
    ):
        h, w, ci = view or self.shapes[x]
        co, kh, kw, kc = kernel.shape
        sy, sx = strides
        dy, dx = dilation
        t, left, b, r = pads
        out = shape or physical(self.g.shapes[y])
        require(
            out[2] == abi.align4(co) and (not dw or ci == out[2]),
            "invalid output channels",
        )
        require(
            all(v in (1, 2) for v in (sx, sy, dx, dy)),
            f"strides={strides}, dilations={dilation}",
        )
        require(
            out[:2]
            == (
                (h + t + b - (kh - 1) * dy - 1) // sy + 1,
                (w + left + r - (kw - 1) * dx - 1) // sx + 1,
            ),
            "output geometry",
        )
        flags = abi.F_RELU if relu else 0
        window = 0
        same = (
            sy == sx
            and dy == dx == 1
            and kh == kw
            and b == r == kh // 2
            and (t == b or (sy == 2 and h % 2 == 0 and t == b - 1))
            and (left == r or (sx == 2 and w % 2 == 0 and left == r - 1))
        )
        if fc:
            op = abi.FC
        elif not dw and kh == kw == sy == sx == 1 and not any(pads):
            op = abi.PW
        elif same and kh == 3:
            op = abi.DW if dw else abi.CONV3 if kc == 3 else abi.DENSE3
        elif same and kh == 5 and dw:
            op = abi.DW5
        else:
            op = abi.DW if dw else abi.DENSE3
            require(
                max(kh, kw) <= (8 if dw else 16) and max(pads) <= 7 and (dw or kh * kw * ci <= 2044),
                f"unsupported {'DW' if dw else 'dense'} window {kh}x{kw}x{ci}",
            )
            flags |= abi.F_WINDOW
            window = (kw - 1) | ((kh - 1) << 4) | ((sx - 1) << 8) | ((dx - 1) << 9) | ((dy - 1) << 10)
        ki = 1 if dw else 3 if op == abi.CONV3 else ci
        require(0 <= ki - kc <= 3 and (not dw or kc == 1), "invalid filter input depth")
        bound = np.abs(kernel.astype(np.int64)).reshape(co, -1).sum(axis=1) * 128
        bias = np.broadcast_to(bias, (co,)).astype(np.int64)
        zeros = (bias + bound <= 0) & relu
        require(
            np.all(zeros | ((bias - bound >= -(2**31)) & (bias + bound < 2**31))),
            "possible INT32 overflow",
        )
        params = np.zeros((out[2], 3), dtype="<i4")
        params[:co, 0] = bias
        params[:co, 1:] = ratio or [self.mac_scale(int(d)) for d in np.broadcast_to(shifts, (co,))]
        # A provably dead ReLU channel may otherwise wrap an INT32_MIN bias.
        params[:co][zeros] = 0
        mat = np.pad(kernel, ((0, out[2] - co), (0, 0), (0, 0), (0, ki - kc)))
        wa = abi.BASE + len(self.params)
        self.params.extend(mat.reshape(-1, 4, kh * kw * ki).transpose(0, 2, 1).tobytes())
        qa = abi.BASE + len(self.params)
        self.params.extend(params.tobytes())
        self.emit(
            op,
            x,
            y,
            out,
            stride=sy,
            flags=flags,
            pads=(t, b, left, r),
            window=window,
            clip=(0, 127) if relu else (-128, 127),
            w=wa,
            q=qa,
            view=view,
        )

    def linear(self, n, x, y, d):
        a = n.attrs
        activation = a.get("activation", "Linear")
        require(activation in ("Linear", "Relu"), f"activation {activation}")
        shifts = d - np.array(self.g.exponents[n.inputs[1]], dtype=np.int64)
        relu = activation == "Relu"
        h, w, ci = self.shapes[x]
        if n.op == "Gemm":
            k, bias = weights.gemm(self.g, n)
            if (h, w) == (1, 1):
                self.mac(x, y, k[:, None, None, :], bias, shifts, fc=True, relu=relu)
            else:
                self.spatial_fc(x, y, k, bias, shifts, relu)
            return
        kernel, bias, group = weights.conv(self.g, n)
        require(group in (1, ci), "group convolution")
        strides = tuple(a.get("strides", (1, 1)))
        pads = tuple(a.get("pads", (0, 0, 0, 0)))
        dilation = tuple(a.get("dilations", (1, 1)))
        if len(strides) == 1:
            strides = (1, strides[0])
            dilation = (1, dilation[0])
            pads = (0, pads[0], 0, pads[1])
        if max(h, w) > 224:
            require(
                x == self.src
                and not self.steps
                and group == 1
                and strides == (2, 2)
                and pads == (1, 1, 1, 1)
                and dilation == (1, 1)
                and kernel.shape[1:] == (3, 3, 3)
                and h % 2 == w % 2 == 0
                and max(h, w) <= 448
                and self.g.shapes[x][-1] == 3,
                f"cannot fold first convolution {h}x{w} pads={pads}",
            )
            # Space-to-depth maps offset -1 to the preceding cell, lane 1.
            folded = np.zeros((len(kernel), 2, 2, 12), dtype=np.int8)
            for i in range(-1, 2):
                for j in range(-1, 2):
                    lane = 3 * (2 * (i % 2) + j % 2)
                    folded[:, i // 2 + 1, j // 2 + 1, lane : lane + 3] = kernel[:, i + 1, j + 1]
            self.folded = True
            self.shapes[x] = (h // 2, w // 2, 12)
            kernel, strides, pads = folded, (1, 1), (1, 1, 0, 0)
        self.mac(
            x,
            y,
            kernel,
            bias,
            shifts,
            dw=group > 1,
            strides=strides,
            dilation=dilation,
            pads=pads,
            relu=relu,
        )

    def spatial_fc(self, x, y, k, bias, shifts, relu):
        # Fold the CHW transpose into the columns. Pad each 64-byte input
        # pixel to 72 bytes to view all 3136 features as a 3x3x392 image.
        h, w, c = self.shapes[x]
        require((h, w, c) == (7, 7, 64) and k.shape[1] == h * w * c, "spatial Gemm layout")
        extra, packed, grid = self.tmp(), self.tmp(), self.tmp()
        self.emit(abi.SLICE, x, extra, (h, w, 8))
        self.emit(abi.CONCAT, x, packed, (h, w, 72), rhs=extra)
        matrix = k.reshape(len(k), c, h, w).transpose(0, 2, 3, 1)
        matrix = np.pad(matrix, ((0, 0), (0, 0), (0, 0), (0, 8))).reshape(len(k), 3, 3, 392)
        co = abi.align4(len(k))
        self.mac(
            packed,
            grid,
            matrix,
            bias,
            shifts,
            relu=relu,
            pads=(1, 1, 1, 1),
            view=(3, 3, 392),
            shape=(3, 3, co),
        )
        identity = np.zeros((co, 3, 3, 1), dtype=np.int8)
        identity[:, 1, 1] = 1
        self.mac(grid, y, identity, 0, 0, dw=True)

    def mean(self, x, y, d):
        if reduction.lower(self, x, y, d):
            return
        h, w, c = self.shapes[x]
        count = h * w
        # For half-up, use (2*sum + 1)/(2*denom) when the reduced
        # denominator is even. The extra half input unit moves exact ties
        # to the higher code. Prove the integer multiplier over every sum.
        numer = 1 << max(0, -d)
        denom = count << max(0, d)
        common = gcd(numer, denom)
        numer, denom = numer // common, denom // common
        half_up = self.target == "s3"
        biased = half_up and denom % 2 == 0
        coeff, bias = (2, 1) if biased else (1, 0)
        mul = ((numer << 30) + denom * coeff - 1) // (denom * coeff)
        sums = np.arange(-128 * count, 127 * count + 1, dtype=np.int64)
        expected = (
            (2 * sums * numer + denom) // (2 * denom)
            if half_up
            else np.sign(sums) * ((2 * np.abs(sums) * numer + denom) // (2 * denom))
        )
        actual = (coeff * sums + bias) * mul
        require(
            mul <= abi.I32_MAX
            and np.array_equal(expected, np.sign(actual) * ((np.abs(actual) + (1 << 29)) >> 30)),
            "mean ratio not representable",
        )
        ratio = (mul, 30)
        if max(h, w) <= 8:
            self.mac(x, y, np.full((c, h, w, 1), coeff, np.int8), bias, 0, dw=True, ratio=ratio)
            return
        self.dense_mean(x, y, coeff, bias, ratio)

    def dense_mean(self, x, y, coeff, bias, ratio):
        """Reduce spatial samples without narrowing an intermediate partial sum."""
        h, w, c = self.shapes[x]
        count = h * w
        # Reinterpret a channel slice as one valid dense patch. The 3x3
        # fixed datapath can handle a longer dot than explicit windows.
        fixed = count * 4 > 2044
        if fixed:
            require(count in (784, 960, 1152), "unsupported large spatial reduction")
            width = 4
            kh = kw = 3
        else:
            width = next(t for t in (16, 8, 4) if c % t == 0 and t * count <= 2044)
            area, kh, kw = max(
                (a * b, a, b) for a in range(1, 17) for b in range(1, 17) if count % (a * b) == 0
            )
        previous = None
        for offset in range(0, c, width):
            part = self.tmp()
            self.emit(abi.SLICE, x, part, (h, w, width), scales=(offset, 0, 0, 0))
            matrix = np.tile(np.eye(width, dtype=np.int8), (1, count)) * coeff
            if fixed and count % 9:
                # Pad each row of a flat view to a multiple of nine
                # channel words. Duplicated lanes have zero weights.
                rows = 7 if count == 784 else 6
                pitch = width * count // rows
                pad = (-pitch) % 36
                tail, packed = self.tmp(), self.tmp()
                self.emit(abi.SLICE, part, tail, (1, rows, pad), view=(1, rows, pitch))
                self.emit(abi.CONCAT, part, packed, (1, rows, pitch + pad), view=(1, rows, pitch), rhs=tail)
                matrix = np.pad(matrix.reshape(width, rows, pitch), ((0, 0), (0, 0), (0, pad)))
                part = packed
            kernel = matrix.reshape(width, kh, kw, -1)
            view = kernel.shape[1:]
            out = self.tmp() if width != c else y
            if fixed:
                grid = self.tmp()
                self.mac(
                    part,
                    grid,
                    kernel,
                    bias,
                    0,
                    view=view,
                    shape=(3, 3, width),
                    pads=(1, 1, 1, 1),
                    ratio=ratio,
                )
                center = np.zeros((width, 3, 3, 1), np.int8)
                center[:, 1, 1] = 1
                self.mac(grid, out, center, 0, 0, dw=True, shape=(1, 1, width))
            else:
                self.mac(part, out, kernel, bias, 0, view=view, shape=(1, 1, width), ratio=ratio)
            if previous is not None:
                dst = y if offset + width == c else self.tmp()
                self.emit(abi.CONCAT, previous, dst, (1, 1, offset + width), rhs=out)
                out = dst
            previous = out

    def prelu(self, n, x, y, d):
        if prelu.lower(self, n, x, y, d):
            return
        slope = weights.prelu(self.g, n)
        shape = self.shapes[x]
        alpha = self.exp(n.inputs[1])
        scaled = self.tmp()
        if d == 0 and slope.max() * 2.0**alpha <= 1:
            self.mac(x, scaled, slope[:, None, None, None], 0, -alpha, dw=True, shape=shape)
            self.emit(abi.EW, x, y, rhs=scaled, pads=(4, 0, 0, 0), scales=(1, 0, 0, 0))
        else:
            neg, pos = self.tmp(), self.tmp()
            self.emit(abi.CLIP, x, neg, shape, clip=(-128, 0))
            self.mac(
                neg,
                scaled,
                slope[:, None, None, None],
                0,
                d - alpha,
                dw=True,
                shape=shape,
            )
            self.emit(abi.CLIP, x, pos, shape, clip=(0, 127))
            self.emit(abi.ADD, pos, y, rhs=scaled, scales=(*scale(d), 1, 0))

    def matmul(self, n, x, y, d):
        """Tile constant projection columns. Keep the post-saturation Add separate."""
        g = self.g
        require(n.inputs[1] in g.constants, "runtime MatMul needs two activation tensors")
        kernel = weights.matmul(g, n)
        h, w, ci = self.shapes[x]
        require(
            kernel.shape[1] == ci and max(h, w) <= 224 and n.attrs.get("activation", "Linear") == "Linear",
            "MatMul geometry",
        )
        shift = d - self.exp(n.inputs[1])
        self.parts[y] = []
        for offset in range(0, len(kernel), 1280):
            block = kernel[offset : offset + 1280]
            dst = y if len(kernel) <= 1280 else self.tmp()
            self.mac(x, dst, block[:, None, None, :], 0, shift, shape=(h, w, abi.align4(len(block))))
            self.parts[y].append((dst, offset, len(block)))

    def bias_add(self, n, src, y, d):
        name = n.inputs[1]
        bias = self.g.constants[name]
        require(
            d == 0
            and self.exp(name) == self.exp(y)
            and bias.dtype == np.int8
            and bias.shape == (self.g.shapes[y][-1],),
            "bias Add quantization",
        )
        split = len(self.parts[src]) > 1
        if split:
            require(y in self.heads, "split Add must be a graph output")
            del self.heads[y]
        for t, offset, count in self.parts[src]:
            dst = self.tmp() if split else y
            self.mac(
                t,
                dst,
                np.ones((count, 1, 1, 1), np.int8),
                bias[offset : offset + count],
                0,
                dw=True,
                shape=self.shapes[t],
            )
            if split:
                self.heads[dst] = dict(name=y, tensor=dst, offset=offset, channels=count)

    def node(self, n):
        g = self.g
        op, a = n.op, n.attrs
        src = n.inputs[0]
        x = self.alias.get(src, src)
        y = n.outputs[0]
        require(
            (a.get("quant_type", "S8") == "S8" or op == "RequantizeLinear")
            and g.dtypes[src] == g.dtypes[y] == "int8",
            f"requires INT8, got {a.get('quant_type')} {g.dtypes[src]} -> {g.dtypes[y]}",
        )
        d = self.exp(y) - self.exp(src)
        if op == "Add" and src in self.parts and n.inputs[1] in g.constants:
            self.bias_add(n, src, y, d)
            return
        shape = self.shapes[x]
        h, w, c = shape
        if op in ("Conv", "Gemm"):
            self.linear(n, x, y, d)
        elif op == "PRelu":
            self.prelu(n, x, y, d)
        elif op == "RequantizeLinear":
            require(
                len(n.inputs) < 3 or not np.any(g.constants[n.inputs[2]]),
                "nonzero zero-point",
            )
            self.requant(x, y, d)
        elif op == "MatMul":
            self.matmul(n, x, y, d)
        elif op in ("Sigmoid", "HardSwish", "HardSigmoid", "Gelu", "Swish"):
            self.lut(x, y, np.roll(g.constants[a["lut"]].reshape(256), 128))
        elif op in ("GlobalAveragePool", "ReduceMean", "ReduceSum"):
            require(
                op == "GlobalAveragePool"
                or (list(g.constants[n.inputs[1]].ravel()) == [1, 2] and a.get("keepdims", 1) == 1),
                "expected spatial reduction",
            )
            if op == "ReduceSum":
                require(reduction.lower(self, x, y, d, mean=False), "sum scale out of range")
            else:
                self.mean(x, y, d)
        elif op in ("Add", "Mul"):
            r = n.inputs[1]
            rhs = self.alias.get(r, r)
            require(rhs in self.shapes, "binary operand must be a tensor")
            if op == "Add":
                require(g.shapes[src] == g.shapes[r], "broadcast add")
                dr = self.exp(y) - self.exp(r)
                if max(d, dr) > 0:
                    require(max(d, dr) <= 16 and min(d, dr) >= -6, "ADD exponent span")
                    scales = (1 << (16 - d), 0, 1 << (16 - dr), 32)
                else:
                    scales = (*scale(d), *scale(dr))
                self.emit(abi.ADD, x, y, rhs=rhs, scales=scales)
            else:
                if g.shapes[r] == g.shapes[y]:
                    x, rhs = rhs, x
                    src, r = r, src
                require(g.shapes[src] == g.shapes[y] and len(g.shapes[r]) == 4, "Mul shape")
                mode = 2
                for i, (left, right) in enumerate(zip(g.shapes[src][1:], g.shapes[r][1:])):
                    require(right in (1, left), "invalid Mul broadcast")
                    if left != right:
                        mode |= 8 << i
                shift = self.exp(y) - self.exp(src) - self.exp(r)
                self.emit(
                    abi.EW,
                    x,
                    y,
                    rhs=rhs,
                    pads=(mode, 0, 0, 0),
                    scales=(*scale(shift), 0, 0),
                )
        elif op in ("Flatten", "Transpose", "Reshape"):
            require(
                d == 0
                and y not in g.outputs
                and (op != "Transpose" or a["perm"] == [0, 3, 1, 2])
                and (h == w == 1 or (shape == (7, 7, 64) and op != "Reshape")),
                "unsupported layout change",
            )
            self.alias[y] = x
        elif op == "Resize":
            require(
                not d
                and a["mode"] == "nearest"
                and a["coordinate_transformation_mode"] == "asymmetric"
                and a["nearest_mode"] == "floor"
                and np.array_equal(g.constants[n.inputs[2]], [1, 1, 2, 2]),
                "expected nearest floor x2",
            )
            self.emit(abi.UP2, x, y)
        elif op == "Split":
            require(a["axis"] == 3 and not d, "non-channel split")
            offset = 0
            for part, length in zip(n.outputs, g.constants[n.inputs[1]].ravel(), strict=True):
                require(
                    length % 4 == 0 and length == g.shapes[part][-1] and self.exp(part) == self.exp(src),
                    "unaligned split",
                )
                self.emit(abi.SLICE, x, part, scales=(offset, 0, 0, 0))
                offset += int(length)
            require(offset == c, "split size")
        elif op == "Concat":
            require(
                a["axis"] == 3
                and all(self.exp(i) == self.exp(y) and g.shapes[i][-1] % 4 == 0 for i in n.inputs),
                "expected aligned channel concat",
            )
            for i, r in enumerate(n.inputs[1:], 2):
                dst = y if i == len(n.inputs) else self.tmp()
                rhs = self.alias.get(r, r)
                c += self.shapes[rhs][2]
                self.emit(abi.CONCAT, x, dst, (h, w, c), rhs=rhs)
                x = dst
        elif op in ("MaxPool", "AveragePool"):
            kh, kw = a["kernel_shape"]
            sy, sx = a["strides"]
            t, left, b, r = a["pads"]
            if (
                op == "AveragePool"
                and h == kh == sy == 3
                and kw == sx == 2
                and not any(a["pads"])
                and d == -1
                and not a.get("ceil_mode")
            ):
                # With a single output row any legal stride gives the same row.
                self.mac(
                    x, y, np.ones((c, 3, 2, 1), np.int8), 0, 0, dw=True, strides=(1, 2), ratio=(357913942, 30)
                )
                return
            require(
                not d
                and sy == sx
                and sy in (1, 2)
                and max(kh, kw) <= 5
                and max(t, b, left, r) <= 2
                and not a.get("ceil_mode")
                and a.get("dilations", [1, 1]) == [1, 1]
                and (op == "MaxPool" or not any(a["pads"])),
                "pool geometry",
            )
            mode = abi.MAXPOOL if op == "MaxPool" else abi.AVGPOOL
            if mode == abi.MAXPOOL and kh == kw == 5 and t == left == b == r == 2:
                self.emit(abi.MAX5, x, y, stride=sy, pads=(t, b, left, r))
            else:
                self.emit(
                    mode,
                    x,
                    y,
                    stride=sy,
                    pads=(t, b, left, r),
                    scales=((kh << 8) | kw, 0, 0, 0),
                )
        else:
            raise Unsupported(f"no lowering for {op}")

    def spill(self, index, live):
        # At most three full-size activation slots. Evict an inactive skip
        # to two channel slices and concatenate immediately before its use.
        blocked = self.steps[index]
        options = []
        for name in live:
            h, w, c = self.shapes[name]
            if (
                name in (blocked.x, blocked.rhs)
                or name in self.heads
                or c % 8
                or h * w * c > 2 * abi.SCRATCH_BYTES
            ):
                continue
            use = next(
                (
                    j
                    for j in range(index + 1, len(self.steps))
                    if name in (self.steps[j].x, self.steps[j].rhs)
                ),
                None,
            )
            if use is not None:
                options.append((use, name))
        require(
            options,
            f"no large tensor slot at {index}, live {list(map(self.shapes.get, live))}",
        )
        use, name = max(options)
        h, w, c = self.shapes[name]
        a, b, dst = self.tmp(), self.tmp(), self.tmp()
        self.shapes[a] = self.shapes[b] = (h, w, c // 2)
        self.shapes[dst] = (h, w, c)
        for step in self.steps[use:]:
            if step.x == name:
                step.x = dst
            if step.rhs == name:
                step.rhs = dst
        self.steps.insert(use, Step(abi.CONCAT, a, dst, self.shapes[dst], rhs=b))
        self.steps[index:index] = [
            Step(abi.SLICE, name, a, self.shapes[a]),
            Step(abi.SLICE, name, b, self.shapes[b], scales=(c // 2, 0, 0, 0)),
        ]

    def allocate(self):
        scratch = [abi.SCRATCH + i * abi.SCRATCH_BYTES for i in range(10)]
        large = [abi.A, abi.B, abi.C]
        while len(self.steps) <= abi.MAX_COMMANDS:
            end = {}
            for i, s in enumerate(self.steps):
                end[s.x] = i
                if s.rhs:
                    end[s.rhs] = i
            end.update(dict.fromkeys(self.heads, len(self.steps)))
            addresses = {self.src: abi.A}
            active = {self.src: abi.A}
            for i, s in enumerate(self.steps):
                active = {t: a for t, a in active.items() if end.get(t, -1) >= i}
                size = prod(s.shape)
                require(size <= abi.SLOT_BYTES, f"activation {s.shape} exceeds slot")
                slots = (scratch if size <= abi.SCRATCH_BYTES else []) + large
                addr = next((a for a in slots if a not in active.values()), None)
                if addr is None:
                    self.spill(i, [t for t, a in active.items() if a in large])
                    break
                addresses[s.y] = active[s.y] = addr
            else:
                return addresses
        raise Unsupported("command count exceeds ISA limit")

    def banks(self, addresses):
        """Place whole MAC records in bank 2 above the high-water mark of C."""
        excess = len(self.params) - (abi.A - abi.BASE)
        if excess <= 0:
            return bytes(self.params), b""
        peak = max((prod(self.shapes[t]) for t, addr in addresses.items() if addr == abi.C), default=0)
        skip = max(0, abi.C + peak - abi.PARAM2)
        limit = abi.LIST - abi.PARAM2 - skip
        weighted = [s for s in self.steps if s.w]
        offsets = [s.w - abi.BASE for s in weighted] + [len(self.params)]
        blocks = [self.params[a:b] for a, b in zip(offsets, offsets[1:])]
        choices = []
        for i, (s, block) in enumerate(zip(weighted, blocks)):
            if s.op not in abi.WEIGHTED:
                continue
            # Hardware checks all three operands when the weights occupy
            # bank 2. A fused skip can also extend C beyond the 128 KiB prefix.
            tensors = (s.x, s.y, s.rhs) if s.flags & abi.F_ADD else (s.x, s.y)
            if any(addresses[t] == abi.C and prod(self.shapes[t]) > abi.PARAM2 - abi.C for t in tensors):
                continue
            if len(block) <= limit:
                choices.append((len(block), i))
        chosen = set()
        # Prefer a single fitting block, then largest-first smaller blocks.
        while excess > 0 and choices:
            size, i = min(choices, key=lambda p: (p[0] < excess, abs(p[0] - excess)))
            choices.remove((size, i))
            if size <= limit:
                chosen.add(i)
                excess -= size
                limit -= size
        require(excess <= 0, f"parameter bank overflow {len(self.params)}")
        primary, secondary = bytearray(), bytearray(skip)
        for i, (s, block) in enumerate(zip(weighted, blocks)):
            dest, base = (secondary, abi.PARAM2) if i in chosen else (primary, abi.BASE)
            address = base + len(dest)
            s.q += address - s.w
            s.w = address
            dest.extend(block)
        return bytes(primary), bytes(secondary)

    def compile(self):
        require(self.g.nodes and self.g.outputs, "empty graph")
        skip = 0
        for i, n in enumerate(self.g.nodes):
            if skip:
                skip -= 1
                continue
            try:
                if n.op == "Transpose" and i + 2 < len(self.g.nodes):
                    squeeze, transpose = self.g.nodes[i + 1 : i + 3]
                    if (
                        squeeze.op == "Squeeze"
                        and transpose.op == "Transpose"
                        and squeeze.inputs[0] == n.outputs[0]
                        and transpose.inputs == squeeze.outputs
                        and n.attrs.get("perm") == [0, 3, 1, 2]
                        and transpose.attrs.get("perm") == [0, 2, 1]
                        and self.g.shapes[n.inputs[0]] == (1, 1, *self.g.shapes[transpose.outputs[0]][1:])
                        and self.exp(n.inputs[0]) == self.exp(transpose.outputs[0])
                    ):
                        self.alias[transpose.outputs[0]] = n.inputs[0]
                        skip = 2
                        continue
                self.node(n)
            except (ValueError, KeyError) as e:
                raise Unsupported(f"node {i} {n.op} {n.name}: {e}") from e
        require(self.target in ("s3", "p4"), "expected ESP32-S3 or ESP32-P4")
        views.optimize(self)
        activation.optimize(self)
        residual.optimize(self)
        addresses = self.allocate()
        params, params2 = self.banks(addresses)
        heads = [
            dict(meta, address=addresses[t], bytes=prod(self.shapes[t])) for t, meta in self.heads.items()
        ]
        cmd = encode(b"".join(s.pack(addresses, self.shapes) for s in self.steps))
        return Program(
            cmd,
            params,
            heads,
            self.steps,
            self.g.shapes[self.src],
            self.folded,
            params2,
            self.target,
        )


def lower(g: Graph, target: str = "p4") -> Program:
    if any(n.op == "MatMul" and n.inputs[1] not in g.constants for n in g.nodes):
        from .attention import Detector

        return Detector(g, target).compile()
    return Compiler(g, target).compile()
