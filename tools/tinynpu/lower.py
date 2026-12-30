"""Static FP32 ONNX to calibrated TinyNPU instructions.

Tensor metadata uses logical ONNX NCHW or NC shapes. The backend converts to
NHWC4. Only explicit, shape-compatible integer implementations are emitted.
"""

from collections import Counter
import math

import numpy as np
from onnx import helper

from .backend import F_ADD, F_RELU, F_WINDOW
from .frontend import initializers, shapes


CONV3, PW, DW, ADD, CLIP, GAP, FC = range(1, 8)
UP2, CONCAT, SLICE, DENSE3 = 8, 9, 10, 14
MAXPOOL, AVGPOOL, DW5, LUT, MUL, SOFTMAX, BILINEAR2 = range(15, 22)
EW = 22
EW_MODES = {"Add": 0, "Sub": 1, "Mul": 2, "Min": 3, "Max": 4}
CPU_RESIZE_LINEAR, CPU_RESIZE_NEAREST, CPU_PAD, CPU_SUB, CPU_TRANSPOSE, CPU_MAXPOOL, CPU_AVGPOOL = range(1, 8)
CPU_FALLBACKS = {'Resize', 'Pad', 'Sub', 'Transpose', 'MaxPool', 'AveragePool'}
MAX_I32 = (1 << 31) - 1
MAX_SLOTS_BYTES = 0x140000


def round_away(value):
    """Round half away from zero, consistently with tn_quant."""
    value = np.asarray(value, dtype=np.float64)
    return np.copysign(np.floor(np.abs(value) + 0.5), value)


def affine_range(low, high):
    """Per-tensor asymmetric signed INT8 activation quantizer."""
    low, high = float(low), float(high)
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        raise ValueError(f"Invalid calibration range [{low}, {high}]")
    low, high = min(low, 0.0), max(high, 0.0)
    if high == low:
        return 1.0, 0
    scale = (high - low) / 255.0
    zero = int(np.clip(-128 - round_away(low / scale), -128, 127))
    return scale, zero


def quantize_activation(values, scale, zero):
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite activation")
    return np.clip(round_away(values / scale) + zero, -128, 127).astype(np.int8)


def fixed_ratio(value, bound):
    """Fit a positive scale to the RTL's unsigned 31-bit multiplier, shift 0..31."""
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid fixed-point scale {value}")
    if value == 0 or bound == 0:
        return 0, 0
    for shift in range(31, -1, -1):
        scaled = value * (1 << shift)
        if not math.isfinite(scaled) or scaled >= MAX_I32 + 0.5:
            continue
        mul = int(math.floor(scaled + 0.5))
        error = abs(value - mul / (1 << shift)) * bound
        # Bound the coefficient approximation before activation saturation.
        if error > 0.5 + 1e-7:
            raise ValueError(f"Scale {value:.9g} exceeds half-LSB coefficient error budget ({error:.4g})")
        return mul, shift
    raise ValueError(f"Scale {value:.9g} is outside TinyNPU multiplier range")


def logical_dims(shape, *, cpu=False):
    """Return H,W,C; only batch-one NC or NCHW are physically represented."""
    if len(shape) == 4 and shape[0] == 1:
        _, channels, height, width = shape
    elif len(shape) == 2 and shape[0] == 1:
        _, channels = shape
        height = width = 1
    else:
        raise ValueError(f"Unsupported logical tensor shape {shape}; expected static NCHW/NC, batch 1")
    if cpu:
        if not all(0 < value <= 65535 for value in (height,width,channels)):
            raise ValueError(f"Shape {shape} exceeds CPU stage uint16 dimensions")
        if height * width * align4(channels) > MAX_SLOTS_BYTES:
            raise ValueError(f"Shape {shape} exceeds one tensor slot")
        return height, width, channels
    if not (0 < channels <= 1280 and 0 < height <= 448 and 0 < width <= 448):
        raise ValueError(f"Shape {shape} exceeds the TinyNPU dimension limits")
    # opix and ipix in tn_geometry are 16-bit. Do not permit truncation.
    if height * width > 65535 or height * width * align4(channels) > MAX_SLOTS_BYTES:
        raise ValueError(f"Shape {shape} exceeds one tensor slot or the 16-bit pixel count")
    return height, width, channels


def align4(value):
    return (value + 3) // 4 * 4


def attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def pad_for_window(a, ih, iw, oh, ow, kh, kw, stride, stride_w=None):
    """Convert ONNX pad order into the descriptor's T,B,L,R order."""
    stride_w = stride if stride_w is None else stride_w
    auto = a.get('auto_pad', b'NOTSET')
    if auto in (b'SAME_UPPER', b'SAME_LOWER'):
        py = max(0, (oh - 1) * stride + kh - ih)
        px = max(0, (ow - 1) * stride_w + kw - iw)
        top = (py + (auto == b'SAME_LOWER')) // 2
        left = (px + (auto == b'SAME_LOWER')) // 2
        return top, py-top, left, px-left
    if auto not in (b'NOTSET', b'VALID', b''):
        raise ValueError(f"Unsupported auto_pad {auto}")
    pads = a.get('pads', [0, 0, 0, 0]) if auto != b'VALID' else [0]*4
    if len(pads) != 4 or min(pads) < 0:
        raise ValueError(f"Illegal window pads {pads}")
    return int(pads[0]), int(pads[2]), int(pads[1]), int(pads[3])


def check_window(ih, iw, oh, ow, kh, kw, stride, pads, stride_w=None):
    stride_w = stride if stride_w is None else stride_w
    top, bottom, left, right = pads
    if ((ih + top + bottom - kh) // stride + 1 != oh or
            (iw + left + right - kw) // stride_w + 1 != ow):
        raise ValueError("Window shape does not match ONNX floor output geometry")


def quantize_weights(weights, bias, sx, sy, zx):
    """Symmetric signed INT8 per OC, INT32 bias, hardware requantization."""
    weights = np.asarray(weights, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64).reshape(-1)
    if weights.ndim != 2 or len(bias) != weights.shape[0]:
        raise ValueError("Invalid OC-major weights or bias")
    if not np.isfinite(weights).all() or not np.isfinite(bias).all():
        raise ValueError("Non-finite weights or bias")
    maximum = np.max(np.abs(weights), axis=1)
    # An all-zero kernel still has a bias. Use a scale derived from the
    # output quantizer so the bias retains precision without arbitrary SW=1.
    sw = np.where(maximum == 0, sy / (128.0*sx), maximum / 127.0)
    w = np.clip(round_away(weights / sw[:, None]), -127, 127).astype(np.int8)
    b = round_away(bias / (sx * sw))
    if np.any(~np.isfinite(b)) or np.any(b < -MAX_I32) or np.any(b > MAX_I32):
        raise ValueError("INT32 bias overflow")
    b = b.astype(np.int64)
    max_x = max(abs(-128-zx), abs(127-zx))
    bounds = np.abs(b) + np.abs(w.astype(np.int64)).sum(axis=1) * max_x
    if np.any(bounds > MAX_I32):
        raise ValueError("Conservative INT32 convolution accumulator bound exceeded")
    rows = []
    for bi, weight_scale, bound in zip(b, sw, bounds):
        mul, shift = fixed_ratio(sx * float(weight_scale) / sy, int(bound))
        if (int(bound) * mul + (1 << shift)//2) // (1 << shift) > MAX_I32 - 128:
            raise ValueError("INT32 requantization bound exceeded")
        rows.append((int(bi), mul, shift))
    return w, np.asarray(rows, dtype=np.int64), sw


class Lowering:
    def __init__(self, model, ranges, *, hybrid=False, window_fast=False, p6=False, p7=False):
        p6 = p6 or p7
        if hybrid and p6:
            raise ValueError("p2_p6 and p2_p7 packages must use the pure NPU format")
        self.p6 = p6
        self.p7 = p7
        self.window_fast = window_fast or p6
        self.model = model
        self.ranges = ranges
        self.shapes = shapes(model)
        self.constants = initializers(model)
        self.hybrid = hybrid
        self.steps = []
        self.tensors = {}
        self.alias = {}
        self.serial = 0
        self.outputs = [v.name for v in model.graph.output]
        self.nodes = list(model.graph.node)
        self.use = Counter(x for n in self.nodes for x in n.input if x)
        self.use.update(self.outputs)
        self.consumers = {}
        for i, node in enumerate(self.nodes):
            for name in node.input:
                self.consumers.setdefault(name, []).append(i)
        self.skip = set()
        inputs = [v.name for v in model.graph.input if v.name not in self.constants]
        if len(inputs) != 1:
            raise ValueError("TinyNPU v0 supports a single runtime input")
        self.input = inputs[0]
        self.register(self.input, self.shape(self.input))

    def shape(self, name):
        if name not in self.shapes:
            raise ValueError(f"Missing static shape for {name}")
        return tuple(int(x) for x in self.shapes[name])

    def name(self, stem):
        self.serial += 1
        name = f"__tn_{self.serial}_{stem}"
        while name in self.shapes or name in self.tensors:
            self.serial += 1
            name = f"__tn_{self.serial}_{stem}"
        return name

    def calibration(self, name):
        if name not in self.ranges:
            raise ValueError(f"Calibration did not observe {name}")
        return affine_range(*self.ranges[name])

    def register(self, name, shape, domain=None):
        logical_dims(shape,cpu=self.hybrid)
        if name in self.tensors or name in self.alias:
            raise ValueError(f"Duplicate physical tensor {name}")
        scale, zero = domain if domain is not None else self.calibration(name)
        if not math.isfinite(scale) or scale <= 0 or not -128 <= zero <= 127:
            raise ValueError(f"Invalid activation domain for {name}")
        self.tensors[name] = dict(shape=tuple(shape), scale=float(scale), zero=int(zero))

    def physical(self, name):
        name = self.alias.get(name, name)
        if name not in self.tensors:
            raise ValueError(f"Tensor {name} is not a live activation; unsupported constant or dependency")
        return name

    def domain(self, name):
        t = self.tensors[self.physical(name)]
        return t['scale'], t['zero']

    def dims(self, name):
        return logical_dims(self.tensors[self.physical(name)]['shape'])

    def cpu_dims(self, name):
        return logical_dims(self.tensors[self.physical(name)]['shape'],cpu=True)

    def constant(self, name):
        if name not in self.constants:
            raise ValueError(f"Expected static initializer for {name}")
        return np.asarray(self.constants[name])

    def emit(self, code, x, y, shape, *, domain=None, rhs=None, stride=1,
             pads=(0, 0, 0, 0), clip=(-128, 127), flags=0, scales=(0, 0, 0, 0),
             weights=None, qparams=None, table=None, mid_zero=None, weight_scales=None):
        x = self.physical(x)
        rhs = self.physical(rhs) if rhs is not None else None
        ih, iw, ci = self.dims(x)
        oh, ow, co = logical_dims(shape)
        if ih > 224 or iw > 224:
            raise ValueError("Input height and width must be <=224 per descriptor")
        if self.p7:
            # Metadata and quantization keep logical channels. NHWC4 storage
            # already contains the last word, so only the wire shape changes.
            # A padded lane can be nonzero after a LUT. Zero every weight that
            # could mix it into a valid channel, separately for each kernel tap.
            ic = ci if code in (CONV3, SOFTMAX) else align4(ci)
            oc = co if code in (FC, SOFTMAX) else align4(co)
            if code == CONCAT and ci != ic:
                raise ValueError("Concat cannot insert channel padding between operands")
            if weights is not None and (ic != ci or oc != co):
                if ic != ci and code not in (DW, DW5):
                    taps = weights.reshape(co, -1, ci)
                    weights = np.pad(taps, ((0, 0), (0, 0), (0, ic-ci))).reshape(co, -1)
                if oc != co:
                    weights = np.pad(weights, ((0, oc-co), (0, 0)))
                    qparams = np.pad(qparams, ((0, oc-co), (0, 0)))
                    weight_scales = np.pad(weight_scales, (0, oc-co), constant_values=1.)
            ci, co = ic, oc
        if (code == CONV3 and ci != 3) or (code not in (CONV3, SOFTMAX) and ci % 4):
            raise ValueError(f"Opcode {code} cannot consume {ci} input channels")
        if code not in (FC, SOFTMAX) and co % 4:
            raise ValueError(f"Opcode {code} requires 4-aligned output channels, got {co}")
        _, zx = self.domain(x)
        _, zr = self.domain(rhs) if rhs is not None else (0, 0)
        self.register(y, shape, domain)
        _, zy = self.domain(y)
        if mid_zero is None:
            mid_zero = zx if code in (ADD, CLIP) else zy
        self.steps.append(dict(code=code, x=x, y=y, rhs=rhs,
                               hin=ih, win=iw, cin=ci, cout=co, hout=oh, wout=ow,
                               stride=stride, pads=tuple(pads), zx=zx, zm=mid_zero,
                               zr=zr, zy=zy, clip=tuple(clip), flags=flags,
                               scales=tuple(scales), weights=weights, qparams=qparams,
                               table=table, weight_scales=weight_scales))

    def emit_cpu(self, code, node, x, y, reason, *, rhs=None, domain=None,
                 pads=(0,0,0,0), clip=(-128,127), scales=(0,0,0,0)):
        x = self.physical(x)
        rhs = self.physical(rhs) if rhs is not None else None
        shape = self.shape(y)
        ih,iw,ci = self.cpu_dims(x)
        oh,ow,co = logical_dims(shape,cpu=True)
        _,zx = self.domain(x)
        _,zr = self.domain(rhs) if rhs is not None else (0,0)
        self.register(y,shape,domain if domain is not None else self.domain(x))
        _,zy = self.domain(y)
        self.steps.append(dict(device='cpu',code=code,cpu_op=node.op_type,
                               fallback_reason=reason,x=x,y=y,rhs=rhs,
                               hin=ih,win=iw,cin=ci,cout=co,hout=oh,wout=ow,
                               stride=1,pads=tuple(pads),zx=zx,zm=zx,zr=zr,zy=zy,
                               clip=tuple(clip),flags=0,scales=tuple(scales),
                               weights=None,qparams=None,table=None,weight_scales=None))

    def int_vector(self, name):
        value = self.constant(name)
        if value.ndim!=1 or value.dtype.kind not in 'iu':
            raise ValueError(f"{name} must be a static integer vector")
        return list(map(int,value))

    def lookup(self, x, y, shape, operation, domain=None):
        domain = domain if domain is not None else self.calibration(y)
        sx, zx = self.domain(x)
        sy, zy = domain
        values = (np.arange(256, dtype=np.uint8).view(np.int8).astype(np.float64)-zx)*sx
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            converted = operation(values)
        table = quantize_activation(converted, sy, zy).tobytes()
        self.emit(LUT, x, y, shape, domain=domain, table=table)

    def requant(self, name, domain):
        if self.domain(name) == domain:
            return self.physical(name)
        target = self.name('requant')
        self.lookup(name, target, self.tensors[self.physical(name)]['shape'], lambda v: v, domain)
        return target

    def clip_limits(self, node):
        a = attrs(node)
        if node.op_type == 'Relu':
            return 0.0, math.inf
        low = float(a.get('min', -math.inf))
        high = float(a.get('max', math.inf))
        if len(node.input) > 1 and node.input[1]:
            low = float(self.constant(node.input[1]).reshape(-1).item())
        if len(node.input) > 2 and node.input[2]:
            high = float(self.constant(node.input[2]).reshape(-1).item())
        if math.isnan(low) or math.isnan(high) or low > high:
            raise ValueError("Invalid Clip bounds")
        return low, high

    @staticmethod
    def clip_codes(limits, domain):
        scale, zero = domain
        return tuple(int(np.clip(round_away(bound / scale)+zero, -128, 127))
                     if math.isfinite(bound) else (-128 if bound < 0 else 127)
                     for bound in limits)

    def fused_activation(self, y, code):
        supported = code in (CONV3, PW, DW, DENSE3, DW5) or (self.p6 and code in (ADD, MUL, FC, EW))
        if not supported or self.use[y] != 1 or y not in self.consumers:
            return y, (-128, 127), 0
        index = self.consumers[y][0]
        act = self.nodes[index]
        if (act.domain not in ('','ai.onnx') or act.op_type not in ('Relu', 'Clip') or
                act.input[0] != y or len(act.output) != 1):
            return y, (-128, 127), 0
        target = act.output[0]
        if self.shape(y) != self.shape(target):
            raise ValueError("Activation changes shape")
        clip = self.clip_codes(self.clip_limits(act), self.calibration(target))
        self.skip.add(index)
        return target, clip, F_RELU

    def conv(self, node, y):
        a = attrs(node)
        x = self.physical(node.input[0])
        ih, iw, ci = self.dims(x)
        oh, ow, co = logical_dims(self.shape(y))
        if len(self.shape(node.input[0])) != 4 or len(self.shape(y)) != 4:
            raise ValueError("Conv expects NCHW")
        w = self.constant(node.input[1])
        if w.ndim != 4 or w.shape[0] != co:
            raise ValueError("Conv expects constant OIHW weights")
        kh, kw = w.shape[2:]
        dilation = list(a.get('dilations',[1,1]))
        if list(a.get('kernel_shape', [kh, kw])) != [kh, kw]:
            raise ValueError("Conv kernel shape disagrees with OIHW weights")
        if not self.p6 and dilation != [1,1]:
            raise ValueError("Conv requires unit dilation and matching kernel shape")
        strides = list(a.get('strides',[1,1]))
        if not self.p6 and (len(strides) != 2 or strides[0] != strides[1] or strides[0] not in (1,2)):
            raise ValueError("Conv requires equal strides 1 or 2")
        if len(strides) != 2 or len(dilation) != 2 or any(v not in (1,2) for v in strides+dilation):
            raise ValueError("P6 Conv requires two strides and dilations in 1..2")
        stride, stride_w = strides
        dy, dx = dilation
        eh, ew = 1+(kh-1)*dy, 1+(kw-1)*dx
        group = int(a.get('group', 1))
        pads = pad_for_window(a, ih, iw, oh, ow, eh, ew, stride, stride_w)
        check_window(ih, iw, oh, ow, eh, ew, stride, pads, stride_w)
        depthwise = group == ci and group != 1 and ci == co and w.shape[1] == 1
        if group != 1 and not depthwise:
            raise ValueError("Grouped Conv requires depth multiplier one")
        if group == 1 and w.shape[1] != ci:
            raise ValueError("Conv weight input channel mismatch")
        # Keep legacy row-cache and depthwise paths for their native geometry.
        # A strided 1x1 with aligned channels can use a single P6 command.
        explicit = False
        fixed = stride == stride_w and dy == dx == 1
        if (kh,kw) == (1,1) and group == 1 and (not self.p6 or
                (stride == stride_w and (stride == 1 or (co % 4 and not self.p7)))):
            if any(pads):
                raise ValueError("Pointwise Conv requires zero padding")
            if stride == 2:
                # Exact spatial subsampling before PW via a center-only DW3.
                sample = self.name('pw_stride2')
                domain = self.domain(x)
                weights = np.zeros((ci,9),dtype=np.int8)
                weights[:,4] = 1
                params = np.tile([0,1,0], (ci,1)).astype(np.int64)
                self.emit(DW, x, sample, (1,ci,oh,ow), domain=domain,
                          stride=2, pads=(1,1,1,1), weights=weights, qparams=params,
                          weight_scales=np.ones(ci))
                x, ih, iw, stride = sample, oh, ow, 1
            code = FC if (ih,iw)==(1,1) and co%4 else PW
        elif fixed and kh == kw and kh in (3,5) and (depthwise or kh == 3):
            radius = kh//2
            valid_y = {(radius,radius)}
            valid_x = {(radius,radius)}
            if stride == 2 and ih % 2 == 0:
                valid_y.add((radius-1,radius))
            if stride == 2 and iw % 2 == 0:
                valid_x.add((radius-1,radius))
            if (pads[:2] not in valid_y or pads[2:] not in valid_x or
                    (oh,ow) != ((ih+stride-1)//stride,(iw+stride-1)//stride)):
                if not self.p6:
                    raise ValueError("Unsupported Conv padding, expected symmetric or supported SAME_UPPER")
                explicit = True
            elif depthwise:
                code = DW if kh == 3 else DW5
            else:
                code = CONV3 if ci == 3 else DENSE3
        elif self.p6:
            explicit = True
        elif kh == kw == 5:
            raise ValueError("5x5 ordinary Conv is unsupported")
        else:
            raise ValueError(f"Unsupported Conv kernel {kh}x{kw}, group {group}")
        if explicit:
            code = DW if depthwise else DENSE3
        bias = self.constant(node.input[2]) if len(node.input)>2 and node.input[2] else np.zeros(co)
        if bias.shape != (co,):
            raise ValueError("Conv bias must be a vector with one value per output channel")
        # RTL OC4 inner order is [ky,kx,ic,lane]; DW uses [ky,kx,lane].
        weights = w.transpose(0,2,3,1).reshape(co, -1)
        target, clip, flags = self.fused_activation(y,code)
        domain = self.calibration(target)
        sx,zx = self.domain(x)
        packed, params, weight_scales = quantize_weights(weights,bias,sx,domain[0],zx)
        self.emit(code,x,target,self.shape(target),domain=domain,stride=stride,pads=pads,
                  weights=packed,qparams=params,clip=clip,flags=flags,weight_scales=weight_scales)
        if explicit:
            self.steps[-1].update(flags=flags | F_WINDOW,
                                  window=dict(kh=kh, kw=kw, sx=stride_w, dy=dy, dx=dx))

    def fc(self, node, y):
        a = attrs(node)
        x = self.physical(node.input[0])
        ih,iw,ci = self.dims(x)
        oh,ow,co = logical_dims(self.shape(y))
        if (ih,iw,oh,ow) != (1,1,1,1) or len(self.shape(node.input[0])) != 2 or len(self.shape(y)) != 2:
            raise ValueError("Gemm/MatMul requires NC inputs, use spatial GAP+Flatten before FC")
        matrix = self.constant(node.input[1])
        if node.op_type == 'Gemm':
            if int(a.get('transA',0)) not in (0,) or int(a.get('transB',0)) not in (0,1):
                raise ValueError("Unsupported Gemm transpose")
            weights = matrix if a.get('transB',0) else matrix.T
            weights = np.asarray(weights,dtype=np.float64)*float(a.get('alpha',1.0))
            bias = self.constant(node.input[2]) if len(node.input)>2 and node.input[2] else np.zeros(co)
            if bias.shape not in ((), (1,), (co,), (1,1), (1,co)):
                raise ValueError("Unsupported Gemm bias broadcast")
            bias = np.broadcast_to(bias, (1,co)).reshape(-1)*float(a.get('beta',1.0))
        else:
            weights = matrix.T
            bias = np.zeros(co)
            # Typical bias-free MatMul followed by a constant bias Add.
            if self.use[y] == 1 and y in self.consumers:
                index = self.consumers[y][0]
                add = self.nodes[index]
                other = next((v for v in add.input if v != y), None)
                if (add.domain in ('','ai.onnx') and add.op_type=='Add' and other in self.constants and
                        len(add.output)==1 and self.shape(add.output[0])==self.shape(y)):
                    c = self.constant(other)
                    if c.shape in ((), (1,), (co,), (1,1), (1,co)):
                        bias = np.broadcast_to(c,(1,co)).reshape(-1)
                        y = add.output[0]
                        self.skip.add(index)
        if weights.shape != (co,ci):
            raise ValueError(f"FC matrix {weights.shape} does not match expected {(co,ci)}")
        y, clip, flags = self.fused_activation(y, FC)
        domain = self.calibration(y)
        sx,zx = self.domain(x)
        packed,params,weight_scales = quantize_weights(weights,bias,sx,domain[0],zx)
        self.emit(FC,x,y,self.shape(y),domain=domain,weights=packed,qparams=params,
                  weight_scales=weight_scales,clip=clip,flags=flags)

    def elementwise(self, node, y):
        """Use a full-size X and independently broadcast the H/W/C axes of RHS."""
        left, right = node.input
        kind = node.op_type
        shape = self.shape(y)
        swapped = self.shape(left) != shape
        if swapped:
            left, right = right, left
        rhs_shape = self.shape(right)
        if self.shape(left) != shape or len(rhs_shape) != len(shape):
            raise ValueError(f"{kind} needs one full-sized operand and equal ranks")
        xdims = logical_dims(shape)
        rdims = logical_dims(rhs_shape)
        if any(r not in (1, x) for x, r in zip(xdims, rdims)):
            raise ValueError(f"Invalid {kind} broadcast {shape} with {rhs_shape}")
        mask = sum(1 << i for i, (x, r) in enumerate(zip(xdims, rdims)) if x != r)
        target, clip, flags = self.fused_activation(y, EW)
        domain = self.calibration(target)
        sy, _ = domain
        if kind == "Sub" and swapped:
            # r - x = (-x) + r. Bitwise reflection is exact even for -128,
            # with no saturation or change of the two rounding points.
            sx, zx = self.domain(left)
            reflected = self.name("reflect")
            table = np.arange(256, dtype=np.uint8) ^ 255
            self.emit(LUT, left, reflected, shape, domain=(sx, -1-zx), table=table.tobytes())
            left, kind = reflected, "Add"
        sx, zx = self.domain(left)
        sr, zr = self.domain(right)
        bx = max(abs(-128-zx), abs(127-zx))
        br = max(abs(-128-zr), abs(127-zr))
        if kind in ("Add", "Sub"):
            scales = (*fixed_ratio(sx/sy, bx), *fixed_ratio(sr/sy, br))
        elif kind == "Mul":
            scales = (*fixed_ratio(sx*sr/sy, bx*br), 0, 0)
        else:
            # MIN/MAX compare signed bytes, so both operands must already
            # use the output domain. Requantization is monotone, even at the
            # saturation limits, and therefore commutes with MIN and MAX.
            left = self.requant(left, domain)
            right = self.requant(right, domain)
            scales = (1, 0, 0, 0)
        self.emit(EW, left, target, shape, domain=domain, rhs=right,
                  pads=(EW_MODES[kind] | mask << 3, 0, 0, 0), mid_zero=self.domain(left)[1],
                  scales=scales, clip=clip, flags=flags)

    def binary(self, node, y):
        if len(node.input) != 2:
            raise ValueError(f"{node.op_type} requires exactly two inputs")
        left,right = node.input
        if left in self.constants or right in self.constants:
            # Scalar arithmetic can be represented as a calibrated shared LUT.
            if left in self.constants and right in self.constants:
                raise ValueError("Constant-only arithmetic must be folded by the frontend")
            name = right if left in self.constants else left
            c = self.constant(left if left in self.constants else right)
            if c.size != 1 or self.shape(name) != self.shape(y):
                raise ValueError("Only scalar constant arithmetic is supported")
            scalar = float(c.item())
            operations = {'Add':lambda v:v+scalar,'Mul':lambda v:v*scalar,
                          'Sub':lambda v:scalar-v if left in self.constants else v-scalar,
                          'Min':lambda v:np.minimum(v,scalar), 'Max':lambda v:np.maximum(v,scalar),
                          'Div':lambda v:scalar/v if left in self.constants else v/scalar}
            if node.op_type not in operations:
                raise ValueError("Unsupported scalar constant arithmetic")
            self.lookup(name,y,self.shape(y),operations[node.op_type])
            return
        shape = self.shape(y)
        # Keep same-shape ADD available to the residual fusion pass. MUL
        # also has a compact legacy encoding for two equal-sized tensors.
        if self.p7 and node.op_type in EW_MODES and (
                node.op_type not in ('Add', 'Mul') or self.shape(left) != shape or self.shape(right) != shape):
            self.elementwise(node, y)
            return
        if node.op_type == 'Add':
            if self.shape(left) != shape or self.shape(right) != shape:
                raise ValueError("ADD requires two equal logical shapes")
            y, clip, flags = self.fused_activation(y, ADD)
            sx,zx = self.domain(left)
            sr,zr = self.domain(right)
            sy,zy = self.calibration(y)
            bx,br = max(abs(-128-zx),abs(127-zx)),max(abs(-128-zr),abs(127-zr))
            lm,ls = fixed_ratio(sx/sy,bx)
            rm,rs = fixed_ratio(sr/sy,br)
            if math.ceil(bx*lm/(1<<ls)) + math.ceil(br*rm/(1<<rs)) > MAX_I32-128:
                raise ValueError("ADD requantization may overflow INT32")
            self.emit(ADD,left,y,shape,domain=(sy,zy),rhs=right,scales=(lm,ls,rm,rs),
                      clip=clip,flags=flags)
        elif node.op_type == 'Mul':
            # Commute to make the full tensor the left operand.
            if self.shape(left) != shape and self.shape(right) == shape:
                left,right = right,left
            if self.shape(left) != shape:
                raise ValueError("MUL needs a full-sized left operand")
            rhs_shape = self.shape(right)
            _,_,ci = logical_dims(shape)
            if rhs_shape == shape:
                mode = 0
            elif len(rhs_shape)==len(shape)==4 and rhs_shape==(1,ci,1,1):
                mode = 1
            elif len(rhs_shape)==len(shape) and all(v==1 for v in rhs_shape):
                mode = 2
            else:
                raise ValueError(f"MUL broadcast {shape} * {rhs_shape} is unsupported")
            y, clip, flags = self.fused_activation(y, MUL)
            sx,zx = self.domain(left)
            sr,zr = self.domain(right)
            sy,zy = self.calibration(y)
            bound = max(abs(-128-zx),abs(127-zx))*max(abs(-128-zr),abs(127-zr))
            m,s = fixed_ratio(sx*sr/sy,bound)
            self.emit(MUL,left,y,shape,domain=(sy,zy),rhs=right,scales=(m,s,mode,0),
                      clip=clip,flags=flags)
        else:
            raise ValueError("Only dynamic ADD and MUL are supported")

    def unary(self, node, y):
        x = node.input[0]
        shape = self.shape(y)
        if self.shape(x) != shape:
            raise ValueError("Unary operator changes tensor shape")
        a = attrs(node)
        kind = node.op_type
        if kind == 'Sigmoid' and self.use[y] == 1 and y in self.consumers:
            index = self.consumers[y][0]
            consumer = self.nodes[index]
            if (consumer.domain in ('','ai.onnx') and consumer.op_type == 'Mul' and len(consumer.input) == 2 and
                    len(consumer.output)==1 and
                    set(consumer.input) == {x, y} and self.shape(consumer.output[0]) == shape):
                # x * sigmoid(x) is a single pointwise function. Quantize it
                # directly from x to the calibrated output using one LUT.
                self.lookup(x,consumer.output[0],shape,
                            lambda v:v/(1+np.exp(-np.clip(v,-80,80))))
                self.skip.add(index)
                return
        if kind in ('Relu','Clip'):
            limits = self.clip_limits(node)
            domain = self.calibration(y)
            if domain == self.domain(x):
                self.emit(CLIP,x,y,shape,domain=domain,clip=self.clip_codes(limits,domain))
            else:
                self.lookup(x,y,shape,lambda v:np.clip(v,*limits),domain)
            return
        operations = {'Sigmoid':lambda v:1/(1+np.exp(-np.clip(v,-80,80))),
                      'Tanh':np.tanh,
                      'HardSigmoid':lambda v:np.clip(float(a.get('alpha',.2))*v+float(a.get('beta',.5)),0,1),
                      'HardSwish':lambda v:v*np.clip(v/6+.5,0,1),
                      'LeakyRelu':lambda v:np.where(v>=0,v,v*float(a.get('alpha',.01))),
                      'Abs':np.abs,'Neg':np.negative}
        self.lookup(x,y,shape,operations[kind])

    def pool(self, node, y):
        a = attrs(node)
        x = node.input[0]
        ih,iw,ci = self.dims(x)
        oh,ow,co = logical_dims(self.shape(y))
        if ci != co or len(self.shape(x)) != 4:
            raise ValueError("Pooling requires NCHW with unchanged channels")
        if node.op_type in ('GlobalAveragePool','ReduceMean'):
            if node.op_type == 'ReduceMean':
                axes = a.get('axes',None)
                if len(node.input)>1 and node.input[1]:
                    axes = self.constant(node.input[1]).reshape(-1)
                if axes is None or len(axes)!=2 or any(not -4<=i<4 for i in axes) or {int(i)%4 for i in axes}!={2,3}:
                    raise ValueError("ReduceMean supports only axes H,W")
            if (oh,ow)!=(1,1):
                raise ValueError("GAP must produce 1x1")
            self.emit(GAP,x,y,self.shape(y),domain=self.domain(x))
            return
        kernel = list(a.get('kernel_shape',[]))
        strides = list(a.get('strides',[1,1]))
        if len(kernel)!=2 or min(kernel)<1 or len(strides)!=2 or strides[0]!=strides[1] or strides[0] not in (1,2):
            raise ValueError("Pooling requires static 2D kernel with equal strides 1 or 2")
        if int(a.get('ceil_mode',0)) or list(a.get('dilations',[1,1]))!=[1,1] or int(a.get('storage_order',0)):
            raise ValueError("Pooling ceil_mode, dilation or storage_order unsupported")
        stride = strides[0]
        kh,kw = kernel
        pads = pad_for_window(a,ih,iw,oh,ow,kh,kw,stride)
        check_window(ih,iw,oh,ow,kh,kw,stride,pads)
        if node.op_type=='AveragePool' and int(a.get('count_include_pad',0)) and any(pads):
            raise ValueError("AVGPOOL excludes padded samples; count_include_pad unsupported with padding")
        if node.op_type=='AveragePool' and (kh,kw)==(ih,iw) and (oh,ow)==(1,1) and not any(pads):
            self.emit(GAP,x,y,self.shape(y),domain=self.domain(x))
            return
        if kh>5 or kw>5 or max(pads)>2 or max(pads[:2])>=kh or max(pads[2:])>=kw or max(oh,ow)>224:
            raise ValueError("Pool kernel/pads/output exceed local pooling constraints")
        code = MAXPOOL if node.op_type=='MaxPool' else AVGPOOL
        self.emit(code,x,y,self.shape(y),domain=self.domain(x),stride=stride,pads=pads,
                  scales=(kw|(kh<<8),0,0,0))

    def concat(self, node, y):
        shape = self.shape(y)
        axis = int(attrs(node).get('axis',1))
        if not -len(shape)<=axis<len(shape) or axis % len(shape) != 1 or len(node.input)<2:
            raise ValueError("Concat supports channel axis only")
        oh,ow,co = logical_dims(shape)
        domain = self.calibration(y)
        x = self.requant(node.input[0],domain)
        h,w,c = self.dims(x)
        if (h,w)!=(oh,ow):
            raise ValueError("Concat spatial dimensions differ")
        for i,r in enumerate(node.input[1:],start=1):
            rhs = self.requant(r,domain)
            rh,rw,rc = self.dims(rhs)
            if (rh,rw)!=(h,w) or rc%4:
                raise ValueError("Concat requires matching spatial dimensions and aligned input channels")
            c += rc
            last = i==len(node.input)-1
            target = y if last else self.name('concat')
            merged_shape = shape if last else ((1,c,h,w) if len(shape)==4 else (1,c))
            if last and c!=co:
                raise ValueError("Concat output channels do not match input sum")
            self.emit(CONCAT,x,target,merged_shape,domain=domain,rhs=rhs)
            x = target

    def slice(self, node, y):
        x = node.input[0]
        shape = self.shape(x)
        a = attrs(node)
        def field(index, key, default=None):
            if len(node.input)>index and node.input[index]:
                return self.constant(node.input[index]).reshape(-1).tolist()
            return a.get(key, default)
        starts = field(1,'starts')
        ends = field(2,'ends')
        axes = field(3,'axes',list(range(len(starts))) if starts is not None else [])
        steps = field(4,'steps',[1])
        if (starts is None or ends is None or len(starts)!=1 or len(ends)!=1 or
                len(axes)!=1 or not -len(shape)<=axes[0]<len(shape) or axes[0]%len(shape)!=1 or list(steps)!=[1]):
            raise ValueError("Slice supports a single static channel axis with step 1")
        h,w,ci = self.dims(x)
        start,end,_ = slice(int(starts[0]),int(ends[0]),1).indices(ci)
        oh,ow,co = logical_dims(self.shape(y))
        if (h,w)!=(oh,ow) or co!=end-start or start%4 or co%4:
            raise ValueError("Slice requires aligned contiguous channels and unchanged spatial dimensions")
        self.emit(SLICE,x,y,self.shape(y),domain=self.domain(x),scales=(start,0,0,0))

    def split(self, node):
        x = node.input[0]
        shape = self.shape(x)
        axis = int(attrs(node).get('axis',0))
        if not -len(shape)<=axis<len(shape) or axis%len(shape)!=1:
            raise ValueError("Split supports a static channel axis only")
        h,w,ci = self.dims(x)
        sizes = []
        for target in node.output:
            oh,ow,co = logical_dims(self.shape(target))
            if (oh,ow)!=(h,w) or co%4:
                raise ValueError("Split outputs require aligned channels and matching spatial dimensions")
            sizes.append(co)
        declared = attrs(node).get('split',None)
        if len(node.input)>1 and node.input[1]:
            declared = self.constant(node.input[1]).reshape(-1).tolist()
        if declared is None:
            outputs = len(sizes)
            if attrs(node).get('num_outputs') is not None:
                if int(attrs(node)['num_outputs']) != outputs:
                    raise ValueError("Split num_outputs does not match graph outputs")
                chunk=(ci+outputs-1)//outputs
                declared=[chunk]*(outputs-1)+[ci-chunk*(outputs-1)]
            else:
                if ci%outputs:
                    raise ValueError("Implicit equal Split requires divisible channels")
                declared=[ci//outputs]*outputs
        if sum(sizes)!=ci or list(declared)!=sizes:
            raise ValueError("Split sizes do not match the static shapes")
        offset = 0
        for target,size in zip(node.output,sizes):
            self.emit(SLICE,x,target,self.shape(target),domain=self.domain(x),scales=(offset,0,0,0))
            offset += size

    def resize(self, node, y):
        x = node.input[0]
        ih,iw,ci = self.dims(x)
        oh,ow,co = logical_dims(self.shape(y))
        a = attrs(node)
        method = a.get('mode', b'nearest')
        linear = method == b'linear' and self.window_fast
        if node.op_type!='Resize' or (method != b'nearest' and not linear) or (oh,ow,co)!=(2*ih,2*iw,ci):
            raise ValueError("Resize requires exact 2x NCHW, linear mode needs target p2_p2, p2_p3 or p2_p4")
        if linear and iw * (ci // 4) > 2047:
            raise ValueError("BILINEAR2 row exceeds 2047 words")
        mode = a.get('coordinate_transformation_mode',b'half_pixel')
        nearest = a.get('nearest_mode',b'round_prefer_floor')
        if linear:
            if mode != b'asymmetric' or a.get('keep_aspect_ratio_policy', b'stretch') != b'stretch':
                raise ValueError("BILINEAR2 requires asymmetric coordinates and stretch")
        elif not ((mode==b'asymmetric' and nearest==b'floor') or
                (mode in (b'half_pixel',b'pytorch_half_pixel') and nearest in (b'round_prefer_floor',b'round_prefer_ceil'))):
            raise ValueError("Resize coordinate/rounding mode does not equal RTL replication")
        if len(self.shape(x))!=4 or int(a.get('antialias',0)) or a.get('exclude_outside',0):
            raise ValueError("Unsupported Resize attributes")
        # Explicitly verify static scales or sizes, including the N/C axes.
        # A shape annotation alone is not proof of a constant resize.
        axes = list(a.get('axes',[0,1,2,3]))
        if len(set(axes))!=len(axes) or any(not -4<=axis<4 for axis in axes):
            raise ValueError("Invalid Resize axes")
        axes = [axis%4 for axis in axes]
        if len(set(axes))!=len(axes):
            raise ValueError("Repeated Resize axes")
        source_shape = self.shape(x)
        target_shape = self.shape(y)
        if any(source_shape[i]!=target_shape[i] for i in range(4) if i not in axes):
            raise ValueError("Resize changes an unlisted axis")
        sizes = self.constant(node.input[3]).reshape(-1) if len(node.input)>3 and node.input[3] else []
        scales = self.constant(node.input[2]).reshape(-1) if len(node.input)>2 and node.input[2] else []
        if len(sizes) and not len(scales):
            if list(sizes)!=[target_shape[axis] for axis in axes]:
                raise ValueError("Resize size does not match static output")
        elif len(scales) and not len(sizes):
            if list(scales)!=[target_shape[axis]/source_shape[axis] for axis in axes]:
                raise ValueError("Resize scales must be exact 2x spatial, 1x elsewhere")
        else:
            raise ValueError("Resize requires a constant sizes or scales input")
        self.emit(BILINEAR2 if linear else UP2,x,y,self.shape(y),domain=self.domain(x))

    def cpu_resize(self,node,y,reason):
        x = node.input[0]
        source,target = self.shape(x),self.shape(y)
        ih,iw,ci = self.cpu_dims(x)
        oh,ow,co = logical_dims(target,cpu=True)
        if len(source)!=4 or len(target)!=4 or ci!=co:
            raise ValueError("CPU Resize requires static NCHW and unchanged channels")
        opset = next((o.version for o in self.model.opset_import if not o.domain),13)
        if opset<11:
            raise ValueError("CPU Resize requires ONNX opset 11 or newer")
        a = attrs(node)
        mode = a.get('mode',b'nearest')
        coordinate = a.get('coordinate_transformation_mode',b'half_pixel')
        coordinates = {b'half_pixel':0,b'align_corners':1,b'asymmetric':2,b'pytorch_half_pixel':3}
        nearest_modes = {b'floor':0,b'ceil':1,b'round_prefer_floor':2,b'round_prefer_ceil':3}
        if mode not in (b'linear',b'nearest') or coordinate not in coordinates:
            raise ValueError("CPU Resize supports only linear/nearest and registered coordinate transforms")
        if a.get('antialias',0) or a.get('exclude_outside',0) or a.get('keep_aspect_ratio_policy',b'stretch')!=b'stretch':
            raise ValueError("CPU Resize does not support antialias, exclude_outside or aspect-ratio policy")
        nearest = a.get('nearest_mode',b'round_prefer_floor')
        if mode==b'nearest' and nearest not in nearest_modes:
            raise ValueError("Unsupported CPU Resize nearest_mode")
        axes = list(a.get('axes',[0,1,2,3]))
        if not axes or any(not -4<=axis<4 for axis in axes):
            raise ValueError("Invalid CPU Resize axes")
        axes = [axis%4 for axis in axes]
        if len(set(axes))!=len(axes) or any(source[i]!=target[i] for i in range(4) if i not in axes):
            raise ValueError("CPU Resize changes unlisted axes or repeats an axis")
        sizes = self.int_vector(node.input[3]) if len(node.input)>3 and node.input[3] else []
        scales = self.constant(node.input[2]) if len(node.input)>2 and node.input[2] else np.array([])
        if scales.ndim!=1 or scales.dtype.kind!='f':
            raise ValueError("CPU Resize scales must be a static float vector")
        if len(sizes) and not len(scales):
            if sizes!=[target[axis] for axis in axes]:
                raise ValueError("CPU Resize size does not match inferred static output")
        elif len(scales) and not len(sizes):
            # TNHY stores dimensions, so even a rounded floating ratio may
            # change a nearest-neighbor boundary. Check the supplied scales
            # as exact binary rationals instead of rounding the inferred ratio.
            def exact_scale(value, axis):
                numerator, denominator = float(value).as_integer_ratio()
                return numerator*source[axis] == denominator*target[axis]
            if (len(scales)!=len(axes) or not np.isfinite(scales).all() or
                    not all(exact_scale(value,axis) for value,axis in zip(scales,axes))):
                raise ValueError("CPU Resize requires scales equal to the exact output/input ratio")
        else:
            raise ValueError("CPU Resize requires exactly one static sizes/scales input")
        code = CPU_RESIZE_LINEAR if mode==b'linear' else CPU_RESIZE_NEAREST
        rounding = nearest_modes[nearest] if mode==b'nearest' else 0
        self.emit_cpu(code,node,x,y,reason,scales=(coordinates[coordinate],rounding,0,0))

    def cpu_pad(self,node,y,reason):
        x = node.input[0]
        source,target = self.shape(x),self.shape(y)
        a = attrs(node)
        if len(source)!=4 or len(target)!=4 or a.get('mode',b'constant')!=b'constant':
            raise ValueError("CPU Pad requires rank-4 NCHW and constant mode")
        pads = self.int_vector(node.input[1]) if len(node.input)>1 and node.input[1] else a.get('pads')
        axes = self.int_vector(node.input[3]) if len(node.input)>3 and node.input[3] else [0,1,2,3]
        if pads is None or len(pads)!=2*len(axes) or not axes or any(not -4<=axis<4 for axis in axes):
            raise ValueError("CPU Pad requires static pads and axes")
        axes=[axis%4 for axis in axes]
        if len(set(axes))!=len(axes) or min(pads)<0 or max(pads)>255:
            raise ValueError("CPU Pad requires unique axes and nonnegative uint8 padding")
        before,after=[0]*4,[0]*4
        for axis,lo,hi in zip(axes,pads[:len(axes)],pads[len(axes):]):
            before[axis],after[axis]=lo,hi
        if any(before[:2]+after[:2]) or tuple(n+b+e for n,b,e in zip(source,before,after))!=target:
            raise ValueError("CPU Pad supports spatial padding only")
        value = float(self.constant(node.input[2]).item()) if len(node.input)>2 and node.input[2] else float(a.get('value',0.0))
        scale,zero = self.domain(x)
        low,high = (-128-zero)*scale,(127-zero)*scale
        tolerance = np.finfo(np.float32).eps*max(abs(low),abs(high))
        if not math.isfinite(value) or value<low-tolerance or value>high+tolerance:
            raise ValueError("CPU Pad constant is outside the source INT8 quantization domain")
        quantized = int(quantize_activation(value,scale,zero))
        self.emit_cpu(CPU_PAD,node,x,y,reason,pads=(before[2],after[2],before[3],after[3]),clip=(quantized,127))

    def cpu_sub(self,node,y,reason):
        left,right = node.input
        if self.shape(left)!=self.shape(y) or self.shape(right)!=self.shape(y):
            raise ValueError("CPU Sub requires two equal-shaped activation inputs")
        sx,zx = self.domain(left)
        sr,zr = self.domain(right)
        sy,zy = self.calibration(y)
        bx,br = max(abs(-128-zx),abs(127-zx)),max(abs(-128-zr),abs(127-zr))
        lm,ls=fixed_ratio(sx/sy,bx)
        rm,rs=fixed_ratio(sr/sy,br)
        if math.ceil(bx*lm/(1<<ls))+math.ceil(br*rm/(1<<rs))>MAX_I32-128:
            raise ValueError("CPU Sub requantization may overflow signed INT32")
        self.emit_cpu(CPU_SUB,node,left,y,reason,rhs=right,domain=(sy,zy),scales=(lm,ls,rm,rs))

    def cpu_transpose(self,node,y,reason):
        x=node.input[0]
        source,target=self.shape(x),self.shape(y)
        perm=list(attrs(node).get('perm',range(len(source)-1,-1,-1)))
        if (len(source)!=4 or len(target)!=4 or len(perm)!=4 or sorted(perm)!=list(range(4)) or
                perm[0]!=0 or tuple(source[i] for i in perm)!=target):
            raise ValueError("CPU Transpose requires rank-4, a complete permutation and unchanged batch axis")
        packed=sum(axis<<(8*i) for i,axis in enumerate(perm))
        self.emit_cpu(CPU_TRANSPOSE,node,x,y,reason,scales=(packed,0,0,0))

    def cpu_pool(self,node,y,reason):
        a=attrs(node)
        x=node.input[0]
        ih,iw,ci=self.cpu_dims(x)
        oh,ow,co=logical_dims(self.shape(y),cpu=True)
        if len(self.shape(x))!=4 or len(self.shape(y))!=4 or ci!=co:
            raise ValueError("CPU Pool requires rank-4 NCHW and unchanged channels")
        kernel=list(a.get('kernel_shape',[]))
        strides=list(a.get('strides',[1,1]))
        if (len(kernel)!=2 or len(strides)!=2 or
                not all(1<=value<=255 for value in kernel+strides)):
            raise ValueError("CPU Pool requires static uint8 kernel and stride on both axes")
        if a.get('ceil_mode',0) or list(a.get('dilations',[1,1]))!=[1,1] or a.get('storage_order',0):
            raise ValueError("CPU Pool supports floor geometry, unit dilation and default storage_order")
        kh,kw=kernel
        sh,sw=strides
        if a.get('auto_pad') in (b'SAME_UPPER',b'SAME_LOWER') and (oh,ow)!=((ih+sh-1)//sh,(iw+sw-1)//sw):
            raise ValueError("CPU Pool SAME padding output must be the ceil of input/stride")
        pads=pad_for_window(a,ih,iw,oh,ow,kh,kw,sh,stride_w=sw)
        check_window(ih,iw,oh,ow,kh,kw,sh,pads,stride_w=sw)
        if max(pads)>255 or max(pads[:2])>=kh or max(pads[2:])>=kw:
            raise ValueError("CPU Pool pads must be uint8 and smaller than the kernel")
        include=int(a.get('count_include_pad',0))
        average=node.op_type=='AveragePool'
        if include not in (0,1) or (not average and include):
            raise ValueError("Invalid count_include_pad")
        code=CPU_AVGPOOL if average else CPU_MAXPOOL
        self.emit_cpu(code,node,x,y,reason,pads=pads,scales=(kw|(kh<<8),sw|(sh<<8),0,include))

    def cpu_fallback(self,node,reason):
        if node.domain not in ('','ai.onnx') or len([n for n in node.output if n])!=1 or not node.output[0]:
            raise ValueError("CPU fallback requires a registered single-output ONNX operator")
        y=node.output[0]
        if node.op_type=='Resize':
            self.cpu_resize(node,y,reason)
        elif node.op_type=='Pad':
            self.cpu_pad(node,y,reason)
        elif node.op_type=='Sub':
            self.cpu_sub(node,y,reason)
        elif node.op_type=='Transpose':
            self.cpu_transpose(node,y,reason)
        elif node.op_type in ('MaxPool','AveragePool'):
            self.cpu_pool(node,y,reason)
        else:
            raise ValueError("Operator has no registered CPU fallback")

    def softmax(self, node, y):
        x = node.input[0]
        h,w,c = self.dims(x)
        shape = self.shape(x)
        # Opset 13+ defaults to last axis; earlier versions default to 1.
        opset = next((o.version for o in self.model.opset_import if not o.domain), 13)
        axis = int(attrs(node).get('axis',-1 if opset>=13 else 1))
        if (h,w)!=(1,1) or shape!=self.shape(y) or not -len(shape)<=axis<len(shape) or axis%len(shape)!=1:
            raise ValueError("Softmax supports only class/channel axis of a 1x1 or NC vector")
        sx,_ = self.domain(x)
        table = round_away((1<<20)*np.exp(-np.arange(256,dtype=np.float64)*sx)).astype('<u4')
        self.emit(SOFTMAX,x,y,self.shape(y),domain=(1/256,-128),table=table.tobytes())

    def lower(self, *, fuse_residuals=True):
        if self.hybrid:
            from .backend import _validate_step, _validate_cpu_step
        for i,node in enumerate(self.nodes):
            if i in self.skip:
                continue
            kind = node.op_type
            name = node.name or f'node {i}'
            count_before = len(self.steps)
            fallback = self.hybrid and kind in CPU_FALLBACKS and node.domain in ('','ai.onnx')
            if fallback:
                # A capability failure may occur after emitting intermediates.
                # The NPU attempt only appends steps and adds tensor/alias data.
                snapshot = len(self.steps),self.tensors.copy(),self.alias.copy(),self.skip.copy(),self.serial
            try:
                if node.domain not in ('','ai.onnx'):
                    raise ValueError(f"Unsupported operator domain {node.domain}")
                if kind=='Constant':
                    # The frontend may retain constant attributes as initializer-like nodes.
                    if len(node.output)==1 and node.output[0] in self.constants:
                        continue
                    raise ValueError("Constant node must be folded into an initializer")
                if kind=='Split':
                    self.split(node)
                    if self.hybrid:
                        for step in self.steps[count_before:]:
                            _validate_step(step,self.tensors)
                    continue
                if len([name for name in node.output if name])!=1 or not node.output[0]:
                    raise ValueError("Only single-output operators supported")
                y = node.output[0]
                if kind=='Conv':
                    self.conv(node,y)
                elif kind in ('Gemm','MatMul'):
                    self.fc(node,y)
                elif kind in ('Add','Mul','Sub','Div') or (self.p7 and kind in ('Min','Max')):
                    self.binary(node,y)
                elif kind in ('Relu','Clip','Sigmoid','Tanh','HardSigmoid','HardSwish','LeakyRelu','Abs','Neg'):
                    self.unary(node,y)
                elif kind in ('GlobalAveragePool','ReduceMean','AveragePool','MaxPool'):
                    self.pool(node,y)
                elif kind=='Concat':
                    self.concat(node,y)
                elif kind=='Slice':
                    self.slice(node,y)
                elif kind=='Resize':
                    self.resize(node,y)
                elif kind=='Softmax':
                    self.softmax(node,y)
                elif kind in ('Identity','Flatten','Reshape'):
                    source = self.physical(node.input[0])
                    source_shape = self.shape(node.input[0])
                    target_shape = self.shape(y)
                    if kind=='Reshape':
                        if len(node.input)<2 or not node.input[1]:
                            raise ValueError("Reshape requires a constant shape input")
                        specification = self.constant(node.input[1])
                        if specification.ndim!=1 or specification.dtype.kind not in 'iu':
                            raise ValueError("Reshape shape must be a static integer vector")
                        desired = list(map(int,specification))
                        for j,v in enumerate(desired):
                            if v==0 and not attrs(node).get('allowzero',0):
                                if j>=len(source_shape):
                                    raise ValueError("Reshape zero index exceeds source rank")
                                desired[j] = source_shape[j]
                        if desired.count(-1)>1 or any(v< -1 or v==0 for v in desired):
                            raise ValueError("Invalid Reshape dimensions")
                        if -1 in desired:
                            known = math.prod(v for v in desired if v!=-1)
                            total = math.prod(source_shape)
                            if total%known:
                                raise ValueError("Reshape inferred dimension is not integral")
                            desired[desired.index(-1)] = total//known
                        if tuple(desired)!=target_shape or math.prod(desired)!=math.prod(source_shape):
                            raise ValueError("Reshape shape input disagrees with inferred static shape")
                    if kind != 'Identity' and source_shape != target_shape:
                        if (logical_dims(source_shape,cpu=self.hybrid)!=logical_dims(target_shape,cpu=self.hybrid) or
                                logical_dims(source_shape,cpu=self.hybrid)[:2]!=(1,1)):
                            raise ValueError("Flatten/Reshape requires layout-preserving 1x1 NCHW and NC")
                    if kind=='Identity' and source_shape!=target_shape:
                        raise ValueError("Identity changes shape")
                    self.alias[y] = source
                else:
                    raise ValueError(f"No TinyNPU opcode for {kind}" if fallback else "Unsupported operator; no silent CPU fallback")
                if self.hybrid:
                    for step in self.steps[count_before:]:
                        _validate_step(step,self.tensors)
            except (ValueError, KeyError, IndexError, TypeError, FloatingPointError, OverflowError) as exc:
                # Fallback is opt-in and limited to operators with a dedicated
                # CPU ABI. Revalidate their full semantic constraints.
                if fallback and isinstance(exc,ValueError):
                    count,self.tensors,self.alias,self.skip,self.serial=snapshot
                    del self.steps[count:]
                    try:
                        self.cpu_fallback(node,str(exc))
                        for step in self.steps[count:]:
                            _validate_cpu_step(step,self.tensors)
                    except (ValueError, KeyError, IndexError, TypeError, FloatingPointError, OverflowError) as cpu_exc:
                        raise ValueError(f"{name} ({kind}): NPU: {exc}; CPU: {cpu_exc}") from cpu_exc
                    continue
                raise ValueError(f"{name} ({kind}): {exc}") from exc
        if not self.steps:
            raise ValueError("Model does not contain executable TinyNPU instructions")
        output_names = [self.physical(name) for name in self.outputs]
        if fuse_residuals:
            if self.p7:
                from .p7_schedule import schedule_residuals
                self.steps = schedule_residuals(self.steps, self.tensors, output_names)
            else:
                self.fuse_residuals(output_names)
        if self.steps[0]['x'] != self.input:
            raise ValueError("Initial TinyNPU instruction must consume the runtime input")
        return self.steps,self.tensors,self.input,output_names

    def fuse_residuals(self, outputs):
        """Preserve the MAC quantizer and both ADD scales, including reversed operands."""
        eligible = (CONV3, PW, DW, DENSE3, DW5) if self.p6 else (PW,)
        uses = Counter(name for step in self.steps for name in (step['x'],step['rhs']) if name is not None)
        uses.update(outputs)
        fused = []
        for current in self.steps:
            previous = fused[-1] if fused else None
            if (previous is None or previous.get('device','npu')!='npu' or current.get('device','npu')!='npu' or
                    previous['code'] not in eligible or previous['flags'] & ~F_WINDOW or
                    current['code']!=ADD or current['flags'] & ~F_RELU or
                    uses[previous['y']]!=1 or previous['y'] not in (current['x'],current['rhs'])):
                fused.append(current)
                continue
            if previous['y']==current['x']:
                rhs = current['rhs']
                scales = current['scales']
            else:
                rhs = current['x']
                lm,ls,rm,rs = current['scales']
                scales = rm,rs,lm,ls
            intermediate = previous['y']
            previous.update(y=current['y'],rhs=rhs,zy=current['zy'],zr=self.domain(rhs)[1],
                            flags=previous['flags'] | F_ADD | current['flags'],clip=current['clip'],
                            scales=scales,fused_intermediate=intermediate,
                            mid_scale=self.domain(intermediate)[0])
        self.steps = fused


def lower(model, ranges, *, fuse_residuals=True, hybrid=False, window_fast=False, p6=False, p7=False):
    """Return instructions, physical tensor metadata, input and output names."""
    return Lowering(model,ranges,hybrid=hybrid,window_fast=window_fast,p6=p6,p7=p7).lower(
        fuse_residuals=fuse_residuals)
