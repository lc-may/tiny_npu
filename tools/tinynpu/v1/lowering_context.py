"""Per-graph lowering state. Track logical ONNX tensors separately from NHWC4 storage."""

import math

import numpy as np

from .abi import (
    ADD,
    CLIP,
    CONCAT,
    CONV3,
    CONVOLUTIONS,
    DW,
    DW5,
    EW,
    F_RELU,
    FC,
    LUT,
    MUL,
    SOFTMAX,
    align4,
)
from .frontend import initializers, shapes
from .geometry import attrs, logical_dims
from .quantization import affine_range, clip_codes, quantize_activation


def _pad_channels(code, ci, co, weights, qparams, weight_scales):
    """Convert logical channel counts to wire dimensions, padding only weights.

    The last NHWC4 input word may contain nonzero LUT results in unused lanes.
    Zero the corresponding input weights at every tap to isolate valid channels.
    """
    ic = ci if code in (CONV3, SOFTMAX) else align4(ci)
    oc = co if code in (FC, SOFTMAX) else align4(co)
    if code == CONCAT and ci != ic:
        raise ValueError("Concat cannot insert channel padding between operands")
    if weights is not None and (ic != ci or oc != co):
        if ic != ci and code not in (DW, DW5):
            taps = weights.reshape(co, -1, ci)
            weights = np.pad(taps, ((0, 0), (0, 0), (0, ic - ci))).reshape(co, -1)
        if oc != co:
            weights = np.pad(weights, ((0, oc - co), (0, 0)))
            qparams = np.pad(qparams, ((0, oc - co), (0, 0)))
            weight_scales = np.pad(weight_scales, (0, oc - co), constant_values=1.0)
    return ic, oc, weights, qparams, weight_scales


class LoweringContext:
    """Own the tensor map, single-use analysis and ordered IR for one graph."""

    def __init__(self, model, ranges, *, hybrid):
        self.opset = next((o.version for o in model.opset_import if not o.domain), 13)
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
        # Multiple uses or a graph output make fusion unsafe. Keep the unique
        # consumer's index only while the tensor is exclusively used by it.
        self.single_consumer = dict.fromkeys(self.outputs)
        for i, node in enumerate(self.nodes):
            for name in node.input:
                if name:
                    self.single_consumer[name] = i if name not in self.single_consumer else None
        self.skip = set()
        inputs = [v.name for v in model.graph.input if v.name not in self.constants]
        if len(inputs) != 1:
            raise ValueError("TinyNPU supports a single runtime input")
        self.input = inputs[0]
        self.register(self.input, self.shape(self.input))

    def shape(self, name):
        if name not in self.shapes:
            raise ValueError(f"Missing static shape for {name}")
        return self.shapes[name]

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
        logical_dims(shape, cpu=self.hybrid)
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
        return t["scale"], t["zero"]

    def dims(self, name):
        return logical_dims(self.tensors[self.physical(name)]["shape"])

    def cpu_dims(self, name):
        return logical_dims(self.tensors[self.physical(name)]["shape"], cpu=True)

    def constant(self, name):
        if name not in self.constants:
            raise ValueError(f"Expected static initializer for {name}")
        return np.asarray(self.constants[name])

    def emit(
        self,
        code,
        x,
        y,
        shape,
        *,
        domain=None,
        rhs=None,
        stride=1,
        pads=(0, 0, 0, 0),
        clip=(-128, 127),
        flags=0,
        scales=(0, 0, 0, 0),
        weights=None,
        qparams=None,
        table=None,
        mid_zero=None,
        weight_scales=None,
    ):
        """Emit one NPU operation, keeping the logical output shape for later consumers."""
        x = self.physical(x)
        rhs = self.physical(rhs) if rhs is not None else None
        ih, iw, ci = self.dims(x)
        oh, ow, co = logical_dims(shape)
        if ih > 224 or iw > 224:
            raise ValueError("Input height and width must be <=224 per descriptor")
        ci, co, weights, qparams, weight_scales = _pad_channels(code, ci, co, weights, qparams, weight_scales)
        _, zx = self.domain(x)
        _, zr = self.domain(rhs) if rhs is not None else (0, 0)
        self.register(y, shape, domain)
        _, zy = self.domain(y)
        if mid_zero is None:
            mid_zero = zx if code in (ADD, CLIP) else zy
        self.steps.append(
            dict(
                code=code,
                x=x,
                y=y,
                rhs=rhs,
                hin=ih,
                win=iw,
                cin=ci,
                cout=co,
                hout=oh,
                wout=ow,
                stride=stride,
                pads=tuple(pads),
                zx=zx,
                zm=mid_zero,
                zr=zr,
                zy=zy,
                clip=tuple(clip),
                flags=flags,
                scales=tuple(scales),
                weights=weights,
                qparams=qparams,
                table=table,
                weight_scales=weight_scales,
            )
        )

    def emit_cpu(
        self,
        code,
        node,
        x,
        y,
        reason,
        *,
        rhs=None,
        domain=None,
        pads=(0, 0, 0, 0),
        clip=(-128, 127),
        scales=(0, 0, 0, 0),
    ):
        """Record a TNHY CPU stage with its original ONNX shape and fallback reason."""
        x = self.physical(x)
        rhs = self.physical(rhs) if rhs is not None else None
        shape = self.shape(y)
        ih, iw, ci = self.cpu_dims(x)
        oh, ow, co = logical_dims(shape, cpu=True)
        _, zx = self.domain(x)
        _, zr = self.domain(rhs) if rhs is not None else (0, 0)
        self.register(y, shape, domain if domain is not None else self.domain(x))
        _, zy = self.domain(y)
        self.steps.append(
            dict(
                device="cpu",
                code=code,
                cpu_op=node.op_type,
                fallback_reason=reason,
                x=x,
                y=y,
                rhs=rhs,
                hin=ih,
                win=iw,
                cin=ci,
                cout=co,
                hout=oh,
                wout=ow,
                stride=1,
                pads=tuple(pads),
                zx=zx,
                zm=zx,
                zr=zr,
                zy=zy,
                clip=tuple(clip),
                flags=0,
                scales=tuple(scales),
                weights=None,
                qparams=None,
                table=None,
                weight_scales=None,
            )
        )

    def int_vector(self, name):
        value = self.constant(name)
        if value.ndim != 1 or value.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a static integer vector")
        return list(map(int, value))

    def lookup(self, x, y, shape, operation, domain=None):
        domain = domain if domain is not None else self.calibration(y)
        sx, zx = self.domain(x)
        sy, zy = domain
        values = (np.arange(256, dtype=np.uint8).view(np.int8).astype(np.float64) - zx) * sx
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            converted = operation(values)
        table = quantize_activation(converted, sy, zy).tobytes()
        self.emit(LUT, x, y, shape, domain=domain, table=table)

    def requant(self, name, domain):
        if self.domain(name) == domain:
            return self.physical(name)
        target = self.name("requant")
        self.lookup(name, target, self.tensors[self.physical(name)]["shape"], lambda v: v, domain)
        return target

    def clip_limits(self, node):
        a = attrs(node)
        if node.op_type == "Relu":
            return 0.0, math.inf
        low = float(a.get("min", -math.inf))
        high = float(a.get("max", math.inf))
        if len(node.input) > 1 and node.input[1]:
            low = float(self.constant(node.input[1]).reshape(-1).item())
        if len(node.input) > 2 and node.input[2]:
            high = float(self.constant(node.input[2]).reshape(-1).item())
        if math.isnan(low) or math.isnan(high) or low > high:
            raise ValueError("Invalid Clip bounds")
        return low, high

    def fused_activation(self, y, code):
        """Fold a sole Relu/Clip consumer without crossing a graph output."""
        supported = code in (*CONVOLUTIONS, ADD, MUL, FC, EW)
        index = self.single_consumer.get(y)
        if not supported or index is None:
            return y, (-128, 127), 0
        act = self.nodes[index]
        if (
            act.domain not in ("", "ai.onnx")
            or act.op_type not in ("Relu", "Clip")
            or act.input[0] != y
            or len(act.output) != 1
        ):
            return y, (-128, 127), 0
        target = act.output[0]
        if self.shape(y) != self.shape(target):
            raise ValueError("Activation changes shape")
        clip = clip_codes(self.clip_limits(act), self.calibration(target))
        self.skip.add(index)
        return target, clip, F_RELU
