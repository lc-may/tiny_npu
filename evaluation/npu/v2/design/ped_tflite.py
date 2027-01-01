"""Export the trained ped035 integer detector to a TFLite graph for Vela.

Run from the repository root in the U55 environment:
    ~/fpga-tools/tn-u55-5.3.0/bin/python -B -m evaluation.npu.v2.design.ped_tflite

build() returns TFL3 bytes. The input is INT8 RGB [1,224,224,3], scale 1/128
after subtracting 128 from uint8. Output head8/head16/head32 retain all
20 physical channels, even the two the host decoder ignores. This is a
matched-weight comparison, not a claim of bit-identical quantized kernels.
LOGISTIC quantizes its sigmoid to 1/256 before MUL. TinyNPU rounds the
combined SiLU directly. TFLite also uses its own integer requantization.
The graph ends at the three raw logits arrays, before decode and NMS.
"""

from collections import Counter
import hashlib
from importlib import import_module
import json
from pathlib import Path
from struct import Struct

import flatbuffers
import numpy as np
from ethosu.vela.tflite.ActivationFunctionType import ActivationFunctionType
from ethosu.vela.tflite.BuiltinOperator import BuiltinOperator
from ethosu.vela.tflite.BuiltinOptions import BuiltinOptions
from ethosu.vela.tflite.Padding import Padding
from ethosu.vela.tflite.TensorType import TensorType

ROOT = Path(__file__).resolve().parents[4]
MODEL = ROOT / "evaluation/npu/yolo/ped035"
OUT = ROOT / "work/npu_v2/ped_export/ped035.tflite"
BASE = 0x30000000
DESC = Struct("<16I")
OPCODES = dict(CONV3=1, PW=2, DW=3, UP2=8, CONCAT=9, MAX5=11, SILU=13, DENSE3=14)
VERSIONS = {
    "AVERAGE_POOL_2D": 2,
    "CONV_2D": 3,
    "DEPTHWISE_CONV_2D": 3,
    "ADD": 2,
    "LOGISTIC": 2,
    "MUL": 2,
    "PAD": 2,
    "MAX_POOL_2D": 2,
    "CONCATENATION": 2,
    "RESIZE_NEAREST_NEIGHBOR": 2,
}


class Graph:
    """Minimal schema writer using the FlatBuffer bindings bundled with Vela."""

    def __init__(self):
        self.b = flatbuffers.Builder(512 * 1024)
        self.tensors = []
        self.buffers = [self.make("Buffer")]
        self.operators = []
        self.opcodes = {}

    def make(self, cls, **fields):
        module = import_module("ethosu.vela.tflite." + cls)
        module.Start(self.b)
        for key, value in fields.items():
            getattr(module, "Add" + key)(self.b, value)
        return module.End(self.b)

    def array(self, seq, dtype="<i4"):
        return self.b.CreateNumpyVector(np.asarray(seq, dtype=dtype))

    def vector(self, offsets):
        self.b.StartVector(4, len(offsets), 4)
        for off in reversed(offsets):
            self.b.PrependUOffsetTRelative(off)
        return self.b.EndVector()

    def tensor(self, name, shape, scale, *, zp=0, data=None, axis=0):
        index = 0
        dtype = TensorType.INT8
        if data is not None:
            index = len(self.buffers)
            if data.dtype == np.dtype("<i4"):
                dtype = TensorType.INT32
            elif data.dtype != np.int8:
                raise ValueError(f"Bad type for {name}")
            self.buffers.append(self.make("Buffer", Data=self.b.CreateByteVector(data.tobytes())))
        quant = 0
        if scale is not None:
            scales = np.atleast_1d(scale).astype("<f4")
            if not np.all(np.isfinite(scales) & (scales > 0)):
                raise ValueError(f"Bad scale for {name}")
            quant = self.make(
                "QuantizationParameters",
                Scale=self.array(scales, "<f4"),
                ZeroPoint=self.array([zp] * len(scales), "<i8"),
                QuantizedDimension=axis,
            )
        self.tensors.append(
            self.make(
                "Tensor",
                Shape=self.array(shape),
                Type=dtype,
                Buffer=index,
                Name=self.b.CreateString(name),
                Quantization=quant,
            )
        )
        return len(self.tensors) - 1

    def constant(self, name, data, scale=None, axis=0):
        return self.tensor(name, data.shape, scale, data=data, axis=axis)

    def emit(self, kind, inputs, name, shape, scale, options=None, *, zp=0, **attrs):
        if kind not in self.opcodes:
            code = getattr(BuiltinOperator, kind)
            self.opcodes[kind] = self.make(
                "OperatorCode", DeprecatedBuiltinCode=min(code, 127), BuiltinCode=code, Version=VERSIONS[kind]
            )
        output = self.tensor(name, shape, scale, zp=zp)
        kwargs = {}
        if options:
            kwargs = dict(
                BuiltinOptionsType=getattr(BuiltinOptions, options),
                BuiltinOptions=self.make(options, **attrs),
            )
        self.operators.append(
            self.make(
                "Operator",
                OpcodeIndex=list(self.opcodes).index(kind),
                Inputs=self.array(inputs),
                Outputs=self.array([output]),
                **kwargs,
            )
        )
        return output

    def finish(self, outputs):
        sg = self.make(
            "SubGraph",
            Tensors=self.vector(self.tensors),
            Inputs=self.array([0]),
            Outputs=self.array(outputs),
            Operators=self.vector(self.operators),
            Name=self.b.CreateString("ped035"),
        )
        model = self.make(
            "Model",
            Version=3,
            OperatorCodes=self.vector(list(self.opcodes.values())),
            Buffers=self.vector(self.buffers),
            Subgraphs=self.vector([sg]),
        )
        self.b.Finish(model, file_identifier=b"TFL3")
        return bytes(self.b.Output())


def unpack(node, params, sx, sy):
    """Undo pack_weights.interleave and recover the effective per-output scales."""
    co, ci = node["co"], node["ci"]
    kernel = 1 if node["op"] == "PW" else 3
    depthwise = node["op"] == "DW"
    k = kernel * kernel * (1 if depthwise else ci)
    off = node["w"] - BASE
    if off < 0 or node["q"] - node["w"] != k * co or co % 4 or (depthwise and co != ci):
        raise ValueError(f"Invalid OC4 spans for {node['name']}")
    packed = np.frombuffer(params, dtype=np.int8, offset=off, count=k * co).reshape(co // 4, k, 4)
    ohwi = packed.transpose(0, 2, 1).reshape(co, kernel, kernel, -1)
    weights = ohwi.transpose(3, 1, 2, 0) if depthwise else ohwi
    q = np.frombuffer(params, dtype="<i4", offset=node["q"] - BASE, count=3 * co).reshape(co, 3)
    bias, mul, shift = q.T
    if np.any((mul <= 0) | (shift < 0) | (shift > 31)):
        raise ValueError(f"Invalid multiplier in {node['name']}")
    # TinyNPU computes q_y = (acc + bias) * mul/2**shift. TFLite applies
    # this ratio as s_x * s_w / s_y. The bias is already in accumulator units.
    sw = np.ldexp(mul.astype(np.float64), -shift) * (sy / sx)
    return weights, bias, sw


def convolution(g, node, params, x, sx, sy, name, shape):
    h, step, ci = node["h"], node["step"], node["ci"]
    if step == 2:
        # TinyNPU pad=1 on both sides starts at input -1. TFLite SAME on
        # an even length instead puts the extra pixel at the bottom/right.
        # The last bottom/right element is never visited by the 3x3 kernel.
        pad = g.constant(name + ".pads", np.array([[0, 0], [1, 0], [1, 0], [0, 0]], dtype="<i4"))
        x = g.emit("PAD", [x, pad], name + ".padded", (1, h + 1, h + 1, ci), sx, "PadOptions")
    weights, bias, sw = unpack(node, params, sx, sy)
    dw = node["op"] == "DW"
    w = g.constant(name + ".weights", weights, sw, 3 if dw else 0)
    b = g.constant(name + ".bias", bias, sx * sw)
    attrs = dict(Padding=Padding.VALID if step == 2 else Padding.SAME, StrideW=step, StrideH=step)
    if node["post"] == "RELU6":
        attrs["FusedActivationFunction"] = ActivationFunctionType.RELU6
    if dw:
        attrs["DepthMultiplier"] = 1
    return g.emit(
        "DEPTHWISE_CONV_2D" if dw else "CONV_2D",
        [x, w, b],
        name,
        shape,
        sy,
        "DepthwiseConv2DOptions" if dw else "Conv2DOptions",
        **attrs,
    )


def build():
    """Create the TFL3 FlatBuffer in memory from ped.json, ped.cmd and ped.cmd.params."""
    meta = json.loads((MODEL / "ped.json").read_text())
    params = (MODEL / "ped.cmd.params").read_bytes()
    cmd = (MODEL / "ped.cmd").read_bytes()
    if (
        len(params) != meta["params"]
        or len(cmd) != DESC.size * len(meta["nodes"])
        or meta["input_zero"] != 128
    ):
        raise ValueError("Expected original ped035 metadata and constants")
    g = Graph()
    tensors = {0: g.tensor("rgb", (1, meta["size"], meta["size"], 3), 1 / 128)}
    scales = {0: 1 / 128}
    heads = {}
    for node, d in zip(meta["nodes"], DESC.iter_unpack(cmd), strict=True):
        op, post, name = node["op"], node["post"], node["name"]
        h, ci, co, ho = node["h"], node["ci"], node["co"], node["ho"]
        pad = {"DW": 1, "DENSE3": 1, "CONV3": 1, "MAX5": 2}.get(op, 0)
        flags = {"none": 0, "RELU6": 1, "ADD": 2}[post]
        residual = (1, 0, 1, 0) if post == "ADD" else (0, 0, 0, 0)
        fields = (
            0x01000000 | (node["step"] << 16) | (flags << 8) | OPCODES[op],
            node["xa"],
            node["ra"],
            node["ya"],
            node["w"],
            node["q"],
            h * 65537,
            ci + (co << 16),
            ho * 65537,
            pad * 0x01010101,
            0,
            0x6000 if post == "RELU6" else 0x7F80,
            *residual,
        )
        if fields != d:
            raise ValueError(f"Descriptor and metadata differ at {name}")
        x = tensors[node["x"]]
        sx = scales[node["x"]]
        shape = (1, ho, ho, co)
        # See train_ped.convert. MobileNet linear projections use 4 codes
        # per unit and the rest of the feature maps use 16.
        sy = 1 / meta["project_units"] if name.startswith("mb.") and post != "RELU6" else 1 / 16
        if name.endswith(".anchor"):
            head = next(head for head in meta["heads"] if head["address"] == node["ya"])
            if (head["h"], head["channels"], head["scale"]) != (ho, co, sy):
                raise ValueError(name)
            name = f"head{head['stride']}"
        if op in ("PW", "CONV3", "DENSE3", "DW"):
            y = convolution(g, node, params, x, sx, sy, name + ".conv" if post == "ADD" else name, shape)
            if post == "ADD":
                if scales[node["rhs"]] != sy:
                    raise ValueError(name)
                y = g.emit("ADD", [y, tensors[node["rhs"]]], name, shape, sy, "AddOptions")
        elif op == "SILU":
            sigmoid = g.emit("LOGISTIC", [x], name + ".sigmoid", shape, 1 / 256, zp=-128)
            y = g.emit("MUL", [x, sigmoid], name, shape, sy, "MulOptions")
        elif op == "MAX5":
            y = g.emit(
                "MAX_POOL_2D",
                [x],
                name,
                shape,
                sy,
                "Pool2DOptions",
                FilterWidth=5,
                FilterHeight=5,
                StrideW=1,
                StrideH=1,
                Padding=Padding.SAME,
            )
        elif op == "UP2":
            size = g.constant(name + ".size", np.array([ho, ho], dtype="<i4"))
            y = g.emit("RESIZE_NEAREST_NEIGHBOR", [x, size], name, shape, sy, "ResizeNearestNeighborOptions")
        elif op == "CONCAT":
            if scales[node["rhs"]] != sy or sx != sy:
                raise ValueError(name)
            y = g.emit(
                "CONCATENATION", [x, tensors[node["rhs"]]], name, shape, sy, "ConcatenationOptions", Axis=3
            )
        else:
            raise ValueError(f"Unexpected operator {op}")
        tensors[node["y"]] = y
        scales[node["y"]] = sy
        if name.startswith("head"):
            heads[name] = y
    return g.finish([heads[f"head{s}"] for s in (8, 16, 32)])


def main():
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    data = build()
    runner = Interpreter(model_content=data, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    runner.allocate_tensors()
    (inp,) = runner.get_input_details()
    if (
        tuple(inp["shape"]) != (1, 224, 224, 3)
        or inp["dtype"] != np.int8
        or inp["quantization"] != (1 / 128, 0)
    ):
        raise ValueError("Unexpected ped035 RGB input")
    runner.set_tensor(inp["index"], np.zeros(inp["shape"], dtype=np.int8))
    runner.invoke()
    for s, output in zip((8, 16, 32), runner.get_output_details(), strict=True):
        raw = runner.get_tensor(output["index"])
        if (
            output["name"] != f"head{s}"
            or raw.shape != (1, 224 // s, 224 // s, 20)
            or raw.dtype != np.int8
            or output["quantization"] != (1 / 16, 0)
        ):
            raise ValueError(output["name"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(data)
    print(f"LiteRT PASS {OUT.relative_to(ROOT)} bytes={len(data)} sha256={hashlib.sha256(data).hexdigest()}")
    print(dict(Counter(r["op_name"] for r in runner._get_ops_details())))


if __name__ == "__main__":
    main()
