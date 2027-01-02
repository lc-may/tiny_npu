"""Check tiled convolution prefixes against LiteRT with generated, offline models."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema

from ...v1 import abi as a
from ..cmodel.replay import replay
from ..isa import decode, encode
from . import compiler, package, tiling
from .selftest import fixture


def _model(h, w, *, unsigned=False, valid=False, dilation=1, skip=False, triple=False):
    """Turn the self-test PW into a strided spatial convolution with a halo."""
    raw, output = fixture(False, relu6=unsigned)
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw, 0))
    graph = model.subgraphs[0]
    x, weights = graph.tensors[:2]
    x.shape = [1, h, w, 3]
    weights.shape = [4, 3, 3, 3]
    kernel = np.random.default_rng(92).integers(-4, 5, size=weights.shape, dtype=np.int8)
    model.buffers[weights.buffer].data = kernel.ravel().view(np.uint8)
    cfg = graph.operators[0].builtinOptions
    cfg.strideH = cfg.strideW = 2
    cfg.dilationWFactor = dilation
    cfg.padding = schema.Padding.VALID if valid else schema.Padding.SAME
    oh = (h + 1) // 2 - int(valid)
    ow = (w + 1) // 2 - dilation * int(valid)
    graph.tensors[output].shape = [1, oh, ow, 4]
    if unsigned:
        image = deepcopy(x)
        image.type = schema.TensorType.UINT8
        image.quantization.zeroPoint = [125]
        graph.inputs = [len(graph.tensors)]
        graph.tensors.append(image)
        quant = schema.OperatorT()
        quant.inputs, quant.outputs = graph.inputs, [0]
        quant.opcodeIndex = len(model.operatorCodes)
        code = schema.OperatorCodeT()
        code.builtinCode = code.deprecatedBuiltinCode = schema.BuiltinOperator.QUANTIZE
        model.operatorCodes.append(code)
        graph.operators.insert(0, quant)
    first = output
    if triple:
        for dw in (False, True):
            output = _append_layer(model, output, dw)
    graph.outputs = [output]
    if skip:
        graph.outputs.append(first if triple else 0)
    builder = flatbuffers.Builder(2048)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


def _append_layer(model, source, dw):
    """Add a spatial 3x3 or a downsampling DW, keeping four channels."""
    graph = model.subgraphs[0]
    x = graph.tensors[source]
    weights, bias, y = (deepcopy(graph.tensors[i]) for i in (1, 2, source))
    weights.shape = [1 if dw else 4, 3, 3, 4]
    values = np.random.default_rng(114).integers(-5, 6, weights.shape, dtype="i1")
    for tensor in (weights, bias):
        model.buffers.append(deepcopy(model.buffers[tensor.buffer]))
        tensor.buffer = len(model.buffers) - 1
    model.buffers[weights.buffer].data = values.ravel().view("u1")
    bias.quantization.scale = [float(x.quantization.scale[0]) * weights.quantization.scale[0]]
    op = schema.OperatorT()
    code = schema.OperatorCodeT()
    if dw:
        code.builtinCode = schema.BuiltinOperator.DEPTHWISE_CONV_2D
        op.builtinOptionsType = schema.BuiltinOptions.DepthwiseConv2DOptions
        cfg = schema.DepthwiseConv2DOptionsT()
        cfg.depthMultiplier = 1
        y.shape = [1, (x.shape[1] + 1) // 2, (x.shape[2] + 1) // 2, 4]
    else:
        code.builtinCode = schema.BuiltinOperator.CONV_2D
        op.builtinOptionsType = schema.BuiltinOptions.Conv2DOptions
        cfg = schema.Conv2DOptionsT()
    cfg.strideH = cfg.strideW = 2 if dw else 1
    cfg.padding = schema.Padding.SAME
    code.deprecatedBuiltinCode = code.builtinCode
    code.version = 3
    op.builtinOptions = cfg
    op.opcodeIndex = len(model.operatorCodes)
    model.operatorCodes.append(code)
    start = len(graph.tensors)
    graph.tensors.extend([weights, bias, y])
    op.inputs, op.outputs = [source, start, start + 1], [start + 2]
    graph.operators.append(op)
    return start + 2


class TilingTest(unittest.TestCase):
    def test_replay(self):
        for h, w, opts in (
            (256, 128, {"unsigned": True}),
            (257, 259, {}),
            (133, 256, {"valid": True, "dilation": 2}),
            (480, 480, {"unsigned": True, "triple": True}),
            (453, 217, {"triple": True}),
        ):
            with self.subTest(shape=(h, w), options=opts):
                data = _model(h, w, **opts)
                m, g, nodes = compiler.graph(data)
                end, image, desc, params, steps = tiling.lower_prefix(m, g, nodes)
                self.assertEqual((end, image), (len(nodes), g.Outputs(0)))
                self.assertEqual(len(steps) * a.DESC.size, len(desc))
                self.assertEqual(decode(encode(desc)), desc)
                src = package._wire(g, g.Inputs(0))
                dst = package._wire(g, image)
                program = SimpleNamespace(
                    cmd=encode(desc),
                    params=params,
                    params2=b"",
                    steps=steps,
                    heads=[{"name": image, "address": a.A, "bytes": dst["bytes"]}],
                )
                rng = np.random.default_rng(611)
                x = rng.integers(0, 256, size=src["shape"], dtype="u1").view(src["dtype"])
                _, outputs, _ = replay(program, package._pack(x, src))
                out = package._unpack(outputs[0], dst)
                metrics = package._compare(data, x, {image: out})
                self.assertEqual(metrics[str(image)]["different"], 0)

    def test_decline(self):
        for raw in (
            _model(224, 224),
            _model(480, 320),
            _model(256, 256, unsigned=True, skip=True),
            _model(480, 480, unsigned=True, triple=True, skip=True),
        ):
            self.assertIsNone(tiling.lower_prefix(*compiler.graph(raw)))


if __name__ == "__main__":
    unittest.main()
