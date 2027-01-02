"""Offline TFLite checks. Run python -B -m tools.tinynpu.v2.tflite.selftest."""

from importlib import import_module
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import flatbuffers
import numpy as np
from ethosu.vela.tflite.BuiltinOperator import BuiltinOperator
from ethosu.vela.tflite.BuiltinOptions import BuiltinOptions
from ethosu.vela.tflite.ActivationFunctionType import ActivationFunctionType
from ethosu.vela.tflite.Padding import Padding
from ethosu.vela.tflite.TensorType import TensorType

from .package import compile_file, infer, inspect_package


SHAPE = (1, 2, 3, 4)
WEIGHTS = np.array([[4, 0, 0, 0], [0, 0, -4, 0], [4, 4, 0, 0], [0, 0, 0, 8]], dtype=np.int8)
BIAS = np.array([4, -8, 12, -16], dtype="<i4")


def fixture(
    floating,
    *,
    fc=False,
    host_abs=False,
    relu6=False,
    float_out=False,
    two_heads=False,
    transpose=False,
    float_pair=False,
):
    """Build one quantized PW or FC, optionally with FP32 boundaries."""
    b = flatbuffers.Builder(2048)
    tensors, codes, ops = [], [], []
    io_shape = (1, 4) if fc else SHAPE

    def make(cls, **fields):
        module = import_module("ethosu.vela.tflite." + cls)
        module.Start(b)
        for key, value in fields.items():
            getattr(module, "Add" + key)(b, value)
        return module.End(b)

    def offsets(items):
        b.StartVector(4, len(items), 4)
        for item in reversed(items):
            b.PrependUOffsetTRelative(item)
        return b.EndVector()

    def array(items, dtype="<i4"):
        return b.CreateNumpyVector(np.asarray(items, dtype=dtype))

    buffers = [make("Buffer")]

    def tensor(name, dtype, shape=io_shape, scale=None, zero=0, data=None):
        index = 0
        if data is not None:
            index = len(buffers)
            buffers.append(make("Buffer", Data=b.CreateByteVector(data.tobytes())))
        q = 0
        if scale is not None:
            q = make("QuantizationParameters", Scale=array([scale], "<f4"), ZeroPoint=array([zero], "<i8"))
        tensors.append(
            make(
                "Tensor",
                Name=b.CreateString(name),
                Type=dtype,
                Shape=array(shape),
                Buffer=index,
                Quantization=q,
            )
        )
        return len(tensors) - 1

    def emit(code, version, inputs, output, **options):
        codes.append(make("OperatorCode", DeprecatedBuiltinCode=code, BuiltinCode=code, Version=version))
        ops.append(
            make(
                "Operator",
                OpcodeIndex=len(codes) - 1,
                Inputs=array(inputs),
                Outputs=array([output]),
                **options,
            )
        )

    if floating:
        tensor("float_input", TensorType.FLOAT32)
    if transpose:
        tensor("original", TensorType.INT8, (1, 3, 2, 4), 1 / 8, -3)
    x = tensor("x", TensorType.INT8, scale=1 / 8, zero=0 if fc else -3)
    if floating:
        emit(BuiltinOperator.QUANTIZE, 1, [0], x)
    if transpose:
        perm = tensor("perm", TensorType.INT32, (4,), data=np.array([0, 2, 1, 3], dtype="<i4"))
        emit(BuiltinOperator.TRANSPOSE, 2, [0, perm], x)
    w = np.zeros((4, 4), dtype=np.int8) if fc else WEIGHTS.reshape(4, 1, 1, 4)
    bias_data = np.array([-2, 1, 2, 5], dtype="<i4") if fc else BIAS
    weights = tensor("weights", TensorType.INT8, w.shape, 1 / 4, data=w)
    bias = tensor("bias", TensorType.INT32, (4,), 1 / 32, data=bias_data)
    y = tensor(
        "y", TensorType.INT8, scale=6 / 127.5 if relu6 else 1 / 8, zero=-128 if relu6 else 0 if fc else 5
    )
    if fc:
        emit(
            BuiltinOperator.FULLY_CONNECTED,
            4,
            [x, weights, bias],
            y,
            BuiltinOptionsType=BuiltinOptions.FullyConnectedOptions,
            BuiltinOptions=make("FullyConnectedOptions"),
        )
    else:
        emit(
            BuiltinOperator.CONV_2D,
            3,
            [x, weights, bias],
            y,
            BuiltinOptionsType=BuiltinOptions.Conv2DOptions,
            BuiltinOptions=make(
                "Conv2DOptions",
                Padding=Padding.VALID,
                StrideH=1,
                StrideW=1,
                FusedActivationFunction=ActivationFunctionType.RELU6
                if relu6
                else ActivationFunctionType.NONE,
            ),
        )
    if floating or float_out:
        output = tensor("float_output", TensorType.FLOAT32)
        emit(BuiltinOperator.DEQUANTIZE, 2, [y], output)
    elif host_abs:
        output = tensor("absolute", TensorType.INT8, scale=1 / 8, zero=5)
        emit(BuiltinOperator.ABS, 2, [y], output)
    else:
        output = y
    outputs = [output, y] if two_heads else [output]
    if float_pair:
        z = tensor("relu", TensorType.INT8, scale=1 / 8, zero=5)
        emit(BuiltinOperator.RELU, 2, [y], z)
        second = tensor("second", TensorType.FLOAT32)
        emit(BuiltinOperator.DEQUANTIZE, 2, [z], second)
        outputs = [second, output]
    graph = make(
        "SubGraph",
        Name=b.CreateString("fc" if fc else "pw"),
        Tensors=offsets(tensors),
        Inputs=array([0]),
        Outputs=array(outputs),
        Operators=offsets(ops),
    )
    model = make(
        "Model", Version=3, OperatorCodes=offsets(codes), Buffers=offsets(buffers), Subgraphs=offsets([graph])
    )
    b.Finish(model, file_identifier=b"TFL3")
    return bytes(b.Output()), output


def sample(floating, reverse=False):
    """Use exact multiples of the quantization step and include saturation."""
    codes = np.arange(-120, 120, 10, dtype=np.int8).reshape(SHAPE)
    if reverse:
        codes = np.flip(codes, axis=-1).copy()
    x = codes.astype(np.int32) + 3
    y = np.clip((x @ WEIGHTS.T + BIAS) // 4 + 5, -128, 127).astype(np.int8)
    if floating:
        return x.astype(np.float32) / 8, (y.astype(np.float32) - 5) / 8
    return codes, y


class TFLiteTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="tn2-tflite-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "out"
        self.model = self.root / "pw.tflite"
        self.data = self.root / "input.npy"

    def build(self, floating):
        raw, output = fixture(floating)
        self.model.write_bytes(raw)
        x, expected = sample(floating)
        np.save(self.data, x)
        built = compile_file(self.model, self.folder, self.data, staged=floating, max_error=0)
        info = inspect_package(self.folder)
        self.assertEqual(info, built)
        self.assertEqual(info["tflite"]["comparison"][str(output)]["different"], 0)
        self.assertEqual(info["format"], "tinynpu_v2_tflite_staged" if floating else "npu_v2")
        # Both calls must use the portable package and preserve the original output ID.
        self.model.unlink()
        self.data.unlink()
        result = infer(self.folder)
        self.assertEqual(set(result), {output})
        np.testing.assert_array_equal(result[output], expected, strict=True)
        new_x, new_y = sample(floating, reverse=True)
        self.assertFalse(np.array_equal(expected, new_y))
        np.testing.assert_array_equal(infer(self.folder, new_x)[output], new_y, strict=True)
        with self.assertRaises(ValueError):
            infer(self.folder, new_x[:, :, :-1, :])
        with self.assertRaises(ValueError):
            infer(self.folder, new_x.astype(np.float64))
        return info

    def check_tampering(self, relative):
        path = self.folder / relative
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaises(ValueError):
            inspect_package(self.folder)
        path.write_bytes(data)
        inspect_package(self.folder)

    def test_pure_npu(self):
        info = self.build(False)
        self.assertIsNone(info["tflite"]["region"])
        self.assertEqual(info["lowered_operators"], {"PW": 1})
        (case,) = json.loads((self.folder / "plan.json").read_bytes())["cases"]
        self.assertEqual(case["count"], 1)
        self.assertEqual(4 * case["words"], (self.folder / "model.cmd").stat().st_size)
        self.check_tampering("model.cmd")

    def test_host_boundaries(self):
        info = self.build(True)
        region = info["tflite"]["region"]
        self.assertEqual(region["host_before"], ["QUANTIZE"])
        self.assertEqual(region["host_after"], ["DEQUANTIZE"])
        self.assertTrue((self.folder / "npu/plan.json").is_file())
        with self.assertRaises(ValueError):
            infer(self.folder / "npu")
        self.check_tampering("model.tflite")
        self.check_tampering("npu/model.cmd")

        # Check that the host suffix consumes the device response on a fresh input.
        def device(_, payload):
            self.assertEqual(payload, sample(False, reverse=True)[0].tobytes())
            return np.full(SHAPE, 13, dtype=np.int8).tobytes()

        x, _ = sample(True, reverse=True)
        result = infer(self.folder, x, run=device)
        (values,) = result.values()
        np.testing.assert_array_equal(values, np.ones(SHAPE, dtype=np.float32), strict=True)

    def test_multiple_outputs_and_native_float(self):
        raw, output = fixture(False, float_out=True, two_heads=True)
        self.model.write_bytes(raw)
        x, y = sample(False)
        np.save(self.data, x)
        info = compile_file(self.model, self.folder, self.data, max_error=0)
        self.assertEqual(info["format"], "npu_v2")
        self.assertEqual(info["tflite"]["flags"]["dequantize_lut"], 1)
        self.assertEqual([spec["dtype"] for spec in info["outputs"]], ["float32", "int8"])
        gold = (self.folder / "sample_0.gold").read_bytes()
        for run in (None, lambda program, payload: gold):
            result = infer(self.folder, x, run=run)
            np.testing.assert_array_equal(result[output], (y.astype(np.float32) - 5) / 8, strict=True)
            np.testing.assert_array_equal(result[output - 1], y, strict=True)
        with self.assertRaisesRegex(ValueError, "length"):
            infer(self.folder, x, run=lambda program, payload: gold[:-4])

    def test_interleaved_float_leaves(self):
        raw, output = fixture(False, float_out=True, float_pair=True)
        self.model.write_bytes(raw)
        x, y = sample(False)
        np.save(self.data, x)
        with patch(__package__ + ".device_io.dequantize", side_effect=ValueError("slot exceeded")):
            with self.assertRaisesRegex(ValueError, "slot exceeded"):
                compile_file(self.model, self.folder, self.data)
            info = compile_file(self.model, self.folder, self.data, staged=True, max_error=0)
        self.assertEqual(info["tflite"]["region"]["host_indices"], [3, 1])
        expected = (y.astype(np.float32) - 5) / 8
        first, second = infer(self.folder).values()
        np.testing.assert_array_equal(first, np.maximum(expected, 0), strict=True)
        np.testing.assert_array_equal(second, expected, strict=True)
        core = self.root / "core"
        compile_file(self.model, core, self.data, npu_io=True, max_error=0)
        first, second = infer(core).values()
        np.testing.assert_array_equal(first, np.maximum(y, 5), strict=True)
        np.testing.assert_array_equal(second, y, strict=True)

    def test_device_transpose_and_quantized_interface(self):
        raw, output = fixture(False, transpose=True, float_out=True)
        self.model.write_bytes(raw)
        x, y = sample(False)
        np.save(self.data, x.transpose(0, 2, 1, 3))
        info = compile_file(self.model, self.folder, self.data, max_error=0)
        self.assertEqual(info["lowered_operators"]["MOVE"], 1)
        self.assertEqual(info["tflite"]["flags"]["transpose_move"], 1)
        np.testing.assert_array_equal(infer(self.folder)[output], (y.astype(np.float32) - 5) / 8)
        np.save(self.data, x)
        core = self.root / "core"
        info = compile_file(self.model, core, self.data, npu_io=True, max_error=0)
        self.assertEqual(info["lowered_operators"], {"PW": 1})
        np.testing.assert_array_equal(infer(core)[output - 1], y)

    def test_require_opt_in(self):
        self.model.write_bytes(fixture(True)[0])
        with self.assertRaises(ValueError):
            compile_file(self.model, self.folder)
        self.assertFalse(self.folder.exists())

    def test_non_boundary_host_operator(self):
        data, out = fixture(False, host_abs=True)
        self.model.write_bytes(data)
        x, y = sample(False)
        np.save(self.data, x)
        with self.assertRaisesRegex(ValueError, "#1 ABS"):
            compile_file(self.model, self.folder, self.data, npu_io=True)
        self.assertFalse(self.folder.exists())
        info = compile_file(self.model, self.folder, self.data, staged=True, max_error=0)
        self.assertEqual(info["tflite"]["region"]["host_after"], ["ABS"])
        expected = np.minimum(127, np.abs(y.astype(np.int16) - 5) + 5).astype(np.int8)
        np.testing.assert_array_equal(infer(self.folder)[out], expected, strict=True)

    def test_relu6_half_tie(self):
        data, out = fixture(False, relu6=True)
        self.model.write_bytes(data)
        np.save(self.data, np.full(SHAPE, 100, dtype=np.int8))
        compile_file(self.model, self.folder, self.data, max_error=0)
        self.assertEqual(infer(self.folder)[out].max(), 0)

    def test_reject_pointer(self):
        self.model.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "TFL3"):
            compile_file(self.model, self.folder)
        self.assertFalse(self.folder.exists())

    def test_npu_io(self):
        raw, original_output = fixture(True)
        self.model.write_bytes(raw)
        x, expected = sample(False)
        np.save(self.data, x)
        info = compile_file(self.model, self.folder, self.data, npu_io=True, max_error=0)
        self.assertEqual(info["format"], "npu_v2")
        self.assertIsNone(info["tflite"]["region"])
        omitted = info["tflite"]["omitted_io"]
        self.assertEqual(omitted["host_before"], ["QUANTIZE"])
        self.assertEqual(omitted["host_after"], ["DEQUANTIZE"])
        self.assertEqual(omitted["original_outputs"][0]["id"], original_output)
        result = infer(self.folder)
        self.assertEqual(set(result), {omitted["dst"]})
        np.testing.assert_array_equal(result[omitted["dst"]], expected, strict=True)
        with self.assertRaises(ValueError):
            infer(self.folder, sample(True)[0])

    def test_fc_single_rounding(self):
        # The zero weights isolate bias requantization. At scale 1/4 the
        # two ties round away from zero and +1 must round directly to 0.
        raw, output = fixture(False, fc=True)
        self.model.write_bytes(raw)
        np.save(self.data, np.array([[4, -6, -2, 1]], dtype=np.int8))
        info = compile_file(self.model, self.folder, self.data, max_error=0)
        self.assertEqual(info["lowered_operators"], {"FC": 1})
        self.assertEqual(info["tflite"]["flags"]["fc_single"], 1)
        expected = np.array([[-1, 0, 1, 1]], dtype=np.int8)
        np.testing.assert_array_equal(infer(self.folder)[output], expected, strict=True)

    def test_wrong_shape(self):
        self.model.write_bytes(fixture(False)[0])
        np.save(self.data, np.zeros((1, 3, 2, 4), dtype=np.int8))
        with self.assertRaises(ValueError):
            compile_file(self.model, self.folder, self.data)
        self.assertFalse(self.folder.exists())


if __name__ == "__main__":
    unittest.main()
