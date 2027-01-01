"""Inspect U55 compute starts for the 7x7 residuals in conv_window_selftest.

Run with the environment from evaluation/npu/u55/requirements.txt:
  "$U55_PY" -B evaluation/npu/u55/p6_fusion.py

Both graphs use 16x16x16 input, SAME stride 1 and the same seed-55 filters
as the ONNX tests. ADD reuses the single input tensor. ReLU is an explicit
third TFLite operator. Quantization is fixed INT8 here and PTQ in the ONNX
tests. Only compiler placement and command structure are compared.
"""
import csv
from hashlib import sha256
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from ethosu.vela.ethos_u55_regs.ethos_u55_regs import cmd0, cmd1

from compare_u55_32 import reference_config
from probes import Padding, build, tensor
from sdk.app.u55_models.tools.audit import graph


def model(dw, length):
    shape = (1, 16, 16, 16)
    w = np.random.default_rng(55).integers(-31, 32, (1 if dw else 16, 7, 7, 16), dtype=np.int8)
    b = np.zeros(16, dtype="<i4")
    t = tensor(shape)
    options = dict(Padding=Padding.SAME, StrideH=1, StrideW=1, DilationHFactor=1, DilationWFactor=1)
    if dw:
        options["DepthMultiplier"] = 1

    def single(kind, inputs, opts=None, attrs=None):
        data = build(("residual", "", "", kind, inputs, t, opts, attrs or {}))
        return fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(data, 0))

    m = single("DEPTHWISE_CONV_2D" if dw else "CONV_2D",
               [t, tensor(w.shape, w, 1/128), tensor(b.shape, b, 1/2048)],
               "DepthwiseConv2DOptions" if dw else "Conv2DOptions", options)
    g = m.subgraphs[0]
    for i in range(1, length):
        # Match conv_window_selftest.fixture: ADD(mid, x) for DW, ADD(x, mid) for Conv.
        stage = single("ADD", [t, t], "AddOptions") if i == 1 else single("RELU", [t])
        src = stage.subgraphs[0]
        out = src.tensors[src.outputs[0]]
        out.name = f"tensor{len(g.tensors)}".encode()
        op = src.operators[0]
        op.opcodeIndex = len(m.operatorCodes)
        m.operatorCodes.extend(stage.operatorCodes)
        last = g.outputs[0]
        op.inputs = ([last, 0] if dw else [0, last]) if i == 1 else [last]
        op.outputs = [len(g.tensors)]
        g.tensors.append(out)
        g.operators.append(op)
        g.outputs = op.outputs
    builder = flatbuffers.Builder(512)
    builder.Finish(m.Pack(builder), file_identifier=b"TFL3")
    data = bytes(builder.Output())
    ref = Interpreter(model_content=data, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    ref.allocate_tensors()
    inp, = ref.get_input_details()
    ref.set_tensor(inp["index"], np.zeros(shape, dtype=np.int8))
    ref.invoke()
    if tuple(ref.get_output_details()[0]["shape"]) != shape:
        raise ValueError("Unexpected residual output dimensions")
    return data, sha256(w.tobytes()).hexdigest()


def commands(compiled, log):
    """Verify the verbose register trace against the generated COP1 payload."""
    m = fb.Model.GetRootAsModel(compiled, 0)
    buffers = (m.Buffers(i) for i in range(m.BuffersLength()))
    payload, = (buf.DataAsNumpy().tobytes() for buf in buffers if buf.DataLength() >= 4
                and buf.DataAsNumpy()[:4].tobytes() == b"COP1")
    words = struct.unpack(f"<{len(payload)//4}I", payload)
    if len(words) != (words[7] >> 16) + 8:
        raise ValueError("Malformed register stream")
    decoded = []
    i = 8
    while i < len(words):
        word = words[i]
        opcode = cmd1 if word & 0x4000 else cmd0
        decoded.append((opcode(word & 1023).name, word >> 16))
        i += 2 if opcode is cmd1 else 1
    listed = re.findall(r"^0x[0-9a-f]+:.*? - (NPU_\w+)\s+(\d+)", log, re.M)
    if i != len(words) or decoded != [(key, int(value)) for key, value in listed]:
        raise ValueError("COP1 payload differs from the Vela register log")
    return decoded


def measure(config, dw, length):
    data, digest = model(dw, length)
    with TemporaryDirectory() as folder:
        src = Path(folder) / "residual.tflite"
        src.write_bytes(data)
        log = subprocess.check_output([Path(sys.executable).with_name("vela"), *config["config_args"],
                                       "--verbose-register-command-stream", "--output-dir", folder, src],
                                      text=True, stderr=subprocess.STDOUT)
        compiled = src.with_name("residual_vela.tflite").read_bytes()
    _, _, nodes = graph(compiled)
    cpu = int(re.search(r"CPU operators = (\d+)", log).group(1))
    if cpu or [name for name, _ in nodes] != ["ethos-u"]:
        raise ValueError(f"Unexpected CPU fallback for DW={dw}, length={length}")
    stream = commands(compiled, log)
    activation = low = high = None
    starts = []
    for key, v in stream:
        if key == "NPU_SET_ACTIVATION":
            activation = v
        elif key == "NPU_SET_ACTIVATION_MIN":
            low = (v + 32768) % 65536 - 32768
        elif key == "NPU_SET_ACTIVATION_MAX":
            high = (v + 32768) % 65536 - 32768
        elif key in ("NPU_OP_CONV", "NPU_OP_DEPTHWISE", "NPU_OP_ELEMENTWISE", "NPU_OP_POOL"):
            op = "ADD" if key == "NPU_OP_ELEMENTWISE" and v == 1 else key[7:]
            starts.append((op, activation, low, high))
    if not starts or any(None in s for s in starts):
        raise ValueError("No complete compute activation record")
    return dict(graph="+".join(k for k, _ in graph(data)[2]), kernel="7x7",
                weights_sha256=digest, vela=config["vela_version"], npu_partitions=len(nodes),
                cpu_operators=cpu, compute_starts=len(starts),
                compute=" ".join(op for op, *_ in starts),
                activation_mode_min_max=" ".join(f"{a}:{lo}:{hi}" for _, a, lo, hi in starts),
                dma_starts=sum(k == "NPU_OP_DMA_START" for k, _ in stream),
                register_commands=len(stream))


if __name__ == "__main__":
    config = reference_config()
    if config["vela_version"] != "5.3.0":
        raise ValueError("Expected Vela 5.3.0")
    rows = [measure(config, dw, length) for dw in (False, True) for length in (1, 2, 3)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
