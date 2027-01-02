"""Publish verified TinyNPU v2 packages for quantized TensorFlow Lite graphs."""

from collections import Counter
from hashlib import sha256
from math import isfinite, prod
from pathlib import Path
from struct import error as StructError
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from ...v1 import abi
from .. import codegen
from ..cmodel.replay import replay as _replay
from ..isa import decode
from . import compiler, segments

STAGED = "tinynpu_v2_tflite_staged"


def _spec(g, key):
    t = g.Tensors(key)
    dims = compiler.shape(t)
    name = compiler.TYPES[t.Type()]
    if name not in ("INT8", "UINT8", "FLOAT32") or not dims or dims[0] != 1 or min(dims) <= 0:
        raise ValueError(f"Expected batch-one INT8, UINT8 or FLOAT32, found {name} {dims}")
    spec = dict(id=int(key), shape=list(dims), dtype=name.lower())
    q = t.Quantization()
    if q and q.ScaleLength() == q.ZeroPointLength() == 1:
        spec.update(scale=float(q.Scale(0)), zero=int(q.ZeroPoint(0)))
    return spec


def _wire(g, key):
    spec = _spec(g, key)
    shape = spec["shape"]
    if spec["dtype"] == "float32":
        return dict(spec, name=str(key), physical_shape=shape, packing="FLOAT32_LE", bytes=4 * prod(shape))
    physical = [*shape[:-1], abi.align4(shape[-1])]
    return dict(spec, name=str(key), physical_shape=physical, packing="NHWC4", bytes=prod(physical))


def _check(x, spec):
    if not isinstance(x, np.ndarray) or x.dtype != spec["dtype"] or list(x.shape) != spec["shape"]:
        raise ValueError(f"Expected {spec['dtype']} array of shape {spec['shape']} for tensor {spec['id']}")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite TFLite values")
    return x


def _pack(x, spec):
    _check(x, spec)
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, -x.shape[-1] % 4)]).tobytes()


def _unpack(raw, spec):
    if len(raw) != spec["bytes"]:
        raise ValueError("Incorrect physical tensor length")
    x = np.frombuffer(raw, dtype=spec["dtype"]).reshape(spec["physical_shape"])
    return x[..., : spec["shape"][-1]].copy()


def _compare(data, x, outputs):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    net = Interpreter(
        model_content=data, num_threads=1, experimental_op_resolver_type=OpResolverType.BUILTIN_REF
    )
    net.allocate_tensors()
    net.set_tensor(net.get_input_details()[0]["index"], x)
    net.invoke()
    return _metrics({int(d["index"]): net.get_tensor(d["index"]) for d in net.get_output_details()}, outputs)


def _metrics(reference, outputs):
    result = {}
    for key, expected in reference.items():
        actual = outputs[key]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"TFLite output {key} changed dtype or shape")
        diff = np.abs(expected.astype(np.float64) - actual)
        if not np.isfinite(diff).all():
            raise ValueError(f"Non-finite output {key}")
        result[str(key)] = dict(
            elements=diff.size,
            different=int(np.count_nonzero(diff)),
            max_abs=float(diff.max()),
            mae=float(diff.mean()),
            litert_sha256=sha256(expected.tobytes()).hexdigest(),
            actual_sha256=sha256(actual.tobytes()).hexdigest(),
        )
    return result


def _publish_npu(folder, program, img, trace, raw, src, dst, metadata):
    folder.mkdir(exist_ok=True)
    stem = "sample_0"
    descriptors = decode(program.cmd)
    steps = []
    offset = 0
    start = (metadata["region"] or {}).get("start", 0)
    if not metadata["reason"]:
        start = 0  # Whole-graph lowering uses the original indices, including host I/O.
    for i, (desc, buf) in enumerate(zip(abi.DESC.iter_unpack(descriptors), trace, strict=True)):
        move = (desc[0] & 255) == abi.SOFTMAX and desc[15] == 0x5357
        address = desc[3]
        if move:
            # All generated transfers write forward. The C trace starts at
            # the first addressed word, including the MOVE destination offset.
            address += 4 * ((desc[2] >> 16) | ((desc[10] & 0x700) << 8))
        steps.append(
            dict(
                index=i,
                op="MOVE" if move else abi.OP_NAMES[desc[0] & 255],
                address=address,
                bytes=len(buf),
                trace_offset=offset,
                node=program.steps[i]["node"] + start,
                operator=program.steps[i]["kind"],
            )
        )
        offset += len(buf)
    manifest = dict(
        target=codegen.TARGET,
        abi=codegen.ABI_ID,
        format=codegen.FORMAT,
        compiler_version=codegen.VERSION,
        command_count=len(steps),
        command_words=len(program.cmd) // 4,
        command_bytes=len(program.cmd),
        parameter_bytes=len(program.params),
        parameter2_bytes=len(program.params2),
        input=dict(src, address=abi.A),
        outputs=[dict(d, address=h["address"]) for d, h in zip(dst, program.heads, strict=True)],
        samples=[stem],
        board_plan="plan.json",
        steps=steps,
        tflite=metadata,
        lowered_operators=dict(Counter(s["op"] for s in steps)),
        reference=dict(
            target=codegen.TARGET,
            descriptor_sha256=sha256(descriptors).hexdigest(),
            description="TinyNPU v2 C trace and output. See tflite.comparison for LiteRT differences.",
        ),
    )
    codegen.write_sample(folder, manifest, "tflite", program, img, trace, raw)
    return manifest


def _read(data):
    if len(data) < 12 or data[4:8] != b"TFL3":
        raise ValueError("Expected a TFL3 FlatBuffer")
    try:
        m, g, nodes = compiler.graph(data)
        if m.Version() != 3 or g.InputsLength() != 1 or not g.OutputsLength() or not nodes:
            raise ValueError("Expected a nonempty TFLite v3 graph with one input")
        if any(g.Tensors(i).IsVariable() for i in range(g.TensorsLength())):
            raise ValueError("Variable tensors are unsupported")
        if any(k in ("IF", "WHILE", "CALL_ONCE") for k, _ in nodes):
            raise ValueError("TFLite control flow is unsupported")
        return m, g, nodes
    except (IndexError, KeyError, StructError, OverflowError) as exc:
        raise ValueError(f"Malformed or unsupported TFLite graph: {exc}") from exc


def _float_heads(run, x, dst, outputs, region):
    if [d["id"] for d in dst] != region["dst"]:
        raise ValueError("Incorrect quantized output order")
    result = {}
    for val, spec, out in zip(run(x), dst, outputs, strict=True):
        value = (val.astype(np.float32) - spec["zero"]) * np.float32(spec["scale"])
        result[out["id"]] = _check(value, out)
    return result


def compile_file(source: Path, folder: Path, input_path=None, *, staged=False, npu_io=False, max_error=None):
    """Default to whole-graph NPU execution. Check all outputs before publishing."""
    folder = codegen._output_path(Path(folder))
    if staged and npu_io:
        raise ValueError("Choose either --staged or --npu-io")
    if max_error is not None and (not isfinite(max_error) or max_error < 0):
        raise ValueError("--max-error must be finite and nonnegative")
    data = Path(source).read_bytes()
    graph = m, g, nodes = _read(data)
    input_spec = _spec(g, g.Inputs(0))
    out_specs = [_spec(g, int(k)) for k in g.OutputsAsNumpy()]
    program, region, row = segments.select(m, g, nodes, staged, npu_io)
    omitted = row.get("omitted_io")
    if omitted:
        omitted.update(original_input=input_spec, original_outputs=out_specs)
        input_spec = _spec(g, program.image)
        out_specs = [_spec(g, h["name"]) for h in program.heads]
    if not program.steps or len(program.heads) != (
        1 if isinstance(region, segments.Region) else len(out_specs)
    ):
        raise ValueError("NPU result count does not match the selected interface")
    src = _wire(g, program.image)
    dst = [_wire(g, h["name"]) for h in program.heads]
    if src["dtype"] == "float32":
        raise ValueError("The NPU requires an 8-bit input tensor")
    if any(d["bytes"] != h["bytes"] for d, h in zip(dst, program.heads, strict=True)):
        raise ValueError("Output packing does not match NPU allocation")
    if input_path is None:
        x = np.zeros(input_spec["shape"], input_spec["dtype"])
    else:
        x = _check(np.load(input_path, allow_pickle=False), input_spec)
    capture = []

    def run(value):
        image = _pack(value, src)
        trace, raw, _ = _replay(program, image)
        capture.append((image, trace, raw))
        return [_unpack(buf, d) for buf, d in zip(raw, dst, strict=True)]

    if isinstance(region, segments.OutputRegion):
        outputs = _float_heads(run, x, dst, out_specs, region.describe(nodes))
    elif region:
        outputs = segments.execute(data, graph, region, x, lambda value: run(value)[0])
    else:
        values = run(x.reshape(src["shape"]))
        outputs = {out["id"]: val.reshape(out["shape"]) for out, val in zip(out_specs, values, strict=True)}
    if omitted:
        reference = segments.cpu(
            data, g, omitted["start"], omitted["end"], {program.image: x}, [d["id"] for d in dst]
        )
        comparison = _metrics(reference, outputs)
    else:
        comparison = _compare(data, x, outputs)
    error = max(rec["max_abs"] for rec in comparison.values())
    if max_error is not None and error > max_error:
        raise ValueError(f"LiteRT maximum absolute output difference {error:g} exceeds {max_error:g}")
    metadata = dict(
        source=Path(source).name,
        source_sha256=sha256(data).hexdigest(),
        input=input_spec,
        outputs=out_specs,
        input_sha256=sha256(x.tobytes()).hexdigest(),
        sample="provided" if input_path else "zeros",
        ops=dict(Counter(k for k, _ in nodes)),
        flags=row.get("flags", {}),
        comparison=comparison,
        resolver="BUILTIN_REF",
        region=region.describe(nodes) if region else None,
        reason=row.get("whole_graph_error"),
        omitted_io=omitted,
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix="tn2-tflite-") as tmp:
        stage = Path(tmp)
        device = stage / "npu" if region else stage
        inner = _publish_npu(device, program, *capture[0], src, dst, metadata)
        if region:
            (stage / "model.tflite").write_bytes(data)
            np.save(stage / "input.npy", x, allow_pickle=False)
            np.savez(stage / "outputs.npz", **{str(k): v for k, v in outputs.items()})
            info = dict(
                format=STAGED,
                version=1,
                abi=codegen.ABI_ID,
                tflite=metadata,
                board_plan="npu/plan.json",
                command_count=inner["command_count"],
                command_words=inner["command_words"],
                artifact_sha256={name: codegen._sha256(stage / name) for name in _ARTIFACTS},
            )
            codegen._write_json(stage / "manifest.json", info)
        checked = inspect_package(stage)
        stage.rename(codegen._output_path(folder))
    return checked


_ARTIFACTS = ("model.tflite", "input.npy", "outputs.npz", "npu/manifest.json")


def inspect_package(folder):
    folder = Path(folder)
    info = codegen._read_json(folder / "manifest.json")
    if info.get("format") != STAGED:
        inner = codegen.inspect_package(folder)
        if "tflite" not in inner:
            raise ValueError("Not a TFLite package")
        return inner
    if (
        info["version"] != 1
        or info["abi"] != codegen.ABI_ID
        or set(info["artifact_sha256"]) != set(_ARTIFACTS)
    ):
        raise ValueError("Invalid host-assisted TFLite package")
    for name in _ARTIFACTS:
        path = folder / name
        if path.is_symlink() or codegen._sha256(path) != info["artifact_sha256"][name]:
            raise ValueError(f"Invalid TFLite artifact: {name}")
    inner = codegen.inspect_package(folder / "npu")
    if (
        inner["tflite"] != info["tflite"]
        or not info["tflite"]["region"]
        or info["artifact_sha256"]["model.tflite"] != info["tflite"]["source_sha256"]
        or any(inner[k] != info[k] for k in ("command_count", "command_words"))
    ):
        raise ValueError("NPU region and host manifest disagree")
    return info


def infer(folder, x=None, run=None):
    """Optional run(program, packed_input) returns bytes in plan head order."""
    folder = Path(folder)
    info = inspect_package(folder)
    meta = info["tflite"]
    staged = info["format"] == STAGED
    if bool(meta["region"]) != staged:
        raise ValueError("Run the outer host-assisted package to obtain the TFLite outputs")
    path = folder / "npu" if staged else folder
    model = codegen.inspect_package(path) if staged else info
    src, dst = model["input"], model["outputs"]
    program = SimpleNamespace(
        cmd=(path / "model.cmd").read_bytes(),
        params=(path / "model.params").read_bytes(),
        params2=(path / "model.params2").read_bytes(),
        heads=dst,
        steps=model["steps"],
    )
    if x is None:
        if staged:
            x = np.load(folder / "input.npy", allow_pickle=False)
        else:
            x = _unpack((path / "sample_0.cmd.rgbx").read_bytes(), src).reshape(meta["input"]["shape"])
    _check(x, meta["input"])

    def device(value):
        payload = _pack(value, src)
        if run is None:
            parts = _replay(program, payload)[1]
        else:
            raw = memoryview(run(program, payload)).cast("B")
            if len(raw) != sum(d["bytes"] for d in dst):
                raise ValueError("Incorrect physical output length")
            parts = []
            offset = 0
            for d in dst:
                parts.append(raw[offset : offset + d["bytes"]])
                offset += d["bytes"]
        return [_unpack(buf, d) for buf, d in zip(parts, dst, strict=True)]

    if staged and "host_indices" in meta["region"]:
        result = _float_heads(device, x, dst, meta["outputs"], meta["region"])
    elif staged:
        data = (folder / "model.tflite").read_bytes()
        cut = segments.Region(**{k: meta["region"][k] for k in ("start", "end", "src", "dst")})
        result = segments.execute(data, _read(data), cut, x, lambda value: device(value)[0])
    else:
        values = device(x.reshape(src["shape"]))
        result = {
            out["id"]: val.reshape(out["shape"]) for out, val in zip(meta["outputs"], values, strict=True)
        }
    if sha256(x.tobytes()).hexdigest() == meta["input_sha256"]:
        for k, val in result.items():
            if sha256(val.tobytes()).hexdigest() != meta["comparison"][str(k)]["actual_sha256"]:
                raise ValueError(f"Sample output {k} differs from the saved v2 C result")
    return result
