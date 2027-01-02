"""Verify a lowered ESP-DL model and write one self-contained v2 sample."""

from collections import Counter
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from math import prod
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from ...v1 import abi
from .. import codegen
from ..isa import decode
from . import reference
from .reader import Graph, load


class _Model(ct.Structure):
    _fields_ = [("sdram", ct.c_void_p), ("bytes", ct.c_size_t)]


class _Result(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in ("status", "index", "reads", "writes")]


_TRACE = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_void_p, ct.c_size_t)


@lru_cache(maxsize=1)
def _runner():
    """Compile once per process. Keep generated host code out of model packages."""
    root = Path(__file__).resolve().parents[4]
    with tempfile.TemporaryDirectory(prefix="tn2-reference-") as build:
        library = Path(build) / "tn2.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-shared",
                "-fPIC",
                "-iquote",
                "sdk/include",
                "-iquote",
                "tools/tinynpu/v1",
                "tools/tinynpu/v1/tn_model.c",
                "tools/tinynpu/v2/cmodel/tn2_model.c",
                "-o",
                str(library),
            ],
            cwd=root,
            check=True,
        )
        run = ct.CDLL(str(library)).tn2_model_run
        run.argtypes = [
            ct.POINTER(_Model),
            ct.c_uint32,
            ct.c_uint32,
            ct.POINTER(_Result),
            _TRACE,
            ct.c_void_p,
        ]
        run.restype = ct.c_int
        return run


def _replay(program, image, *, ram=None):
    if ram is None:
        ram = ct.create_string_buffer(abi.SDRAM_SIZE)
    for start, end, data in (
        (abi.BASE, abi.A, program.params),
        (abi.PARAM2, abi.LIST, program.params2),
        (abi.A, abi.B, image),
        (abi.LIST, abi.SCRATCH, program.cmd),
    ):
        if len(data) % 4 or len(data) > end - start:
            raise ValueError(f"Invalid packet size {len(data)} at {start:#x}")
        offset = start - abi.BASE
        ram[offset : offset + len(data)] = data
    model = _Model(ct.addressof(ram), len(ram))
    result = _Result()
    trace = []

    @_TRACE
    def capture(_, index, desc, output, size):
        if index != len(trace):
            return -1
        trace.append(ct.string_at(output, size))
        return 0

    rc = _runner()(ct.byref(model), abi.LIST, len(program.cmd) // 4, ct.byref(result), capture, None)
    if rc or result.status != 2 or result.index + 1 != len(trace) or len(trace) != len(program.steps):
        raise ValueError(f"v2 C model failed at launch {result.index}, status={result.status:#x}, rc={rc}")
    heads = []
    for head in program.heads:
        offset = head["address"] - abi.BASE
        size = head["bytes"]
        if size <= 0 or not 0 <= offset <= len(ram) - size:
            raise ValueError(f"Invalid output location for {head['name']}")
        # Read final SDRAM again so a later command overwriting a live head fails.
        heads.append(ram[offset : offset + size])
    return trace, heads, result


def describe(g: Graph, program) -> dict:
    """Describe logical tensors, physical HWC buffers and C trace boundaries."""
    x = g.inputs[0]
    batch, *spatial, channels = g.shapes[x]
    if batch != 1 or len(spatial) not in (0, 2):
        raise ValueError(f"Expected a batch-one NHWC or NC input for {x}")
    h, w = spatial or (1, 1)
    if program.folded:
        physical = (h // 2, w // 2, 4 * channels)
    else:
        physical = (h, w, abi.align4(channels))
    image = dict(
        name=x,
        address=abi.A,
        bytes=prod(physical),
        shape=g.shapes[x],
        exponents=g.exponents[x],
        physical_shape=physical,
        folded=program.folded,
        packing="space_to_depth_2x2" if program.folded else "NHWC4",
    )
    shapes = {x: physical}
    steps = []
    trace_offset = 0
    descriptors = abi.DESC.iter_unpack(decode(program.cmd))
    for i, (step, desc) in enumerate(zip(program.steps, descriptors, strict=True)):
        if (desc[0] & 255) != step.op:
            raise ValueError(f"Unexpected opcode at launch {i}")
        size = prod(step.shape)
        steps.append(
            dict(
                index=i,
                op=abi.OP_NAMES[step.op],
                y=step.y,
                physical_shape=step.shape,
                address=desc[3],
                trace_offset=trace_offset,
                bytes=size,
            )
        )
        shapes[step.y] = step.shape
        trace_offset += size
    outputs = []
    for head in program.heads:
        name = head["name"]
        tensor = head.get("tensor", name)
        physical = shapes[tensor]
        if "channels" in head:
            logical = g.shapes[name]
            if len(logical) != 3 or physical != (1, logical[1], abi.align4(head["channels"])):
                raise ValueError(f"Unexpected split output shape for {tensor}")
        if prod(physical) != head["bytes"]:
            raise ValueError(f"Inconsistent output length for {name}")
        outputs.append(dict(head, shape=g.shapes[name], exponents=g.exponents[name], physical_shape=physical))
    return dict(input=image, outputs=outputs, steps=steps)


def _logical(data, physical, shape):
    """Remove per-pixel channel padding while preserving signed INT8 codes."""
    h, w, c = physical
    if min(physical) <= 0 or len(data) != prod(physical) or prod(shape) % (h * w):
        raise ValueError(f"Physical {physical} cannot represent logical {shape}")
    channels = prod(shape) // (h * w)
    if not 0 < channels <= c:
        raise ValueError(f"Expected {channels} channels in {physical}")
    return np.frombuffer(data, np.int8).reshape(-1, c)[:, :channels].reshape(shape)


def unpack_outputs(manifest: dict, data: bytes) -> dict[str, np.ndarray]:
    """Restore logical tensors from concatenated .gold or board .raw heads."""
    fragments = {}
    shapes = {}
    offset = 0
    for head in manifest["outputs"]:
        name = head["name"]
        shape = tuple(head["shape"])
        if shapes.setdefault(name, shape) != shape:
            raise ValueError(f"Inconsistent logical shape for {name}")
        if ("offset" in head) != ("channels" in head):
            raise ValueError(f"Incomplete channel range for {name}")
        start = head.get("offset", 0)
        width = head.get("channels", shape[-1])
        if not (0 <= start < start + width <= shape[-1]):
            raise ValueError(f"Invalid channel range for {name}")
        end = offset + head["bytes"]
        part = _logical(memoryview(data)[offset:end], head["physical_shape"], (*shape[:-1], width))
        fragments.setdefault(name, []).append((start, part))
        offset = end
    if offset != len(data):
        raise ValueError(f"Expected {offset} output bytes, received {len(data)}")
    outputs = {}
    for name, pieces in fragments.items():
        pieces.sort(key=lambda pair: pair[0])
        channels = 0
        for start, part in pieces:
            if start != channels:
                raise ValueError(f"Channel gap or overlap at {name}[..., {channels}]")
            channels += part.shape[-1]
        if channels != shapes[name][-1]:
            raise ValueError(f"Incomplete channel coverage for {name}")
        outputs[name] = (
            pieces[0][1] if len(pieces) == 1 else np.concatenate([part for _, part in pieces], axis=-1)
        )
    return outputs


def _compare(where, actual, expected):
    if not np.array_equal(actual, expected):
        pos = tuple(map(int, np.unravel_index(np.argmax(actual != expected), expected.shape)))
        raise ValueError(f"{where} at {pos}: C={actual[pos]}, NumPy={expected[pos]}")


def _verify(g, layout, feed, target, trace, heads):
    inputs = {g.inputs[0]: feed}
    tiny = reference.run(g, inputs, "tiny_" + target)
    split = {head["tensor"]: head for head in layout["outputs"] if "channels" in head}
    compared = 0
    for i, (step, data) in enumerate(zip(layout["steps"], trace, strict=True)):
        name = step["y"]
        if len(data) != step["bytes"]:
            raise ValueError(f"Incorrect trace size at launch {i} {name}")
        if name in split:
            head = split[name]
            start = head["offset"]
            expected = tiny[head["name"]][..., start : start + head["channels"]]
        elif name in tiny:
            expected = tiny[name]
        else:
            continue
        actual = _logical(data, step["physical_shape"], expected.shape)
        _compare(f"launch {i} {name}", actual, expected)
        compared += 1
    for name, actual in unpack_outputs(layout, b"".join(heads)).items():
        _compare(f"output {name}", actual, tiny[name])
    native = reference.run(g, inputs, target)
    outputs = {}
    for name in g.outputs:
        a, b = tiny[name], native[name]
        diff = np.abs(a.astype(np.int16) - b)
        outputs[name] = dict(
            elements=diff.size,
            different=int(np.count_nonzero(diff)),
            max_abs=int(diff.max()),
            mae=float(diff.mean()),
            tiny_sha256=sha256(a.tobytes()).hexdigest(),
            esp_sha256=sha256(b.tobytes()).hexdigest(),
        )
    return compared, outputs


def write(
    folder: Path, source: Path, g: Graph, program, feed: np.ndarray, metadata: dict, target: str = "p4"
) -> dict:
    """Publish a new package only after C and NumPy agree on logical INT8 values."""
    folder = codegen._output_path(Path(folder))
    source = Path(source)
    if target not in ("p4", "s3") or target != program.target or len(g.inputs) != 1:
        raise ValueError("Expected a single-input P4 or S3 model matching the compiler target")
    x = g.inputs[0]
    if feed.dtype != np.int8 or feed.shape != g.shapes[x]:
        raise ValueError(f"{x}: expected INT8 input of shape {g.shapes[x]}")
    if {h["name"] for h in program.heads} != set(g.outputs):
        raise ValueError("Lowered output names do not match the ESP-DL graph")
    layout = describe(g, program)
    image = program.image(feed)
    trace, heads, result = _replay(program, image)
    compared, outputs = _verify(g, layout, feed, target, trace, heads)
    stem = "sample_0"
    manifest = dict(
        target=codegen.TARGET,
        abi=codegen.ABI_ID,
        format=codegen.FORMAT,
        compiler_version=codegen.VERSION,
        command_count=len(program.steps),
        command_bytes=len(program.cmd),
        command_words=len(program.cmd) // 4,
        parameter_bytes=len(program.params),
        parameter2_bytes=len(program.params2),
        samples=[stem],
        board_plan="plan.json",
        **layout,
        original_operators=dict(Counter(n.op for n in g.nodes)),
        lowered_operators=dict(Counter(abi.OP_NAMES[s.op] for s in program.steps)),
        reference=dict(
            target=codegen.TARGET,
            descriptor_sha256=sha256(decode(program.cmd)).hexdigest(),
            description="TinyNPU v2 C trace and final SDRAM outputs checked against the NumPy ESP-DL graph",
        ),
        espdl=dict(
            source=source.name,
            source_sha256=codegen._sha256(source),
            target=target,
            metadata=metadata,
            input_sha256=sha256(feed.tobytes()).hexdigest(),
            compared_steps=compared,
            read_words=result.reads,
            write_words=result.writes,
            outputs=outputs,
        ),
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="tn2-espdl-") as tmp:
        stage = Path(tmp)
        (stage / "model.cmd").write_bytes(program.cmd)
        (stage / (stem + ".cmd")).write_bytes(program.cmd)
        for suffix, data in (".params", program.params), (".params2", program.params2):
            (stage / ("model" + suffix)).write_bytes(data)
            if suffix == ".params" or data:
                (stage / (stem + ".cmd" + suffix)).write_bytes(data)
        (stage / (stem + ".cmd.rgbx")).write_bytes(image)
        (stage / (stem + ".gold")).write_bytes(b"".join(heads))
        (stage / (stem + ".reference.tensors")).write_bytes(b"".join(trace))
        codegen._write_json(stage / "plan.json", codegen._plan(stage, manifest, source.stem, version=2))
        manifest["artifact_sha256"] = {p.name: codegen._sha256(p) for p in sorted(stage.iterdir())}
        codegen._write_json(stage / "manifest.json", manifest)
        checked = codegen.inspect_package(stage)
        stage.rename(codegen._output_path(folder))
    return checked


def compile_file(source: Path, folder: Path, target=None, input_path=None, example_root=None) -> dict:
    """Lower a native model with a user-supplied input, an upstream example or zeros."""
    from .compiler import lower

    folder = codegen._output_path(folder)
    graph = load(source)
    if target is None:
        target = "s3" if source.parent.name.lower() in ("s3", "esp32s3") else "p4"
    program = lower(graph, target)
    shape = graph.shapes[graph.inputs[0]]
    if input_path is not None:
        if input_path.suffix.lower() != ".npy" or example_root is not None:
            raise ValueError("Supply a single INT8 .npy file or an example root")
        feed = np.load(input_path, allow_pickle=False)
        if not isinstance(feed, np.ndarray):
            raise ValueError("Expected a single NumPy array")
        if shape[0] == 1 and feed.shape == shape[1:]:
            feed = feed[None]
        metadata = dict(source=input_path.name, sha256=codegen._sha256(input_path))
    elif example_root is not None:
        from .inputs import example

        feed, metadata = example(source, graph, example_root)
    else:
        feed = np.zeros(shape, np.int8)
        metadata = dict(source="zeros")
    return write(folder, source, graph, program, feed, metadata, target)
