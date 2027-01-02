"""Reproduce the pinned ST BlazeFace 128 INT8-core experiment on TinyNPU v2.

Run python -B -m evaluation.npu.v2.stm32_blazeface [MODEL.tflite] [--out DIR].
The host quantizes the image, reshapes the four heads and converts them to floats.
This experiment does not change the standard TFLite converter or decode detections.
"""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.tinynpu.v1 import abi
from tools.tinynpu.v1.validation import require
from tools.tinynpu.v2.tflite import compiler, elementwise, package

ROOT = Path("work/stm32")
MODEL = ROOT / "files/7e0f41f5eb60ce93a3b32517d79ab5706ef11a23.tflite"
DIGEST = "e803bb4e93b10f7a19d4243bcc39698599a723f3128e19d3f90e0b1c0bc88dd8"


def _channel_pad(fallback, m, g, kind, op, alias, emit, temp, flags, pads, nodes, i, skip):
    if kind != "PAD":
        return fallback(m, g, kind, op, alias, emit, temp, flags, pads, nodes, i, skip)
    x, y = op.Inputs(0), op.Outputs(0)
    tx, ty = g.Tensors(x), g.Tensors(y)
    h, w, ci = compiler.hwc(tx)
    oh, ow, co = compiler.hwc(ty)
    spec = compiler._constant(m, g.Tensors(op.Inputs(1)), "<i4", "INT32")
    require(
        compiler.q(tx) == compiler.q(ty)
        and (h, w) == (oh, ow)
        and co > ci
        and np.array_equal(spec, [[0, 0], [0, 0], [0, 0], [0, co - ci]]),
        "Expected channel-only zero padding",
    )
    _, z = compiler.q(tx)
    src, dst = abi.align4(ci), abi.align4(co)
    # Copy logical channels exactly. A zero row yields the output zero point.
    # Ignore any arbitrary NHWC4 tail, e.g. for 42 -> 48 channels.
    weight = np.zeros((dst, src), dtype="i1")
    weight[:ci, :ci] = np.eye(ci, dtype="i1")
    weight = weight.reshape(-1, 4, src).transpose(0, 2, 1)
    params = np.tile(np.array([0, 1, 0], "<i4"), (dst, 1))
    emit(abi.PW, alias(x), y, (h, w, src), (h, w, dst), z, z, record=(weight.tobytes(), params.tobytes()))
    flags["pad_channels"] += 1
    return True


def _lower(m, g, nodes):
    outputs = list(map(int, g.OutputsAsNumpy()))
    parents = {op.Outputs(0): (k, op.Inputs(0)) for k, op in nodes}
    heads = []
    for y in outputs:
        kind, x = parents[y]
        inner, head = parents[x]
        require(
            kind == "DEQUANTIZE"
            and inner == "RESHAPE"
            and compiler.q(g.Tensors(head)) == compiler.q(g.Tensors(x)),
            "Unexpected BlazeFace head",
        )
        heads.append(head)
    src = nodes[0][1].Outputs(0)
    view = SimpleNamespace(
        Tensors=g.Tensors,
        Inputs=lambda _: src,
        InputsLength=lambda: 1,
        Outputs=heads.__getitem__,
        OutputsLength=lambda: len(heads),
    )
    keep = [i for i, (k, _) in enumerate(nodes) if k not in ("QUANTIZE", "RESHAPE", "DEQUANTIZE")]
    row = {"cpu": []}
    lowering = partial(_channel_pad, elementwise.lower_elementwise)
    with patch.object(elementwise, "lower_elementwise", lowering):
        p = compiler.lower(m, view, [nodes[i] for i in keep], row)
    require(not row["cpu"] and [h["name"] for h in p.heads] == heads, "Unexpected core interface")
    for step in p.steps:
        step["node"] = keep[step["node"]]
    return SimpleNamespace(
        program=p,
        original=outputs,
        heads=heads,
        src=src,
        keep=keep,
        flags=row["flags"],
        wire=package._wire(g, src),
        dest=[package._wire(g, h) for h in heads],
    )


def _test(data, g, nodes, core, seed):
    # The first four seeds share the main ST audit distribution. The next four
    # exercise the whole positive input range of the unsigned image domain.
    x = (
        np.random.default_rng(seed)
        .uniform(-1 if seed < 5536 else 0, 1, compiler.shape(g.Tensors(0)))
        .astype("f4")
    )
    q = package.segments.cpu(data, g, 0, 1, {0: x}, [core.src])[core.src]
    packed = package._pack(q, core.wire)
    trace, raw, _ = package._replay(core.program, packed)
    values = {s["id"]: package._unpack(buf, s) for s, buf in zip(core.dest, raw, strict=True)}
    ref = package.segments.cpu(data, g, 0, len(nodes), {0: x}, core.heads)
    metrics = package._metrics(ref, values)
    lifted = {}
    for y, h in zip(core.original, core.heads, strict=True):
        scale, z = compiler.q(g.Tensors(h))
        lifted[y] = ((values[h].astype("f4") - z) * np.float32(scale)).reshape(compiler.shape(g.Tensors(y)))
    original = package._compare(data, x, lifted)
    for group in (metrics, original):
        require(
            len(group) == 4 and all(v["different"] == 0 for v in group.values()),
            f"Seed {seed} failed: {group}",
        )
    return q, packed, trace, raw, metrics


def verify(source, dest):
    data = source.read_bytes()
    require(
        sha256(data).hexdigest() == DIGEST,
        "Expected the pinned BlazeFace 128 TFLite file, not an LFS pointer",
    )
    m, g, nodes = package._read(data)
    core = _lower(m, g, nodes)
    q, packed, trace, raw, metrics = _test(data, g, nodes, core, 5532)
    for seed in range(5533, 5540):
        _test(data, g, nodes, core, seed)
    metadata = dict(
        source="blazeface_front_128_int8.tflite",
        source_sha256=DIGEST,
        input=package._spec(g, core.src),
        outputs=[package._spec(g, k) for k in core.heads],
        input_sha256=sha256(q.tobytes()).hexdigest(),
        sample="provided",
        ops=dict(Counter(k for k, _ in nodes)),
        flags=core.flags,
        comparison=metrics,
        resolver="BUILTIN_REF",
        region=None,
        reason=None,
        omitted_io=dict(
            original_input=package._spec(g, 0),
            original_outputs=[package._spec(g, k) for k in core.original],
            host_before=["QUANTIZE"],
            host_after=["RESHAPE", "DEQUANTIZE"] * 4,
            host_indices=[i for i in range(len(nodes)) if i not in core.keep],
            start=1,
            end=len(nodes),
            src=core.src,
            dst=core.heads,
        ),
        experiment="BlazeFace channel extension via sparse pointwise convolution",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="blaze-") as temp:
        stage = Path(temp) / "core"
        package._publish_npu(stage, core.program, packed, trace, raw, core.wire, core.dest, metadata)
        package.infer(stage)
        if dest.exists():
            package.inspect_package(dest)
            for path in stage.iterdir():
                require(
                    path.read_bytes() == (dest / path.name).read_bytes(),
                    f"Existing package differs at {path.name}",
                )
        else:
            stage.rename(dest)
    original = sum(
        prod(compiler.shape(g.Tensors(op.Inputs(1)))) * prod(compiler.shape(g.Tensors(op.Outputs(0)))[:-1])
        for kind, op in nodes
        if kind in compiler.OPTIONS
    )
    extra = sum(s["hin"] * s["win"] * s["cin"] * s["cout"] for s in core.program.steps if s["kind"] == "PAD")
    print(f"PASS {dest} 8 samples, 4 INT8 and 4 FLOAT32 outputs each, no differing elements")
    print(
        f"{len(core.keep)}/{len(nodes)} nodes, {original} logical MACs, {extra} extra MACs for channel padding"
    )
    print(
        f"{len(core.program.steps)} launches, {len(core.program.cmd) // 4} command words, "
        f"{len(core.program.params) + len(core.program.params2)} parameter bytes"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "face_compare/blaze_core")
    args = parser.parse_args()
    verify(args.source, args.out)


if __name__ == "__main__":
    main()
