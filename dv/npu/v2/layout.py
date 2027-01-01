"""Build static byte-layout tests using independent NumPy output arrays."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from tools.tinynpu.v2.graph.layout import compile_layout
from .suite import P1, BASE, LIST, bind, checked_name, decode, packet


def cases():
    yield "TRANSPOSE", (2, 3, 8), dict(perm=(0, 2, 1))
    yield "TRANSPOSE", (1, 4, 5, 4), dict(perm=(0, 3, 1, 2))
    yield "REVERSE_V2", (4, 5, 16), dict(axis=-1)
    yield "REVERSE_V2", (3, 8, 4), dict(axis=(0, 1))
    yield "TILE", (7, 4, 4), dict(multiples=(1, 3, 2))
    yield "TILE", (2, 16), dict(multiples=(4, 1))
    yield "PADV2", (1, 3, 5, 4), dict(pads=((0, 0), (1, 2), (2, 1), (0, 0)), value=-128)
    yield "PADV2", (5, 8), dict(pads=((0, 0), (3, 5)), value=127)
    yield "MIRROR_PAD", (7, 4), dict(pads=((0, 0), (4, 4)), mode="SYMMETRIC")
    yield "MIRROR_PAD", (4, 3, 8), dict(pads=((1, 3), (2, 1), (0, 0)), mode="REFLECT")
    for axis in (0, 1, 2, -1):
        yield "PACK", (3, 5, 8), dict(axis=axis)
        dims = [3, 5, 8]
        dims.insert(axis % 4, 2)
        yield "UNPACK", tuple(dims), dict(axis=axis)


def reference(kind, inputs, **kw):
    x = inputs[0]
    if kind == "TRANSPOSE":
        return [np.transpose(x, kw["perm"])]
    if kind == "REVERSE_V2":
        return [np.flip(x, kw["axis"])]
    if kind == "TILE":
        return [np.tile(x, kw["multiples"])]
    if kind == "PADV2":
        return [np.pad(x, kw["pads"], constant_values=kw["value"])]
    if kind == "MIRROR_PAD":
        return [np.pad(x, kw["pads"], mode=kw["mode"].lower())]
    if kind == "PACK":
        return [np.stack(inputs, axis=kw["axis"])]
    if kind == "UNPACK":
        return [np.take(x, i, axis=kw["axis"]) for i in range(2)]
    raise ValueError(kind)


def prepare(dst: Path):
    plan = dict(target="tinynpu_v2", abi="0x544e0200", cases=[])
    rng = np.random.default_rng(147)
    for i, (kind, shape, kw) in enumerate(cases()):
        name = f"{kind.lower()}_{i}"
        code = compile_layout(kind, shape, **kw)
        inputs = [rng.integers(-128, 128, shape, dtype=np.int8) for _ in code.inputs]
        expected = reference(kind, inputs, **kw)
        if len(expected) != len(code.outputs) or any(x.shape != code.output_shape for x in expected):
            raise ValueError(name)
        (dst / (name + ".gold")).write_bytes(b"".join(x.tobytes() for x in expected))
        item = dict(
            name=name,
            kind=kind,
            shape=shape,
            options=kw,
            count=len(decode(code.stream)) // 64,
            words=len(code.stream) // 4,
            cmd=packet(dst, name + ".cmd", LIST, code.stream),
            heads=[dict(address=a, bytes=x.nbytes, stride=0) for a, x in zip(code.outputs, expected)],
        )
        if code.params:
            item["params"] = packet(dst, name + ".params", 0, code.params)
        for key, address, tensor in zip(("image", "rhs"), code.inputs, inputs):
            item[key] = packet(dst, name + "." + key, address - BASE, tensor.tobytes())
        bind(dst, plan, item)
        plan["cases"].append(item)
    (dst / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Prepared {len(plan['cases'])} layout tests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", type=checked_name, nargs="?", default="v2_layout")
    out = P1 / p.parse_args().suite
    if out.exists() or not out.name.startswith("v2_"):
        raise ValueError("Choose an unused v2_* suite")
    P1.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=P1) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        prepare(stage)
        stage.rename(out)
