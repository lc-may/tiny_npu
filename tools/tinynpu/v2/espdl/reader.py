"""Read unencrypted ESP-DL FlatBuffers using esp-dl/fbs_loader/espdl.fbs.

Arrays retain the serialized byte order and declared dimensions. A shape
alone does not describe the per-target packing of convolution weights.
"""

from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from struct import Struct

import numpy as np


@dataclass
class Node:
    op: str
    name: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict
    domain: str = ""


@dataclass
class Graph:
    nodes: list[Node] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    exponents: dict[str, tuple[int, ...]] = field(default_factory=dict)
    dtypes: dict[str, str] = field(default_factory=dict)
    constants: dict[str, np.ndarray] = field(default_factory=dict)
    test_inputs: dict[str, np.ndarray] = field(default_factory=dict)
    test_outputs: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


_TYPES = (
    "",
    "float32",
    "uint8",
    "int8",
    "uint16",
    "int16",
    "int32",
    "int64",
    "str",
    "bool",
    "float16",
    "float64",
    "uint32",
    "uint64",
)
_FORMATS = {fmt: Struct("<" + fmt) for fmt in "BHiIqf"}


class _Buffer:
    """FlatBuffers table offsets are relative to their own field addresses."""

    def __init__(self, data):
        self.data = data

    def span(self, pos, size):
        if pos < 0 or pos + size > len(self.data):
            raise ValueError(f"ESP-DL offset {pos} + {size} exceeds the FlatBuffer")
        return self.data[pos : pos + size]

    def read(self, pos, fmt="I"):
        spec = _FORMATS[fmt]
        if pos < 0 or pos + spec.size > len(self.data):
            raise ValueError("Truncated ESP-DL field")
        return spec.unpack_from(self.data, pos)[0]

    def field(self, t, i):
        v = t - self.read(t, "i")
        entry = 4 + 2 * i
        off = self.read(v + entry, "H") if entry < self.read(v, "H") else 0
        return t + off if off else 0

    def scalar(self, t, i, fmt="i"):
        p = self.field(t, i)
        return self.read(p, fmt) if p else 0

    def ref(self, t, i):
        p = self.field(t, i)
        return p + self.read(p) if p else 0

    def string(self, p):
        return self.span(p + 4, self.read(p)).tobytes().decode() if p else ""

    def text(self, t, i):
        return self.string(self.ref(t, i))

    def vector(self, t, i, dtype):
        p = self.ref(t, i)
        dt = np.dtype(dtype).newbyteorder("<")
        data = self.span(p + 4, self.read(p) * dt.itemsize) if p else b""
        return np.frombuffer(data, dt)

    def refs(self, t, i):
        base = self.ref(t, i) + 4
        return [base + 4 * j + int(x) for j, x in enumerate(self.vector(t, i, "u4"))]

    def strings(self, t, i):
        return [self.string(p) for p in self.refs(t, i)]

    def dtype(self, t, i):
        code = self.scalar(t, i)
        if not 0 < code < len(_TYPES):
            raise ValueError(f"Unknown tensor data type {code}")
        return _TYPES[code]

    def tensor(self, t):
        name = self.text(t, 6)
        shape = tuple(self.vector(t, 0, "i8").tolist())
        dtype = self.dtype(t, 1)
        if self.scalar(t, 10) or any(n < 0 for n in shape):
            raise ValueError(f"{name}: external or dynamic constant")
        p = self.ref(t, 8)
        if p:
            dt = np.dtype(dtype).newbyteorder("<")
            size = prod(shape) * dt.itemsize
            data = self.span(p + 4, 16 * self.read(p))
            if not size <= len(data) < size + 16:
                raise ValueError(f"{name}: invalid AlignedBytes length")
            arr = np.frombuffer(data[:size], dt)
        elif dtype == "str":
            arr = np.asarray(self.strings(t, 4))
        else:
            index, storage = {
                "float32": (2, "f4"),
                "int64": (5, "i8"),
                "float64": (11, "f8"),
                "uint32": (12, "u8"),
                "uint64": (12, "u8"),
            }.get(dtype, (3, "i4"))
            arr = self.vector(t, index, storage)
            arr = arr.astype("u2").view("f2") if dtype == "float16" else arr.astype(dtype, copy=False)
        return name, arr.reshape(shape), tuple(self.vector(t, 13, "i8").tolist())

    def attr(self, t):
        kind = self.scalar(t, 3)
        if kind == 1:
            return self.scalar(t, 4, "f")
        if kind == 2:
            return self.scalar(t, 5, "q")
        if kind == 3:
            return self.text(t, 6)
        if kind == 4:
            return self.tensor(self.ref(t, 7))[1]
        if kind == 6:
            return self.vector(t, 10, "f4").tolist()
        if kind == 7:
            return self.vector(t, 11, "i8").tolist()
        if kind == 8:
            return self.strings(t, 12)
        if kind == 9:
            return [self.tensor(p)[1] for p in self.refs(t, 13)]
        raise ValueError(f"Unsupported attribute {self.text(t, 0)} of kind {kind}")

    def parse(self):
        m = self.read(0)
        g = self.ref(m, 7)
        if not g:
            raise ValueError("Missing ESP-DL graph")
        graph = Graph()
        graph.metadata = dict(
            name=self.text(g, 1),
            ir_version=self.scalar(m, 0),
            producer=self.text(m, 2),
            producer_version=self.text(m, 3),
            model_version=self.scalar(m, 5, "q"),
            opsets={self.text(t, 0): self.scalar(t, 1, "q") for t in self.refs(m, 1)},
            properties={self.text(t, 0): self.text(t, 1) for t in self.refs(m, 8)},
        )
        for t in self.refs(g, 0):
            attrs = {self.text(a, 0): self.attr(a) for a in self.refs(t, 5)}
            graph.nodes.append(
                Node(
                    self.text(t, 3),
                    self.text(t, 2),
                    self.strings(t, 0),
                    self.strings(t, 1),
                    attrs,
                    self.text(t, 4),
                )
            )
        for slot, names in ((6, None), (4, graph.inputs), (5, graph.outputs)):
            for v in self.refs(g, slot):
                name = self.text(v, 0)
                if not name and names is None:
                    continue
                if names is not None:
                    names.append(name)
                info = self.ref(v, 1)
                if not info or self.scalar(info, 0, "B") != 1:
                    raise ValueError(f"{name}: expected a tensor type")
                tensor = self.ref(info, 1)
                shape = self.ref(tensor, 1)
                dims = [self.ref(d, 0) for d in self.refs(shape, 0)] if shape else []
                graph.shapes[name] = tuple(
                    self.scalar(d, 1, "q") if d and self.scalar(d, 0, "B") == 1 else -1 for d in dims
                )
                graph.dtypes[name] = self.dtype(tensor, 0)
                graph.exponents[name] = tuple(self.vector(v, 3, "i8").tolist())
        for slot, dst in ((2, graph.constants), (8, graph.test_inputs), (9, graph.test_outputs)):
            for t in self.refs(g, slot):
                name, arr, exp = self.tensor(t)
                if name in dst:
                    raise ValueError(f"Duplicate ESP-DL tensor {name}")
                dst[name] = arr
                if slot == 2:
                    graph.shapes[name] = arr.shape
                    graph.dtypes[name] = arr.dtype.name
                    graph.exponents[name] = exp
        return graph


def load(path):
    """Load a single EDL1 or EDL2 file without changing its tensor layout."""
    data = memoryview(Path(path).read_bytes())
    if len(data) < 12 or data[:4] not in (b"EDL1", b"EDL2"):
        raise ValueError("Expected an EDL1 or EDL2 model")
    mode, size = Struct("<II").unpack_from(data, 4)
    if mode:
        raise ValueError("Encrypted ESP-DL models are not supported")
    start = 12 if data[:4] == b"EDL1" else 16
    if start + size > len(data):
        raise ValueError("Truncated ESP-DL model")
    graph = _Buffer(data[start : start + size]).parse()
    graph.metadata["container"] = data[:4].tobytes().decode()
    return graph
