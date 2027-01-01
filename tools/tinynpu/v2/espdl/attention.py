"""INT8 two-head attention in the PPQ ESP-DL YOLO11n 320 export.

Only the validated 100-position graph layout can be rewritten. The source
arranges RHS data in groups of 16 for ESP-DL Conv. TinyNPU consumes groups of
four and prepares both RHS tensors with ordinary NPU operations.
"""

from dataclasses import replace
from math import prod

import numpy as np

from ...v1 import abi
from . import compiler, reader
from .compiler import require

DYNAMIC = 0x4D4D
SOFTMAX_ROWS = 0x534D


def q20():
    return np.rint(np.exp(-np.arange(256, dtype=np.float64) / 8) * (1 << 20)).astype("<u4")


class RuntimePW(compiler.Step):
    def pack(self, addresses, shapes):
        fields = list(abi.DESC_FIELDS.unpack(super().pack(addresses, shapes)))
        rhs = addresses[self.rhs]
        k, n = fields[8:10]
        require(
            self.op == abi.PW
            and not self.flags
            and self.stride == 1
            and self.scales == (0, 0, 0, DYNAMIC)
            and all(0 < width <= 1280 and width % 4 == 0 for width in (k, n)),
            "expected a plain, four-channel-aligned dynamic PW",
        )
        require(
            abi.SCRATCH <= rhs < abi.BASE + abi.SDRAM_SIZE
            and not rhs % abi.SCRATCH_BYTES
            and rhs not in (fields[1], fields[3])
            and k * n <= abi.SCRATCH_BYTES,
            "dynamic weight span",
        )
        require(abi.BASE <= self.q <= abi.A - 12 * n and self.q % 4 == 0, "dynamic quantization bank")
        fields[2], fields[4] = 0, rhs
        return abi.DESC_FIELDS.pack(*fields)


class Attention(compiler.Compiler):
    def piece(self, src, offset, count):
        name = self.tmp()
        self.emit(
            abi.SLICE,
            src,
            name,
            (1, 100, count),
            scales=(offset, 0, 0, 0),
            view=(1, 100, self.shapes[src][2]),
        )
        return name

    def pack_k(self, k):
        # K is 100x32. Recast four input rows as 128 channels and gather
        # each feature into a word of four key positions in signed OC4 order.
        perm = np.arange(128).reshape(4, 32).T.ravel()
        identity = np.eye(128, dtype=np.int8)[perm][:, None, None, :]
        y = self.tmp()
        self.mac(k, y, identity, 0, 0, view=(1, 25, 128), shape=(1, 25, 128))
        return y

    def pack_v(self, v):
        # [100,64] -> [16,100,4]. A leaf is one 400-byte column group.
        # Recursing even/odd groups interleaves them with ordinary CONCATs.
        def interleave(groups):
            if len(groups) == 1:
                return self.piece(v, 4 * groups[0], 4)
            even = interleave(groups[::2])
            odd = interleave(groups[1::2])
            out = self.tmp()
            self.emit(
                abi.CONCAT, even, out, (1, len(groups) // 2, 800), rhs=odd, view=(1, len(groups) // 2, 400)
            )
            return out

        return interleave(list(range(16)))

    def dynamic(self, left, packed, n, shift):
        h, w, k = self.shapes[left]
        require(h == 1 and w == 100 and prod(self.shapes[packed]) == n * k, "dynamic PW shape")
        y = self.tmp()
        base = abi.BASE + len(self.params)
        self.params.extend(np.tile(np.array([0, *self.mac_scale(shift)], dtype="<i4"), (n, 1)).tobytes())
        self.emit(abi.PW, left, y, (1, 100, n), rhs=packed, q=base, scales=(0, 0, 0, DYNAMIC))
        self.steps[-1] = RuntimePW(**vars(self.steps[-1]))
        return y

    def qk(self, q, k):
        return self.dynamic(q, self.pack_k(k), 100, 8)

    def av(self, a, v):
        return self.dynamic(a, self.pack_v(v), 64, 7)

    def softmax(self, qk):
        # The source Mul has constant code 89 with exponent -9. Its output
        # exponent is -3. Preserve the INT8 boundary before row Softmax.
        codes = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.int64)
        values = codes * (89.0 / 64)
        table = (
            (np.floor(values + 0.5) if self.target == "s3" else np.rint(values))
            .clip(-128, 127)
            .astype(np.int8)
        )
        addr = abi.BASE + len(self.params)
        self.params.extend(table.tobytes())
        scaled = self.tmp()
        self.emit(abi.LUT, qk, scaled, (1, 100, 100), w=addr, q=addr)
        base = abi.BASE + len(self.params)
        self.params.extend(q20().tobytes())
        a = self.tmp()
        self.emit(abi.SOFTMAX, scaled, a, (1, 100, 100), w=base, q=base, scales=(0, 0, 0, SOFTMAX_ROWS))
        return a

    def head(self, src, i):
        q = self.piece(src, 128 * i, 32)
        k = self.piece(src, 128 * i + 32, 32)
        a = self.softmax(self.qk(q, k))
        v = self.piece(src, 128 * i + 64, 64)
        return self.av(a, v)


def _validate(g):
    require(
        len(g.nodes) == 252 and len(g.inputs) == 1 and g.shapes[g.inputs[0]] == (1, 320, 320, 3),
        "only the PPQ COCO-320 dynamic MatMul graph is supported",
    )
    n = g.nodes

    def source(i, port=0):
        return n[i].outputs[port]

    def check(i, op, parents, shape, exponent, params=(), **attrs):
        layer = n[i]
        require(
            layer.op == op and all(layer.attrs.get(k) == v for k, v in attrs.items()),
            f"unexpected COCO-320 node {i} {op}",
        )
        require(
            layer.inputs[: len(parents)]
            == [source(*p) if isinstance(p, tuple) else source(p) for p in parents],
            f"unexpected COCO-320 edges at {i}",
        )
        constants = layer.inputs[len(parents) :]
        require(
            len(constants) == len(params)
            and all(
                k in g.constants and (v is None or np.array_equal(g.constants[k].ravel(), v))
                for k, v in zip(constants, params)
            ),
            f"unexpected COCO-320 parameters at {i}",
        )
        for t, dims in zip(layer.outputs, shape if op == "Split" else [shape], strict=True):
            require(
                g.dtypes[t] == ("float32" if op == "Softmax" else "int8")
                and g.shapes[t] == dims
                and g.exponents[t] == (exponent,),
                f"unexpected COCO-320 shape or exponent at {i}",
            )

    require(
        n[94].op == "Conv"
        and g.shapes[source(94)] == (1, 10, 10, 256)
        and g.dtypes[source(94)] == "int8"
        and g.exponents[source(94)] == (-4,),
        "expected INT8 QKV",
    )
    check(95, "Transpose", [94], (1, 10, 256, 10), -4, perm=[0, 3, 1, 2])
    check(96, "Reshape", [95], (1, 2, 128, 100), -4, ([-1, 2, 128, 100],))
    check(97, "Split", [96], [(1, 2, c, 100) for c in (32, 32, 64)], -4, ([32, 32, 64],), axis=2)
    check(98, "Transpose", [(97, 0)], (1, 2, 100, 32), -4, perm=[0, 1, 3, 2])
    check(99, "Transpose", [(97, 1)], (1, 2, 100, 32), -4, perm=[0, 1, -1, -2])
    check(100, "Reshape", [(97, 2)], (1, 128, 10, 10), -4, ([-1, 128, 10, 10],))
    check(103, "Transpose", [100], (1, 10, 10, 128), -4, perm=[0, 2, 3, 1])
    check(105, "Conv", [103], (1, 10, 10, 128), -5, (None, None), group=128, activation="Linear")
    check(107, "Transpose", [105], (1, 10, 128, 10), -5, perm=[0, 3, 1, 2])
    for start, previous, c, e, reshape, transpose in [
        (101, 99, 32, -4, 104, 106),
        (115, 114, 100, -7, 117, 118),
    ]:
        for i, a, b in ((start, 0, 96), (start + 1, 96, 100)):
            check(
                i,
                "Slice",
                [previous],
                (1, 2, b - a, c),
                e,
                ([0, 0, a, 0], [1, 2, b, c], [0, 1, 2, 3], [1, 1, 1, 1]),
            )
        check(reshape, "Reshape", [start], (1, 2, 6, 16, c), e, ([1, 2, 6, 16, c],))
        check(transpose, "Transpose", [reshape], (1, 2, 6, c, 16), e, perm=[0, 1, -3, -1, -2])
        merge = 108 if start == 101 else 119
        check(merge, "Reshape", [transpose], (1, 2, 96, c), e, ([1, 2, 96, c],))
        check(merge + 1, "Concat", [merge, start + 1], (1, 2, 100, c), e, axis=2)
        check(merge + 2, "Reshape", [merge + 1], (1, 2, c, 100), e, ([1, 2, c, 100],))
    score = (1, 2, 100, 100)
    check(111, "MatMul", [98, 110], score, 0, activation="Linear")
    check(112, "Mul", [111], score, -3, ([89],))
    require(g.exponents[n[112].inputs[1]] == (-9,), "COCO score multiplier")
    check(113, "Softmax", [112], score, 0, axis=-1)
    check(114, "QuantizeLinear", [113], score, -7, ([1 / 128], [0]))
    check(122, "MatMul", [(97, 2), 121], (1, 2, 64, 100), -4, activation="Linear")
    check(123, "Reshape", [122], (1, 128, 10, 10), -4, ([-1, 128, 10, 10],))
    check(124, "RequantizeLinear", [123], (1, 128, 10, 10), -5, ([0.5], [0]))
    check(125, "Add", [124, 107], (1, 128, 10, 10), -5)
    check(126, "Transpose", [125], (1, 10, 10, 128), -5, perm=[0, 2, 3, 1])
    internal = {k for layer in n[95:126] for k in layer.outputs}
    require(
        not internal.intersection([*g.outputs, *(k for layer in n[127:] for k in layer.inputs)]),
        "unrepresentable external attention edge",
    )


class Detector(Attention):
    def __init__(self, g, target):
        _validate(g)
        self.pe = g.nodes[105]
        self.projection = g.nodes[126].outputs[0]
        self.src_qkv = g.nodes[94].outputs[0]

        node = reader.Node("P2Attention", "p2_coco320", [self.src_qkv], [self.projection], {})
        super().__init__(replace(g, nodes=[*g.nodes[:95], node, *g.nodes[127:]]), target)

    def banks(self, addresses):
        require(len(self.params) <= abi.A - abi.BASE, "dynamic MatMul requires primary parameter memory")
        return super().banks(addresses)

    def node(self, n):
        if n.op != "P2Attention":
            return super().node(n)
        src = self.src_qkv
        a, b = self.head(src, 0), self.head(src, 1)
        context = self.tmp()
        self.emit(abi.CONCAT, a, context, (10, 10, 128), rhs=b, view=(10, 10, 64))
        a, b = self.piece(src, 64, 64), self.piece(src, 192, 64)
        v = self.pe.inputs[0]
        self.emit(abi.CONCAT, a, v, (10, 10, 128), rhs=b, view=(10, 10, 64))
        pe = self.pe.outputs[0]
        super().node(self.pe)
        # context exp -4, depthwise exp -5. Saturate context before residual sum.
        att = self.tmp()
        addr = abi.BASE + len(self.params)
        codes = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.int16)
        self.params.extend((codes * 2).clip(-128, 127).astype(np.int8).tobytes())
        self.emit(abi.LUT, context, att, (10, 10, 128), w=addr, q=addr)
        self.emit(abi.ADD, att, self.projection, (10, 10, 128), rhs=pe, scales=(1, 0, 1, 0))
