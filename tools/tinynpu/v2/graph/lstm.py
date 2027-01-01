"""Static batch-one forward LSTM using the v2.0 integer arithmetic contract.

Time-major input in A, full time-major hidden sequence in B. Supply rows in
I,F,G,O order with [input, hidden] columns. INT8 weights, input and hidden
use scale 2**-7. INT32 biases use 2**-14. The gate preactivation scale is
2**-4, the cell uses 2**-5. Each product rounds independently before ADD.
State is zeroed at every submission. No projection, peepholes or clipping
beyond the stated INT8 saturation. This is not the LiteRT INT16 cell ABI.
"""

import math
from operator import index
from struct import pack
from typing import NamedTuple

from ...v1.abi import (
    A,
    B,
    BASE,
    C,
    CLIP,
    CONCAT,
    DESC_FIELDS,
    EW,
    EW_MODES,
    LUT,
    PW,
    SCRATCH,
    SCRATCH_BYTES,
    SLICE,
    npu_header,
)
from ..isa import encode


class Sequence(NamedTuple):
    stream: bytes
    params: bytes
    shape: tuple


def _table(fn, scale, zero=0):
    def code(i):
        x = fn(i if i < 128 else i - 256) * scale
        rounded = math.copysign(math.floor(abs(x) + 0.5), x)
        return int(max(-128, min(127, rounded + zero))) & 255

    return bytes(code(i) for i in range(256))


def compile_lstm(steps, input_size, hidden_size, weights, biases):
    """Return v2 commands, a shared constant bank at BASE and (T,1,H)."""
    steps, inputs, units = map(index, (steps, input_size, hidden_size))
    k, n = inputs + units, 4 * units
    if (
        min(steps, inputs, units) <= 0
        or inputs % 4
        or units % 4
        or 1 + 17 * steps > 1024
        or max(k, n, steps * inputs, steps * units) > 1280
    ):
        raise ValueError("Expected static T<=60, I/H multiples of 4 and each packed vector <=1280")
    if len(weights) != n or len(biases) != n:
        raise ValueError("Expected I,F,G,O weights and biases")
    # Shared zero initializer. A zero multiplier removes the input contribution.
    params = bytearray(steps * inputs * units + 12 * units)
    weight_addr = BASE + len(params)
    packed = bytearray(k * n)
    q = bytearray()
    for j, (row, bias) in enumerate(zip(weights, biases)):
        row = tuple(map(index, row))
        if len(row) != k or min(row) < -128 or max(row) > 127:
            raise ValueError("Expected signed INT8 [4H,I+H] weights")
        if abs(index(bias)) + 128 * sum(map(abs, row)) > 0x7FFFFFFF:
            raise ValueError("LSTM accumulator may overflow")
        off = (j // 4) * k * 4 + j % 4
        packed[off : off + 4 * k : 4] = bytes(v & 255 for v in row)
        q.extend(pack("<iII", bias, 1, 10))
    params.extend(packed)
    params.extend(q)
    sigmoid = BASE + len(params)
    params.extend(_table(lambda x: 1 / (1 + math.exp(-x / 16)), 256, -128))
    candidate = BASE + len(params)
    params.extend(_table(lambda x: math.tanh(x / 16), 128))
    cell_tanh = BASE + len(params)
    params.extend(_table(lambda x: math.tanh(x / 32), 128))
    if BASE + len(params) > A:
        raise ValueError("Constants exceed bank 0")

    commands = bytearray()
    h, c, x, xh, gates, part, temp, forget, update, gate_i = (SCRATCH + i * SCRATCH_BYTES for i in range(10))

    def emit(
        op, src, dst, ci=units, co=units, *, rhs=0, w=0, qaddr=0, mode=0, zx=0, zy=0, scales=(0, 0, 0, 0)
    ):
        commands.extend(
            DESC_FIELDS.pack(
                npu_header(op),
                src,
                rhs,
                dst,
                w,
                qaddr,
                1,
                1,
                ci,
                co,
                1,
                1,
                mode,
                0,
                0,
                0,
                zx,
                zx,
                0,
                zy,
                -128,
                127,
                0,
                *scales,
            )
        )

    def gate(g, dst):
        emit(SLICE, gates, part, n, scales=(g * units, 0, 0, 0))
        table = candidate if g == 2 else sigmoid
        emit(LUT, part, dst, w=table, qaddr=table, zy=0 if g == 2 else -128)

    def mul(left, right, dst, shift):
        emit(EW, left, dst, rhs=right, mode=EW_MODES["Mul"], zx=-128, scales=(1, shift, 0, 0))

    emit(PW, A, h, steps * inputs, w=BASE, qaddr=BASE + steps * inputs * units)
    for t in range(steps):
        emit(SLICE, A, x, steps * inputs, inputs, scales=(t * inputs, 0, 0, 0))
        emit(CONCAT, x, xh, inputs, k, rhs=h)
        emit(PW, xh, gates, k, n, w=weight_addr, qaddr=weight_addr + k * n)
        gate(1, temp)
        mul(temp, c if t else h, forget, 8)
        gate(0, gate_i)
        gate(2, temp)
        mul(gate_i, temp, update, 10)
        emit(EW, forget, c, rhs=update, mode=EW_MODES["Add"], scales=(1, 0, 1, 0))
        emit(LUT, c, forget, w=cell_tanh, qaddr=cell_tanh)
        gate(3, temp)
        mul(temp, forget, h, 8)
        dst = B if (steps - 1 - t) % 2 == 0 else C
        if t:
            emit(CONCAT, C if dst == B else B, dst, t * units, (t + 1) * units, rhs=h)
        else:
            emit(CLIP, h, dst)
    return Sequence(encode(commands), bytes(params), (steps, 1, units))
