"""Exact, integer-only channel elimination for single-chain DS-CNN classifiers.

Accept the P7 layout STEM, (DW3, PW)+, GAP, FC, SOFTMAX. Only the final
output may be observed. Never infer dead channels from calibration samples.
"""

from dataclasses import dataclass
from struct import Struct

from ...v1.abi import (
    A,
    BASE,
    CONV3,
    DENSE3,
    DESC_FIELDS,
    DW,
    FC,
    F_ADD,
    F_RELU,
    F_SILU,
    F_VIEW,
    F_WINDOW,
    GAP,
    PW,
    SOFTMAX,
    align4,
)
from ..isa import decode, encode

Q = Struct("<iII")


@dataclass
class Rewrite:
    stream: bytes
    params: bytes
    # For each launch map physical output lanes back to the pre-pass tensor.
    # FC and Softmax retain their complete original tail lanes.
    channels: list[list[int]]


def _validate(ds, params):
    ops = [d[0] & 255 for d in ds]
    if (
        len(ds) < 6
        or ops[0] not in (CONV3, DENSE3)
        or ops[1:-3] != [DW, PW] * ((len(ds) - 4) // 2)
        or ops[-3:] != [GAP, FC, SOFTMAX]
        or not 0 < len(params) <= A - BASE
    ):
        raise ValueError("Expected a single-bank depthwise classifier")
    for i, d in enumerate(ds):
        op = ops[i]
        if d[0] & (F_VIEW | F_ADD | F_SILU) or i and d[0] & F_WINDOW:
            raise ValueError(f"Unsupported fusion or layout at {i}")
        if i:
            prev = ds[i - 1]
            if d[1] != prev[3] or d[6:9] != [*prev[10:12], prev[9]] or d[16] != prev[19]:
                raise ValueError(f"Disconnected chain at {i}")
        if (op in (DW, GAP, SOFTMAX) and d[8] != d[9]) or (i < len(ds) - 2 and d[9] % 4):
            raise ValueError(f"Invalid channel geometry at {i}")
        if op in (DW, PW, FC):
            k = 9 if op == DW else d[8]
            for addr, size in ((d[4], k * align4(d[9])), (d[5], Q.size * align4(d[9]))):
                if not BASE <= addr <= BASE + len(params) - size:
                    raise ValueError(f"Truncated parameters at {i}")
    if ds[-3][0] & F_RELU or ds[-3][16] != ds[-3][19]:
        raise ValueError("GAP must preserve constant input codes")


def _index(d, output, column):
    # The v1 engine reads one word for each [OC4, tap, IC] position.
    k = 9 if d[0] & 255 == DW else d[8]
    return d[4] - BASE + (output // 4 * k + column) * 4 + output % 4


def _zero_before_gap(d, params, oc):
    # Conservative proof for signed INT8: bias <= 0, a nonnegative multiplier,
    # and zm == -128 force saturation to -128 if every weight is exactly zero.
    if d[17] != -128 or d[19] != -128 or (d[0] & F_RELU and d[20] != -128):
        return False
    bias, _, _ = Q.unpack_from(params, d[5] - BASE + Q.size * oc)
    return bias <= 0 and all(params[_index(d, oc, j)] == 0 for j in range(d[8]))


def _aligned_subset(keep, n):
    # Retain original unused channels, so no artificial bias or padding is needed.
    dead = sorted(set(range(n)) - set(keep))
    return sorted(keep + dead[: max(4, align4(len(keep))) - len(keep)])


def prune(stream: bytes, params: bytes) -> Rewrite:
    """Repack a validated single-output model, preserving the original integer arithmetic."""
    ds = [list(d) for d in DESC_FIELDS.iter_unpack(decode(stream))]
    _validate(ds, params)
    channels = [list(range(align4(d[9]))) for d in ds]
    for i in range(2, len(ds) - 3, 2):
        producer, bridge, consumer = ds[i : i + 3]
        # A diagonal DW or per-channel GAP cannot spread a deleted channel
        # to any other lane. No assumption about DW weights or biases is needed.
        keep = []
        for j in range(producer[9]):
            if not any(params[_index(consumer, oc, j)] for oc in range(consumer[9])):
                continue
            if bridge[0] & 255 == GAP and _zero_before_gap(producer, params, j):
                continue
            keep.append(j)
        channels[i] = channels[i + 1] = _aligned_subset(keep, producer[9])

    if all(len(kept) == align4(d[9]) for kept, d in zip(channels, ds)):
        return Rewrite(stream, params, channels)

    # Preserve the stem bytes. The remaining constants are repacked into a
    # fresh bank. Addresses in the source always reference the unmodified bank.
    first_end = ds[0][5] - BASE + Q.size * ds[0][9]
    if not 0 <= ds[0][4] - BASE < ds[0][5] - BASE < first_end <= len(params):
        raise ValueError("Expected contiguous stem weights followed by qparams")
    bank = bytearray(params[:first_end])
    commands = bytearray()
    for i, d in enumerate(ds):
        op = d[0] & 255
        new = d.copy()
        if op in (PW, DW, FC):
            inputs = channels[i - 1]
            outputs = channels[i]
            new[8] = len(inputs)
            if op != FC:
                new[9] = len(outputs)
            new[4] = BASE + len(bank)
            for start in range(0, len(outputs), 4):
                for col in range(9) if op == DW else inputs:
                    bank.extend(params[_index(d, oc, col)] for oc in outputs[start : start + 4])
            new[5] = BASE + len(bank)
            for oc in outputs:
                off = d[5] - BASE + Q.size * oc
                bank.extend(params[off : off + Q.size])
        elif op == GAP:
            new[8] = new[9] = len(channels[i])
        elif op == SOFTMAX:
            off = d[4] - BASE
            if not 0 <= off <= len(params) - 1024 or d[4] != d[5]:
                raise ValueError("Truncated Softmax table")
            new[4] = new[5] = BASE + len(bank)
            bank.extend(params[off : off + 1024])
        commands.extend(DESC_FIELDS.pack(*new))
    if len(bank) > A - BASE:
        raise ValueError("Repacked constants exceed the first bank")
    return Rewrite(encode(bytes(commands)), bytes(bank), channels)
