"""Fuse unary activations and turn eligible slices and concatenations into channel views.

Use descriptor versions, not slot numbers, to identify tensors. Keep graph
outputs pinned. If extending the lifetime of a view would run out of slots,
fall back to the original, already validated package.
"""

import math
import struct
from collections import Counter
from dataclasses import dataclass

from ..abi import (
    ADD,
    BASE,
    CLIP,
    COMMAND_FLAGS_MASK,
    CONCAT,
    DENSE3,
    DESC,
    DW,
    DW5,
    EW,
    F_ADD,
    F_RELU,
    F_SILU,
    F_VIEW,
    LUT,
    MUL,
    PARAM2,
    PW,
    SILU,
    SLICE,
    SOFTMAX,
    VIEW_OFFSET_MASK,
    WEIGHTED,
    A,
    align4,
)
from ..memory import slot_capacities

_ACTIVATABLE = WEIGHTED | {ADD, MUL, EW}
_CODES = tuple(range(128)) + tuple(range(-128, 0))
# The NPU implements this exact Q4.4 mapping. Never substitute a merely similar
# table, even if all calibration samples avoid the entries that differ.
_SILU_TABLE = bytes(round(x / (1 + math.exp(-x / 16))) & 255 for x in _CODES)


@dataclass
class _ViewPlan:
    """Rewritten descriptors and the original step indices needed to rebuild the schedule."""

    commands: bytes
    params: bytes
    rows: dict[int, list[int]]
    sources: dict[int, tuple[int, ...]]
    parent: dict[int, int]
    target: dict[int, int]
    tables: dict[int, bytes]
    counts: dict[str, int]


def _clip_limits(descriptor) -> tuple[int, int]:
    """Read the two signed clamp endpoints in the low half of D11."""
    return struct.unpack("<bb", struct.pack("<H", descriptor[11] & 0xFFFF))


def _code(d):
    return d[0] & 255


def _ci(d):
    return d[7] & 65535


def _co(d):
    return d[7] >> 16


def _size(d):
    return (d[8] & 65535) * (d[8] >> 16) * align4(_co(d))


def _bounds(table):
    lo, hi = _CODES[table[128]], _CODES[table[127]]
    if lo <= hi and all((min(max(q, lo), hi) & 255) == v for q, v in zip(_CODES, table)):
        return lo, hi
    return None


def _compose(first, second):
    """Compose shared and per-channel LUTs in unsigned byte index order."""
    if len(second) == 256:
        return first.translate(second)
    return b"".join(
        (first if len(first) == 256 else first[i : i + 256]).translate(second[i : i + 256])
        for i in range(0, 4096, 256)
    )


def _fuse(op, post, table, q44):
    """Try activating a single-consumer producer. Keep prior rounding points."""
    zy = op[10] >> 24
    if zy != post[10] & 255 or zy != post[10] >> 24:
        return None
    if table == bytes(range(256)):
        return "identity"
    if _code(op) not in _ACTIVATABLE or op[0] & F_SILU or (table and len(table) != 256):
        return None
    if _code(post) == SILU or table == _SILU_TABLE:
        if zy or not q44 or (_code(op) in WEIGHTED and not op[0] & F_ADD and op[10] & 0xFF00):
            return None
        op[0] |= F_SILU
        return "fused_silu"
    if _code(post) == CLIP:
        bounds = _clip_limits(post)
    else:
        bounds = _bounds(table)
    if bounds is None:
        return None
    lo, hi = bounds
    if (lo, hi) == (-128, 127):
        return "identity"
    if op[0] & F_RELU:
        # clamp(clamp(x, a, b), lo, hi) has these two endpoints, including
        # the disjoint-interval case where both become the same constant.
        lo, hi = [min(max(v, lo), hi) for v in _clip_limits(op)]
    op[0] |= F_RELU
    op[11] = (op[11] & 0xFFFF0000) | (lo & 255) | ((hi & 255) << 8)
    return "fused_clip"


def _fold(rows, sources, pins, params, schedule, counts):
    """Collapse adjacent-in-dataflow unary chains and remember output names."""
    uses = Counter(j for pair in sources.values() for j in pair)
    uses.update(pins.keys())
    tables = {}
    target, alias = {}, {}
    for i in list(rows):
        d = rows[i]
        src = sources[i][0]
        sources[i] = tuple(alias.get(k, k) for k in sources[i])
        pred = sources[i][0]
        target[i] = i
        if _code(d) == LUT:
            start = d[4] - BASE
            size = 4096 if d[12] else 256
            tables[i] = params[start : start + size]
            if len(tables[i]) != size:
                raise ValueError("Truncated LUT in input package")
        if (_code(d) not in (CLIP, SILU) and i not in tables) or uses[src] != 1 or pred < 0:
            continue
        p = rows[pred]
        # Require logical channel equality. In particular, FC restores its
        # tail lanes to zy, but a standalone activation can transform them.
        if p[8] != d[6] or _co(p) != _ci(d) or p[10] >> 24 != d[10] & 255:
            continue
        if pred in tables and i in tables:
            # Byte composition preserves both stages' exact INT8 rounding.
            tables[pred] = _compose(tables[pred], tables[i])
            p[12] = max(p[12], d[12])
            p[10] = p[10] & 0xFFFFFF | (d[10] & 0xFF000000)
            kind = "combined_lut"
        else:
            # A packed TN_SILU explicitly promises Q4.4. A raw LUT by itself
            # has no scale information. Require the compiler metadata there.
            q44 = _code(d) == SILU or (
                schedule is not None and schedule[src]["scale"] == schedule[i]["scale"] == 1 / 16
            )
            kind = _fuse(p, d, tables.get(i), q44)
        if kind:
            counts[kind] += 1
            target[pred] = i
            alias[i] = pred
            if i in pins:
                pins[pred] = pins.pop(i)
            del rows[i], sources[i]
    return target, tables


def _views(rows, sources, pins, counts):
    """Assign whole-channel slices and single-consumer concat branches."""
    users = {i: [] for i in rows}
    for i, pair in sources.items():
        for side, j in enumerate(pair):
            if j >= 0:
                users[j].append((i, side))
    parent, inputs, outputs = {}, {}, {}
    for i in list(rows):
        d = rows[i]
        if _code(d) == SLICE and i not in pins and users[i]:
            if any(
                side
                or _code(rows[j]) not in (PW, DW, DW5)
                or rows[j][0] & F_ADD
                or rows[j][6] != d[8]
                or _ci(rows[j]) != _co(d)
                for j, side in users[i]
            ):
                continue
            for j, _ in users[i]:
                inputs[j] = (d[12], _ci(d))
                sources[j] = sources[i]
            counts["slice"] += 1
        elif _code(d) == CONCAT:
            a, b = sources[i]
            if a < 0 or b < 0 or users[a] != [(i, 0)] or users[b] != [(i, 1)]:
                continue
            if any(
                j not in rows
                or j in pins
                or _code(rows[j]) not in (PW, DW, DW5, DENSE3)
                or rows[j][0] & F_ADD
                or rows[j][8] != d[8]
                or _co(rows[j]) != width
                or rows[j][10] >> 24 != d[10] >> 24
                for j, width in ((a, _ci(d)), (b, _co(d) - _ci(d)))
            ):
                continue
            parent[a] = parent[b] = i
            outputs[a], outputs[b] = (0, _co(d)), (_ci(d), _co(d))
            counts["concat"] += 1
        else:
            continue
        del rows[i], sources[i]
    for j in inputs.keys() | outputs.keys():
        d = rows[j]
        x, pitch_x = inputs.get(j, (0, _ci(d)))
        y, pitch_y = outputs.get(j, (0, _co(d)))
        d[0] |= F_VIEW
        d[1], d[3] = x, y
        d[12:] = [pitch_x, pitch_y, 0, 0]
    return parent


def _place(rows, sources, original, pins, parent, second):
    """Allocate full parent lifetimes. Simultaneous input/output alias is illegal."""
    slots = slot_capacities(second)
    start, end = {-1: -1}, {-1: -1}
    for i in rows:
        j = parent.get(i, i)
        start.setdefault(j, i)
        end[j] = i
        for src in sources[i]:
            end[src] = i
    for j in pins:
        end[j] = len(original)
    addr = {-1: A}
    for j in sorted(start, key=lambda k: (k not in pins, start[k])):
        if j == -1:
            continue
        blocked = {slot for k, slot in addr.items() if start[j] <= end[k] and start[k] <= end[j]}
        free = [
            slot
            for slot, size in slots.items()
            if size >= _size(original[j]) and slot not in blocked and (j not in pins or pins[j] == slot)
        ]
        if not free:
            return False
        addr[j] = min(free, key=lambda a: (a != original[j][3], slots[a], a))
    for i, d in rows.items():
        x, y = (d[1], d[3]) if d[0] & F_VIEW else (0, 0)
        d[1] = addr[sources[i][0]] + x
        d[2] = addr[sources[i][1]] if len(sources[i]) == 2 else 0
        d[3] = addr[parent.get(i, i)] + y
    return True


def _pack(rows, params, tables):
    """Drop dead LUT records. Bank two contains only unmodified MAC records."""
    bank = bytearray()
    for i, d in rows.items():
        if not d[4] or d[4] >= PARAM2:
            continue
        if i in tables:
            record = tables[i]
        else:
            qbytes = 1024 if _code(d) == SOFTMAX else 12 * align4(_co(d))
            record = params[d[4] - BASE : d[5] - BASE + qbytes]
            if len(record) != d[5] - d[4] + qbytes:
                raise ValueError("Truncated weights in input package")
        offset = d[5] - d[4]
        d[4] = BASE + len(bank)
        d[5] = d[4] + offset
        bank.extend(record)
    return bytes(bank)


def _plan(commands, params, output_addresses, second, schedule=None) -> _ViewPlan | None:
    original = list(DESC.iter_unpack(commands))
    if not original or not output_addresses or any(d[0] & F_VIEW for d in original):
        return None
    latest, sources = {A: -1}, {}
    for i, d in enumerate(original):
        if d[1] not in latest or (d[2] and d[2] not in latest):
            return None  # An external second input or a prepopulated slot.
        sources[i] = tuple(latest[slot] for slot in d[1:3] if slot)
        latest[d[3]] = i
    pins = {latest[a]: a for a in output_addresses}
    rows = {i: list(d) for i, d in enumerate(original)}
    counts = Counter()
    target, tables = _fold(rows, sources, pins, params, schedule, counts)
    parent = _views(rows, sources, pins, counts)
    if not counts or not _place(rows, sources, original, pins, parent, second):
        return None
    if any(_code(d) == LUT and i not in rows for i, d in enumerate(original)):
        params = _pack(rows, params, tables)
        if len(params) > A - BASE:
            return None
    return _ViewPlan(
        commands=b"".join(DESC.pack(*d) for d in rows.values()),
        params=params,
        rows=rows,
        sources=sources,
        parent=parent,
        target=target,
        tables=tables,
        counts=dict(counts),
    )


def optimize_commands(commands, params, output_addresses, *, params2=b""):
    """Optimize packed descriptor bytes with explicit externally visible head slots.

    The caller supplies validated, single-input descriptors without views.
    Keep all declared output addresses and the second parameter bank unchanged.
    """
    result = _plan(commands, params, output_addresses, bool(params2))
    return (result.commands, result.params) if result else (commands, params)


def optimize_views(steps, package):
    """Return updated steps and package after compile_ir.

    Schedule bytes count the actual writes. VIEW traces contain the complete
    parent instead. view_parent, view_offset and scales[1] locate each output.
    """
    schedule = package["schedule"]
    result = _plan(
        package["commands"],
        package["params"],
        [h["address"] for h in package["outputs"]],
        bool(package["params2"]),
        schedule,
    )
    if not result:
        return steps, dict(package, view_optimizations={})
    new_steps, new_schedule = [], []
    for i, d in result.rows.items():
        old = steps[i]
        out = schedule[result.target[i]]
        x = result.sources[i][0]
        name = steps[result.target[x]]["y"] if x >= 0 else steps[0]["x"]
        step = dict(
            old,
            x=name,
            y=out["output"],
            flags=d[0] & COMMAND_FLAGS_MASK,
            clip=_clip_limits(d),
            zy=steps[result.target[i]]["zy"],
            scales=tuple(d[12:]),
        )
        if i in result.tables:
            step["table"] = result.tables[i]
        entry = dict(
            schedule[i],
            index=len(new_steps),
            input=name,
            x=d[1],
            rhs=d[2],
            y=d[3],
            output=step["y"],
            weights=d[4],
            qparams=d[5],
            scale=out["scale"],
            zero=out["zero"],
        )
        if d[0] & F_VIEW:
            step["view_offset"] = d[3] & VIEW_OFFSET_MASK
            entry.update(
                view_parent=steps[result.target[result.parent.get(i, i)]]["y"],
                view_offset=step["view_offset"],
                input_offset=d[1] & VIEW_OFFSET_MASK,
                input_pitch=d[12],
                output_pitch=d[13],
            )
        new_steps.append(step)
        new_schedule.append(entry)
    return new_steps, dict(
        package,
        commands=result.commands,
        params=result.params,
        schedule=new_schedule,
        view_optimizations=result.counts,
    )
