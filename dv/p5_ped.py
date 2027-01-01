"""Isolate the effect of P5 channel views on the ped035 detector.

Generate both programs with python3 -B -m dv.p5_ped from the project root.
After tracing both and the original with TN_DUMP_TENSORS=1, run with --check.
The same SiLU fusions, weights, inputs and slot assignments apply to both
programs. Only the four eligible CONCAT operations differ.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import struct

from dv.tn_model_vectors import A, B, C, FOLDER as MODEL_INPUTS, SCRATCH, SILU

SOURCE = MODEL_INPUTS / "ped035.cmd"
FOLDER = Path("work/p5/ped")
DESC = struct.Struct("<16I")
VIEW = 1 << 11
HEADS = (125, 126, 127)
CONCATS = (79, 94, 108, 122)


def size(row):
    return (row[8] & 65535) * (row[8] >> 16) * (row[7] >> 16)


def prepare():
    rows = list(DESC.iter_unpack(SOURCE.read_bytes()))
    assert len(rows) == 128
    # Versions of the same scratch address must have different lifetimes.
    sources, users, latest = {}, defaultdict(list), {A: -1}
    for i, d in enumerate(rows):
        sources[i] = tuple(latest[addr] for addr in d[1:3] if addr)
        for src in sources[i]:
            users[src].append(i)
        latest[d[3]] = i
    assert tuple(i for i in range(len(rows)) if not users[i]) == HEADS

    # Keep the activated output's ID. An output may no longer overwrite
    # its input, so the fused graph needs a fresh allocation below.
    ops = {i: list(d) for i, d in enumerate(rows)}
    for i, d in enumerate(rows):
        if d[0] & 255 != 13:
            continue
        prev, = sources[i]
        p = rows[prev]
        assert prev == i - 1 and users[prev] == [i]
        assert p[0] & 0xfff in (2, 3, 14, 17) and p[10] == d[10] == 0
        assert p[8] == d[6] == d[8] and p[7] >> 16 == d[7] >> 16
        ops[i] = ops.pop(prev)
        ops[i][0] |= SILU
        sources[i] = sources[prev]
    assert len(ops) == 99

    # Both branches must write the same parent with no other consumers.
    # The skip paths feeding 99 and 113 also feed UP2, which has no view.
    views = {}
    for i in CONCATS:
        d = rows[i]
        left, right = sources[i]
        width = d[7] >> 16
        split = d[7] & 65535
        assert d[0] & 255 == 9 and d[10] == 0
        for branch, offset, count in ((left, 0, split), (right, split, width - split)):
            p = ops[branch]
            assert users[branch] == [i] and p[0] & 0xfff in (14 | SILU, 2 | SILU)
            assert p[8] == d[8] and p[7] >> 16 == count
            views[branch] = i, offset

    # Reserve each future parent from its first producer, even in the
    # baseline. This keeps unrelated DMA addresses identical in both runs.
    start = {i: min(sources[i]) if i in CONCATS else i for i in ops}
    end = {i: len(rows) if i in HEADS else i for i in ops}
    for i in ops:
        for j in sources[i]:
            if j != -1:
                end[j] = max(i, end[j])
    # Preserve the three externally visible head addresses. Use only slots
    # used by the original program, with no extra scratch allocation.
    slots = {row[3] for row in rows}
    assert A not in slots and slots == {B, C, *(SCRATCH + i * 65536 for i in range(7))}
    addr = {i: rows[i][3] for i in HEADS}
    for i in sorted(ops, key=lambda j: (start[j], j)):
        if i in HEADS:
            continue
        occupied = {a for j, a in addr.items() if start[i] <= end[j] and start[j] <= end[i]}
        choices = [a for a in slots - occupied if size(rows[i]) <= (65536 if a >= SCRATCH else B - A)]
        addr[i] = min(choices, key=lambda a: (a != rows[i][3], a < SCRATCH, a))
    addr[-1] = A
    return rows, ops, sources, addr, views


def schedule(plan, use_views):
    rows, ops, sources, addr, views = plan
    for i in sorted(ops):
        if use_views and i in CONCATS:
            continue
        d = ops[i].copy()
        d[1] = addr[sources[i][0]]
        d[2] = addr[sources[i][1]] if len(sources[i]) == 2 else 0
        parent, offset = views[i] if use_views and i in views else (i, 0)
        d[3] = addr[parent] + offset
        if parent != i:
            d[0] |= VIEW
            d[12:16] = [d[7] & 65535, rows[parent][7] >> 16, 0, 0]
        yield i, parent, offset, DESC.pack(*d)


def original_trace(rows):
    data = Path(str(SOURCE) + ".tensors").read_bytes()
    result = []
    pos = 0
    for row in rows:
        length = size(row)
        result.append(data[pos:pos+length])
        pos += length
    assert pos == len(data)
    return result


def check(path, plan, steps):
    rows, ops, sources, addr, _ = plan
    gold = original_trace(rows)
    trace = Path(str(path) + ".tensors").read_bytes()
    pos = 0
    checked = set()
    # Reconstruct each full destination slot, including both untouched
    # channels and old contents left by previous assignments to this slot.
    memory = {}
    for i, parent, offset, _ in steps:
        target = addr[parent]
        span = size(rows[parent])
        if target not in memory:
            memory[target] = bytearray([0xa5]) * (65536 if target >= SCRATCH else B - A)
        dst = memory[target]
        pitch = rows[parent][7] >> 16
        count = rows[i][7] >> 16
        if i == parent:
            dst[:span] = gold[i]
        else:
            for channel in range(count):
                dst[offset+channel:span:pitch] = gold[i][channel::count]
        actual = trace[pos:pos+span]
        if actual != dst[:span]:
            delta = next((j for j, x in enumerate(actual) if x != dst[j]), len(actual))
            raise ValueError(f"{path.name} original op {i}, parent {parent}, byte {delta} differs")
        checked.add(i)
        if i != parent and i == max(sources[parent]):
            assert actual == gold[parent]
            checked.add(parent)
        pos += span
    assert pos == len(trace) and checked == set(ops)
    heads = [bytes(memory[addr[i]][:len(gold[i])]) for i in HEADS]
    assert heads == [gold[i] for i in HEADS]
    print(f"PASS {path.name} {len(steps)} steps, {len(trace)} trace bytes, "
          f"{len(checked)} logical outputs, {sum(map(len, heads))} head bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this test")
    plan = prepare()
    if not args.check:
        FOLDER.mkdir(parents=True, exist_ok=True)
    for name, views in (("ped_base", False), ("ped_p5", True)):
        path = FOLDER / (name + ".cmd")
        steps = list(schedule(plan, views))
        payload = b"".join(step[3] for step in steps)
        for suffix in ("", ".params", ".rgbx"):
            data = Path(str(SOURCE) + suffix).read_bytes() if suffix else payload
            output = Path(str(path) + suffix)
            if args.check:
                if data != output.read_bytes():
                    raise ValueError(f"{output} differs from expected inputs")
            else:
                output.write_bytes(data)
        if args.check:
            check(path, plan, steps)
        else:
            print(f"Wrote {path}, {len(steps)} steps")


if __name__ == "__main__":
    main()
