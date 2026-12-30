"""Pick a residual producer and schedule it at its single ADD consumer.

The policy is shared between ONNX IR and the legacy single-output classifier
packages. The latter can already contain expensive fused ADDs.
"""
from collections import Counter
import struct

from .backend import (A, B, BASE, C, F_ADD, F_RELU, F_SILU, F_WINDOW, MAX_COMMANDS,
                      PARAM2, SCRATCH, SCRATCH_BYTES, SLOT_BYTES, _allocate)


_DESC = struct.Struct("<16I")
_CONV = (1, 2, 3, 14, 17)
_POST = F_RELU | F_SILU
_VIEW = 1 << 11


def residual_gain(step):
    """Heuristic for BL4 P6. Positive favors fusion. This is not cycle timing.

    Split ADD costs about 4 extra clocks per output word after subtracting
    the fused skip read and join. Fusion disables the next OC4 prefetch in
    tn_engine.sv. Charge one clock per potentially hidden weight word.
    Count tiles of four pixels in four 2048-word X banks (1024 for K=4).
    Spatial CONV3 and DW do not double-buffer the weight stream.
    """
    groups = step["cout"] // 4
    pixels = step["hout"] * step["wout"]
    gain = 4 * pixels * groups
    code = step["code"]
    if code not in (2, 14) or groups == 1:
        return gain
    k = step["cin"]
    if code == 14:
        if step["flags"] & F_WINDOW:
            k *= step["window"]["kh"] * step["window"]["kw"]
        elif k > 452:
            return gain  # Wide dense loads weights by tap.
        else:
            k *= 9
    # The ONNX pass runs before the backend checks window limits. Keep
    # invalid windows split so the backend emits its geometry diagnostic.
    if k <= 0 or k > 8192 or (step["flags"] & F_WINDOW and k > 2044):
        return 0
    tile = 4 * min(1024, 8192 // k)
    # At most two four-pixel DOT blocks can hide prefetch. K >= 2048
    # reuses the weight prefix during just the final block of each tile.
    blocks = 1 if k >= 2048 else 2
    whole, tail = divmod(pixels, tile)
    hidden = whole * blocks + min(blocks, (tail + 3) // 4)
    return gain - hidden * (k // 2) * (groups - 1)


def _uses(steps):
    return Counter(name for s in steps for name in (s["x"], s["rhs"]) if name is not None)


def _fuse(steps, outputs, tensors=None, *, force=False):
    # Delaying a producer until the ADD preserves topological order if its
    # only use is there. Graph outputs also count as consumers.
    refs = _uses(steps)
    refs.update(outputs)
    producer = {step["y"]: i for i, step in enumerate(steps)}
    removed = set()
    result = list(steps)
    for i, add in enumerate(steps):
        if (add["code"] != 4 or add["flags"] & ~_POST or
                add.get("device", "npu") != "npu"):
            continue
        inputs = add["x"], add["rhs"]
        if tensors is not None and any(tensors[n]["shape"] != tensors[add["y"]]["shape"]
                                       for n in inputs):
            continue
        choices = []
        for side, name in enumerate(inputs):
            j = producer.get(name)
            if j is None or j >= i or refs[name] != 1:
                continue
            p = steps[j]
            if (p["code"] not in _CONV or p["flags"] & ~F_WINDOW or p["rhs"] is not None or
                    p.get("device", "npu") != "npu" or
                    p["zm"] != (add["zr"] if side else add["zx"]) or
                    any(p[k] != add[k] for k in ("hout", "wout", "cout"))):
                continue
            score = residual_gain(p)
            if force or score > 0:
                choices.append((score, j, side))
        if not choices:
            continue
        # Prefer the latest producer on ties to limit live-range growth.
        _, j, side = max(choices)
        p = steps[j]
        scales = add["scales"]
        fused = dict(p, y=add["y"], rhs=inputs[1-side],
                     zr=add["zx"] if side else add["zr"], zy=add["zy"],
                     scales=scales[2:] + scales[:2] if side else scales,
                     flags=p["flags"] | F_ADD | add["flags"], clip=add["clip"],
                     fused_intermediate=p["y"])
        if tensors is not None:
            fused["mid_scale"] = tensors[p["y"]]["scale"]
        result[i] = fused
        removed.add(j)
    return [s for i, s in enumerate(result) if i not in removed]


def schedule_residuals(steps, tensors, output_names):
    """Choose either operand of each same-shape ADD, without mutating the IR."""
    planned = _fuse(steps, output_names, tensors)
    if len(planned) == len(steps):
        return steps
    # Delayed producers can extend the lifetime of large inputs. Consult
    # the backend with the actual parameter footprint before accepting.
    total = 0
    for s in planned:
        if s["weights"] is not None:
            total += ((s["cout"] + 3) & ~3) * (s["weights"].shape[1] + 12)
        elif s["table"] is not None:
            total += len(s["table"])
    try:
        _allocate(planned, tensors, steps[0]["x"], output_names, total > A - BASE)
    except ValueError:
        return steps
    return planned


def _decode(rows):
    """Give each full-slot write a distinct tensor ID, even for reused slots."""
    steps = []
    latest = {A: -1}
    for i, d in enumerate(rows):
        code = d[0] & 255
        if d[0] >> 24 != 1 or not 1 <= code <= 22:
            raise ValueError("Expected TinyNPU v1 NPU descriptors")
        if d[1] not in latest or d[2] and d[2] not in latest:
            raise ValueError("Expected a single-input program with complete slot writes")
        z = d[10]
        step = dict(code=code, x=latest[d[1]], rhs=latest[d[2]] if d[2] else None,
                    y=i, row=d, flags=d[0] & 0xff00, cin=d[7] & 65535, cout=d[7] >> 16,
                    hout=d[8] & 65535, wout=d[8] >> 16, clip=d[11] & 65535,
                    zx=z & 255, zm=z >> 8 & 255, zr=z >> 16 & 255, zy=z >> 24,
                    scales=d[12:])
        if step["flags"] & F_WINDOW:
            step["window"] = dict(kh=1 + (d[11] >> 20 & 15), kw=1 + (d[11] >> 16 & 15))
        steps.append(step)
        latest[d[3]] = i
    return steps


def _expand(steps):
    """Undo expensive pre-existing fusions, keeping the MAC INT8 rounding point."""
    for s in steps:
        if not (s["flags"] & F_ADD) or residual_gain(s) >= 0:
            yield s
            continue
        mid = -2 - s["y"]  # -1 denotes the input, nonnegative IDs are original outputs.
        yield dict(s, y=mid, rhs=None, zr=0, zy=s["zm"], flags=s["flags"] & F_WINDOW,
                   scales=(0, 0, 0, 0))
        co = s["cout"]
        shape = s["row"][8]
        # Rebuild a unit-stride ADD with no weight pointers or window data.
        row = (0x01010004, 0, 0, 0, 0, 0, shape, co | co << 16, shape, 0, 0, 0, 0, 0, 0, 0)
        yield dict(s, x=mid, code=4, cin=co, zx=s["zm"], flags=s["flags"] & _POST, row=row)


def _pack(steps, original, second_bank):
    slots = {A: SLOT_BYTES, B: SLOT_BYTES, C: PARAM2-C if second_bank else SLOT_BYTES}
    slots.update({SCRATCH + SCRATCH_BYTES*i: SCRATCH_BYTES for i in range(10)})
    live = {-1: A}
    refs = _uses(steps)
    packed = bytearray()
    for s in steps:
        d = list(s["row"])
        x, rhs, y = s["x"], s["rhs"], s["y"]
        d[1] = live[x]
        d[2] = live[rhs] if rhs is not None else 0
        size = s["hout"] * s["wout"] * ((s["cout"] + 3) & ~3)
        free = [a for a in slots if a not in live.values() and slots[a] >= size]
        if not free:
            return None
        preferred = original[y][3] if y >= 0 else None
        d[3] = min(free, key=lambda a: (a != preferred, slots[a], a))
        if y == len(original)-1 and d[3] != preferred:
            return None
        d[0] = (d[0] & ~0xff00) | s["flags"]
        d[10] = s["zx"] | s["zm"] << 8 | s["zr"] << 16 | s["zy"] << 24
        d[11] = (d[11] & 0xffff0000) | s["clip"]
        d[12:] = s["scales"]
        packed.extend(_DESC.pack(*d))
        if refs[y]:
            live[y] = d[3]
        for name in (x, rhs):
            if name is not None:
                refs[name] -= 1
                if not refs[name]:
                    del live[name]
    return bytes(packed)


def optimize_commands(data: bytes, *, second_bank=False, policy="cost"):
    """Optimize a validated, single-input classifier with one final output.

    Returns commands and the original output ID for each resulting step.
    None denotes a new intermediate. Weights and the final address are fixed.
    View programs are left unchanged. Use policy='all' for
    the control with every eligible residual fused regardless of prefetch.
    """
    if policy not in ("cost", "all"):
        raise ValueError("Expected cost or all")
    if not data or len(data) % _DESC.size or len(data) > MAX_COMMANDS * _DESC.size:
        raise ValueError("Invalid command length")
    rows = list(_DESC.iter_unpack(data))
    unchanged = data, list(range(len(rows)))
    if any(d[0] & _VIEW for d in rows):
        return unchanged
    steps = _decode(rows)
    if policy == "cost":
        steps = list(_expand(steps))
    steps = _fuse(steps, [len(rows)-1], force=policy == "all")
    if len(steps) > MAX_COMMANDS:
        return unchanged
    second_bank = second_bank or any(d[4] >= PARAM2 or d[5] >= PARAM2 for d in rows)
    commands = _pack(steps, rows, second_bank)
    if commands is None:
        return unchanged
    return commands, [s["y"] if s["y"] >= 0 else None for s in steps]
