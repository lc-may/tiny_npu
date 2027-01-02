"""Keep long-lived skip tensors in unused tails of the v2 SDRAM slots.

Ordinary kernels only accept slot bases. During a gap between consumers,
MOVE can save a tensor above the active prefix of a main slot, then restore
it to another slot base before the next consumer. All transfers are part of
the same NPU command stream.
"""

from collections import defaultdict
from dataclasses import dataclass

from ...v1 import abi
from ...v1.memory import allocate, slot_capacities
from ...v1.validation import require
from ..isa import MAX_LAUNCHES


@dataclass(frozen=True)
class _Gap:
    tensor: object
    save: int  # Before this original launch, immediately after the last read.
    restore: int  # Before the next read.


def _lifetimes(steps, image, heads):
    uses = {image: [-1]}
    for i, step in enumerate(steps):
        code = step.get("code", 0)
        mode = step.get("scales", (0, 0, 0, 0))[3]
        require(
            step.get("device", "npu") == "npu"
            and 1 <= code <= abi.EW
            and not step.get("flags", 0) & abi.F_VIEW
            and not (code == abi.SOFTMAX and mode)
            and not (code == abi.PW and mode in (0x4D4D, 0x4C5554))
            and ("copies" not in step or (code == abi.SOFTMAX and bool(step["copies"])))
            and step.get("kind") != "MOVE",
            "Placement requires ordinary NPU operations with relocatable tensors",
        )
        require(step["x"] is not None and step["y"] is not None, f"Command {i}: missing tensor")
        for key in (step["x"], step["rhs"]):
            if key is not None:
                require(key in uses, f"Command {i}: undefined tensor {key}")
                if uses[key][-1] != i:
                    uses[key].append(i)
        y = step["y"]
        require(y not in uses, f"Command {i}: tensor is not single assignment")
        uses[y] = [i]

    last = {k: times[-1] for k, times in uses.items()}
    for key in heads:
        require(key in last, f"Missing output tensor {key}")
        last[key] = len(steps)
    gaps = []
    for key, times in uses.items():
        if key in heads or len(times) < 2:
            continue
        # Select at most one gap per tensor. Never move a graph output.
        start, end = max(zip(times, times[1:]), key=lambda pair: pair[1] - pair[0])
        if end > start + 1:
            gaps.append(_Gap(key, start + 1, end))
    return last, gaps


def _copy(src, dst, src_byte, dst_byte, size):
    from ..espdl.native import move_step

    # Contiguous rectangles. D13 advances one word after each row.
    remaining = size // 4
    src_word, dst_word = src_byte // 4, dst_byte // 4
    while remaining:
        rows = min(224, remaining) if remaining > 320 else 1
        width = min(320, remaining // rows)
        yield move_step(rows, width, 1, 1, src=src, dst=dst, src_offset=src_word, dst_offset=dst_word).pack()
        count = rows * width
        src_word += count
        dst_word += count
        remaining -= count


def _place(steps, image, heads, slots, sizes, last, storage, gaps):
    """Try a set of gaps. Return None if the pinned lifetimes cannot fit."""
    n = len(steps)
    starts, ends = defaultdict(list), defaultdict(list)
    available = [slots[storage]] * n
    offsets = {}
    for gap in sorted(gaps, key=lambda g: g.save):
        # Saves precede restores at the same boundary. Include both ends
        # in the overlap check so the old data survives the second save.
        span = slice(gap.save, gap.restore + 1)
        offset = min(available[span]) - sizes[gap.tensor]
        if offset < 0:
            return None
        available[span] = [offset] * (gap.restore + 1 - gap.save)
        offsets[gap.tensor] = offset
        starts[gap.save].append(gap.tensor)
        ends[gap.restore].append(gap.tensor)

    # A restored region can be overwritten by the very next launch.
    prefix = [slots[storage]] * n
    for gap in sorted(gaps, key=lambda g: g.save):
        prefix[gap.save : gap.restore] = [offsets[gap.tensor]] * (gap.restore - gap.save)
    if storage == abi.A and (image in offsets or sizes[image] > min(prefix[: last[image] + 1])):
        return None

    live = {image: abi.A}
    addresses, copies = [], defaultdict(list)

    def choose(key, i):
        # The entire live range must fit below future saves, including
        # the last read. MOVE cannot transfer within a single base slot.
        limit = 0 if key in offsets else min(prefix[i : last[key] + 1])
        choices = (
            (limit if base == storage else size, base)
            for base, size in slots.items()
            if base not in live.values()
        )
        return min((pair for pair in choices if pair[0] >= sizes[key]), default=(0, None))[1]

    for i, step in enumerate(steps):
        for key in starts.get(i, ()):
            copies[i].append((live.pop(key), storage, 0, offsets[key], sizes[key]))
        for key in ends.get(i, ()):
            dest = choose(key, i)
            if dest is None:
                return None
            live[key] = dest
            copies[i].append((storage, dest, offsets[key], 0, sizes[key]))
        x, rhs, y = step["x"], step["rhs"], step["y"]
        dest = choose(y, i)
        if dest is None:
            return None
        addresses.append((live[x], live.get(rhs, 0), dest))
        live[y] = dest
        for key in (x, rhs, y):
            if key is not None and last[key] == i:
                live.pop(key, None)

    moves = {i: [d for copy in transfers for d in _copy(*copy)] for i, transfers in copies.items()}
    if _launch_count(steps) + sum(map(len, moves.values())) > MAX_LAUNCHES:
        return None
    return addresses, {k: live[k] for k in heads}, moves


def _launch_count(steps):
    return sum(len(step.get("copies", (None,))) for step in steps)


def schedule(steps, tensors, image, heads, uses_bank2):
    """Return (addresses, output addresses, MOVE descriptors before each step).

    The first two results follow v1.memory.allocate. Keys of the third result
    are original step indices. The caller interleaves moves before encoding,
    so the ISA encoder checks the word budget on the entire stream.
    """
    launches = _launch_count(steps)
    require(0 < launches <= MAX_LAUNCHES, "Invalid NPU launch count")
    last, gaps = _lifetimes(steps, image, heads)
    sizes = {key: abi.tensor_bytes(tensors[key]) for key in last}
    from .device_io import check_copies

    for step in steps:
        if "copies" in step:
            check_copies(step["copies"], sizes[step["x"]], sizes[step["y"]])
    require(max(sizes.values()) <= abi.SLOT_BYTES, "Tensor larger than one main slot")
    slots = slot_capacities(uses_bank2)
    try:
        addresses, outs = allocate(steps, tensors, image, heads, uses_bank2)
        return addresses, outs, {}
    except ValueError as exc:
        failure = str(exc)
    # A long gap in a large tensor frees an entire main slot for the
    # intervening chain. Give these priority over spilling scratch tensors.
    gaps.sort(key=lambda g: (sizes[g.tensor] > abi.SCRATCH_BYTES, g.restore - g.save), reverse=True)
    for storage in (abi.C, abi.B, abi.A):
        selected = []
        for gap in gaps:
            if sizes[gap.tensor] > slots[storage] or (storage == abi.A and gap.tensor == image):
                continue
            if launches + 2 * (len(selected) + 1) > MAX_LAUNCHES:
                break
            selected.append(gap)
            result = _place(steps, image, heads, slots, sizes, last, storage, selected)
            if result is not None:
                return result
    raise ValueError(failure)
