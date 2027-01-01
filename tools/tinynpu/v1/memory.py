"""Partition constants and allocate live tensors in the TinyNPU SDRAM map."""

from .abi import (
    BASE,
    LIST,
    PARAM2,
    SCRATCH,
    SCRATCH_BYTES,
    SDRAM_SIZE,
    SLOT_BYTES,
    WEIGHTED,
    A,
    B,
    C,
    tensor_bytes,
)
from .validation import require


def _second_bank(steps, records):
    """Select complete weighted records for bank 2 if bank 1 would overflow.

    Tables stay in bank 1. Bitset subset sum minimizes moved words, and a
    reconstruction in command order makes the result deterministic.
    """
    sizes = [(len(weight) + len(quant)) // 4 for weight, quant in records]
    total = sum(sizes)
    cap1, cap2 = (A - BASE) // 4, (LIST - PARAM2) // 4
    deficit = total - cap1
    if deficit <= 0:
        return set()
    require(deficit <= cap2, "Constants exceed the combined SDRAM parameter banks")
    candidates = [
        (i, size)
        for i, size in enumerate(sizes)
        if steps[i].get("device", "npu") == "npu" and steps[i]["code"] in WEIGHTED and size <= cap2
    ]
    mask = (1 << (cap2 + 1)) - 1
    history = [1]
    for _, size in candidates:
        old = history[-1]
        history.append(old | ((old << size) & mask))
    choices = history[-1] >> deficit
    require(choices != 0, "Cannot place complete weighted records in the two parameter banks")
    target = deficit + ((choices & -choices).bit_length() - 1)
    moved = set()
    for position in range(len(candidates) - 1, -1, -1):
        if history[position] & (1 << target):
            continue
        index, size = candidates[position]
        moved.add(index)
        target -= size
    require(target == 0, "Internal constant placement reconstruction error")
    return moved


def place_constants(steps, records):
    """Lay out each bank in command order and return per-command D4/D5 addresses."""
    moved = _second_bank(steps, records)
    params, params2 = bytearray(), bytearray()
    pointers = []
    for index, (weight, quant) in enumerate(records):
        if not weight:
            pointers.append((0, 0))
            continue
        base, bank = (PARAM2, params2) if index in moved else (BASE, params)
        wp = base + len(bank)
        # LUT and Softmax share D4 and D5. A weighted operation stores
        # quantization records immediately after its weight bytes.
        pointers.append((wp, wp + len(weight) if quant else wp))
        bank.extend(weight)
        bank.extend(quant)
    require(len(params) <= A - BASE and len(params2) <= LIST - PARAM2, "Internal parameter bank overflow")
    return bytes(params), bytes(params2), pointers


def slot_capacities(use_second_bank: bool) -> dict[int, int]:
    """Limit slot C to its non-overlapping prefix whenever bank 2 is live."""
    slots = {A: SLOT_BYTES, B: SLOT_BYTES, C: PARAM2 - C if use_second_bank else SLOT_BYTES}
    slots.update({base: SCRATCH_BYTES for base in range(SCRATCH, BASE + SDRAM_SIZE, SCRATCH_BYTES)})
    return slots


def allocate(steps, tensors, input_name, output_names, use_second_bank):
    """Choose the smallest free slot. Inputs remain live through each write.

    Graph outputs stay pinned until the host reads them, even when their
    last consumer ran earlier in the schedule.
    """
    slots = slot_capacities(use_second_bank)
    last_use = {}
    for i, step in enumerate(steps):
        for name in (step["x"], step["rhs"]):
            if name is not None:
                last_use[name] = i
    for name in output_names:
        last_use[name] = len(steps)

    require(tensor_bytes(tensors[input_name]) <= slots[A], "Input exceeds TN_A")
    live = {input_name: A}
    produced = {input_name}
    addresses = []
    for i, step in enumerate(steps):
        x, rhs, y = (step[k] for k in ("x", "rhs", "y"))
        require(
            x in live and (rhs is None or rhs in live),
            f"Command {i}: reads an address before its tensor is defined",
        )
        require(y not in produced, f"Command {i}: output tensor is not single assignment")
        size = tensor_bytes(tensors[y])
        available = [
            addr for addr, capacity in slots.items() if capacity >= size and addr not in live.values()
        ]
        require(
            available,
            f"Command {i} ({y}): no free slot for {size} bytes; "
            "reduce tensor sizes or simultaneous live branches",
        )
        dst = min(available, key=lambda addr: (slots[addr], addr))
        addresses.append((live[x], live[rhs] if rhs is not None else 0, dst))
        live[y] = dst
        produced.add(y)
        for name in {x, rhs, y} - {None}:
            if last_use.get(name, i) <= i:
                del live[name]
    require(all(name in live for name in output_names), "Graph output tensor was never produced")
    return addresses, {name: live[name] for name in output_names}
