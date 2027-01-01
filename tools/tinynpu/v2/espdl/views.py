"""Eliminate ordered Split/Concat copies before ESP-DL slot allocation."""

from collections import Counter, defaultdict
from math import prod

from ...v1 import abi


def _prefix(step, producers, shapes):
    """Return the two slices only if their concatenation restores a full parent."""
    if step.op != abi.CONCAT or step.view or step.flags:
        return None
    first, second = producers.get(step.x), producers.get(step.rhs)
    if any(s is None or s.op != abi.SLICE or s.view or s.flags for s in (first, second)):
        return None
    if first.x != second.x or shapes[first.x] != step.shape:
        return None
    # Retaining a large parent can leave no main slot for an intervening
    # residual. For example, the 416 detector's 52x52x64 parent cannot
    # spill into two scratch slots. Only extend scratch-sized lifetimes.
    if prod(step.shape) > abi.SCRATCH_BYTES:
        return None
    h, w, channels = step.shape
    width = first.shape[2]
    if (
        first.shape[:2] != (h, w)
        or second.shape != (h, w, channels - width)
        or not 0 < width < channels <= 1280
        or width % 4
        or channels % 4
        or first.scales != (0, 0, 0, 0)
        or second.scales != (width, 0, 0, 0)
    ):
        return None
    return first, second


def _can_read(step, name):
    # Residual and view share D12..D15. Reshaped inputs use a different
    # pixel grid, so replacing their strides would also be incorrect.
    return (
        step.op == abi.PW
        and step.x == name
        and step.rhs is None
        and step.view is None
        and not step.flags & ~abi.F_RELU
        and step.scales == (0, 0, 0, 0)
    )


def optimize(compiler) -> dict[str, int]:
    """Rewrite compact-output steps in place and return optimization counts.

    Replace CAT(SLICE(parent, 0), SLICE(parent, width)) with parent.
    Remove dead slices. For a surviving slice used only as PW input,
    make every reader reference the parent so allocation and spilling
    retain its entire lifetime. Outputs are always full-slot writes.
    """
    producers = {s.y: s for s in compiler.steps}
    alias, slices = {}, {}
    steps = []
    counts = Counter()
    for s in compiler.steps:
        s.x = alias.get(s.x, s.x)
        s.rhs = alias.get(s.rhs, s.rhs)
        pair = _prefix(s, producers, compiler.shapes)
        if pair is None or s.y in compiler.heads:
            steps.append(s)
            continue
        alias[s.y] = pair[0].x
        slices.update((part.y, part) for part in pair)
        counts["concat_prefix"] += 1

    users = defaultdict(list)
    for s in steps:
        users[s.x].append(s)
        if s.rhs is not None:
            users[s.rhs].append(s)
    for name, part in slices.items():
        if name in compiler.heads or not all(_can_read(s, name) for s in users[name]):
            continue
        for s in users[name]:
            s.x = part.x
            s.view = part.shape
            s.x_offset = part.scales[0]
            s.flags |= abi.F_VIEW
            s.scales = (compiler.shapes[part.x][2], s.shape[2], 0, 0)
            counts["view_pw"] += 1
        alias[name] = part.x
        counts["split_slice"] += 1

    compiler.steps = [s for s in steps if s.y not in alias]
    for name in alias:
        del compiler.shapes[name]
    return dict(counts)
