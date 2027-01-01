"""Fold single-use pointwise/depthwise outputs into a byte lookup."""

from collections import Counter

from ...v1 import abi

MARKER = 0x004C5554


def optimize(compiler):
    # A secondary-bank relocation could move the table into tensor C.
    # Keep that case as a standalone operation.
    if len(compiler.params) > abi.A - abi.BASE:
        return
    uses = Counter(t for s in compiler.steps for t in (s.x, s.rhs))
    # Gate branches for EW Mul are often scheduled between producer
    # and lookup. Match the tensor edge instead of instruction adjacency.
    producers = {s.y: s for s in compiler.steps}
    result = []
    for s in compiler.steps:
        p = producers.get(s.x)
        if (
            s.op == abi.LUT
            and p is not None
            and p.op in (abi.PW, abi.DW)
            and not p.flags & ~(abi.F_RELU | abi.F_WINDOW)
            and p.scales == (0, 0, 0, 0)
            and p.y == s.x
            and s.x not in compiler.heads
            and uses[s.x] == 1
            and p.shape == s.shape
            and not s.flags
            and s.scales == (0, 0, 0, 0)
        ):
            p.y = s.y
            p.flags |= abi.F_SILU
            p.scales = (0, 0, 0, MARKER)
            p.table = s.w
            del compiler.shapes[s.x]
        else:
            result.append(s)
    compiler.steps = result
