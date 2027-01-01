"""Fuse a single-consumer PW projection with its immediate residual Add."""

from collections import Counter
from dataclasses import replace

from tools.tinynpu.v1 import abi


def _join(pw, add, uses, shapes):
    if (
        pw.op != abi.PW
        or pw.flags
        or pw.view is not None
        or pw.rhs
        or uses[pw.y] != 1
        or pw.x_offset
        or pw.table
        or any(pw.scales)
        or add.op not in (abi.ADD, abi.EW)
        or any(add.pads)
        or add.flags & ~(abi.F_RELU | abi.F_SILU)
        or add.view is not None
        or add.x_offset
        or add.table
        or pw.y not in (add.x, add.rhs)
        or pw.shape != add.shape
        or add.rhs is None
    ):
        return None
    mul_a, shift_a, mul_b, shift_b = add.scales
    rhs = add.rhs
    if pw.y == rhs:
        # The shared Q16 mode always lives on D15, even after swapping terms.
        rhs = add.x
        mul_a, shift_a, mul_b, shift_b = mul_b, shift_b & 31, mul_a, shift_a | (shift_b & 32)
    if shapes[rhs] != add.shape:
        return None
    return replace(
        pw,
        y=add.y,
        rhs=rhs,
        flags=abi.F_ADD | add.flags,
        clip=add.clip,
        scales=(mul_a, shift_a, mul_b, shift_b),
    )


def candidates(compiler):
    uses = Counter(t for s in compiler.steps for t in (s.x, s.rhs) if t is not None)
    uses.update(compiler.heads.keys())
    for i, (pw, add) in enumerate(zip(compiler.steps, compiler.steps[1:])):
        joined = _join(pw, add, uses, compiler.shapes)
        if joined is not None:
            yield i, joined


def optimize(compiler, policy="estimated"):
    if policy not in ("all", "estimated", "off") and not callable(policy):
        raise ValueError("Unknown residual policy")
    joins = {}
    counts = Counter()
    for index, joined in candidates(compiler):
        counts["eligible"] += 1
        ci = compiler.shapes[joined.x][2]
        if callable(policy):
            keep = policy(index, joined, ci)
        else:
            # BL4 DV with 19 projection shapes showed regressions for
            # 480, 576 and 960 inputs when F_ADD disabled prefetch.
            keep = policy == "all" or (policy == "estimated" and ci <= 384)
        if keep:
            counts["residual"] += 1
            joins[index] = joined
    if joins:
        for i in joins:
            del compiler.shapes[compiler.steps[i].y]
        compiler.steps = [joins.get(i, s) for i, s in enumerate(compiler.steps) if i - 1 not in joins]
    return dict(counts)
