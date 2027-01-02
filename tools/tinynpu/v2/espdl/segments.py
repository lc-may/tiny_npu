"""Compile connected INT8 regions and run them between host graph operations.

Each region has one external activation input and one live output. No
cut may lose a skip edge. The UART policy maximizes offloaded Conv/Gemm
MACs under an explicit, per-inference transfer budget. The compute policy
also tiles layers that cannot fit directly in the v2 tensor slots.
"""

from collections import Counter
from dataclasses import dataclass, replace
from math import prod

import numpy as np

from ...v1 import abi
from . import compiler, package, wide

UART_BYTES = 512 * 1024


@dataclass
class Region:
    start: int
    end: int  # exclusive
    src: str
    dst: str
    program: compiler.Program
    macs: int
    traffic: int


def macs(g, n):
    """Logical multiplications for Conv and Gemm only. Excludes padding."""
    if n.op not in ("Conv", "Gemm"):
        return 0
    w = g.shapes[n.inputs[1]]
    k = prod(w[:-2]) * (w[-2] if n.attrs.get("group", 1) == 1 else 1)
    return k * prod(g.shapes[n.outputs[0]])


def _candidates(g, target, budget):
    last = {k: i for i, n in enumerate(g.nodes) for k in n.inputs}
    last.update(dict.fromkeys(g.outputs, len(g.nodes)))
    for i, start in enumerate(g.nodes):
        if start.op not in ("Conv", "Gemm") or start.attrs.get("quant_type") != "S8":
            continue
        src = start.inputs[0]
        # Flatten rows for non-vector Gemm and multi-row 1x1 projections
        # in the tiled path. The regular compiler needs a single NHWC input.
        if g.shapes[src][0] != 1:
            continue
        produced = set()
        cost = ops = 0
        for j in range(i, min(i + 32, len(g.nodes))):
            n = g.nodes[j]
            if any(k and k != src and k not in produced and k not in g.constants for k in n.inputs):
                break
            if any(g.dtypes[k] != "int8" for k in n.outputs):
                break
            if n.op in ("Conv", "Gemm"):
                cost += g.constants[n.inputs[1]].nbytes
                ops += macs(g, n)
                if cost > budget:
                    break
            produced.update(n.outputs)
            live = [k for k in produced if last.get(k, -1) > j]
            if len(live) != 1 or live[0] not in n.outputs:
                continue
            dst = live[0]
            sub = replace(g, inputs=[src], outputs=[dst], nodes=g.nodes[i : j + 1])
            try:
                p = compiler.Compiler(sub, target).compile()
            except compiler.Unsupported:
                break
            length = prod(p.input_shape) if p.folded else prod(compiler.physical(p.input_shape))
            if length > abi.SLOT_BYTES or len(p.heads) != 1:
                break
            traffic = length + len(p.params) + len(p.params2) + len(p.cmd) + p.heads[0]["bytes"]
            if traffic <= budget:
                yield Region(i, j + 1, src, dst, p, ops, traffic)


def partition(g, target, policy, budget=UART_BYTES):
    if policy not in ("compute", "wide", "uart", "native", "native_uart") or target not in ("s3", "p4"):
        raise ValueError("Unknown execution policy or ESP target")
    if policy not in ("uart", "native_uart"):
        # Prefer the longest eligible connected region at each cut.
        selected = {}
        end = 0
        for r in _candidates(g, target, abi.SDRAM_SIZE):
            if r.start >= end or r.start in selected:
                selected[r.start] = r
                end = r.end
        return selected
    # Weighted interval scheduling with a sparse Pareto frontier. Equal
    # MACs prefer more device nodes and then fewer bytes on the link.
    frontier = {0: (0, 0, ())}
    pending = {}
    candidates = iter(_candidates(g, target, budget))
    r = next(candidates, None)
    for i in range(len(g.nodes) + 1):
        if i in pending:
            for size, entry in pending.pop(i).items():
                if size not in frontier or frontier[size][:2] < entry[:2]:
                    frontier[size] = entry
            best = (-1, -1)
            for size in sorted(frontier):
                if frontier[size][:2] <= best:
                    del frontier[size]
                else:
                    best = frontier[size][:2]
        while r and r.start == i:
            group = pending.setdefault(r.end, {})
            for size, (total, count, prev) in frontier.items():
                new = size + r.traffic
                score = total + r.macs, count + r.end - r.start
                if new <= budget and (new not in group or score > group[new][:2]):
                    group[new] = (*score, prev + (r,))
            r = next(candidates, None)
    return {r.start: r for r in frontier[max(frontier)][2]}


def c_run(program, image):
    _, (raw,), _ = package._replay(program, image)
    return raw


def _one(g, n, values, target, state):
    args = [values[k] if k else None for k in n.inputs]
    # Load special operators only for graphs that require them.
    from . import ltdetr

    evaluate = ltdetr.evaluate if n.op in ltdetr.OPS else wide.evaluate
    outputs = evaluate(g, n, args, target, state)
    for k, value in zip(n.outputs, outputs, strict=True):
        if value.shape != g.shapes[k] or value.dtype != g.dtypes[k]:
            raise ValueError(f"{n.name}: wrong shape or dtype for {k}")
        values[k] = value


def _same(name, actual, expected):
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise ValueError(f"{name}: invalid device output")
    if not np.array_equal(actual, expected):
        bad = int(np.argmax(actual.ravel() != expected.ravel()))
        raise ValueError(
            f"{name}: NPU differs at {bad}: {actual.flat[bad]} vs {expected.flat[bad]}, "
            f"{np.count_nonzero(actual != expected)} codes"
        )


def execute(g, feeds, target, run=c_run, *, policy="compute", budget=UART_BYTES, check=False):
    """Execute with real segment outputs. check=True independently recomputes every cut."""
    from . import digits, dynamic, native, tiling, wide_mac

    if set(feeds) != set(g.inputs):
        raise ValueError("Mismatched graph inputs")
    for k, a in feeds.items():
        if a.dtype != g.dtypes[k] or a.shape != g.shapes[k]:
            raise ValueError(f"Expected {k} {g.shapes[k]} {g.dtypes[k]}")
    # The board regression caps S8 regions separately from the new op tests.
    # It exercises complete attention products, Q22 rows and the small P5
    # box projection without retransmitting every im2col tile over UART.
    uart = policy in ("uart", "native_uart")
    extended = policy in ("native", "native_uart")
    regions = partition(g, target, policy, budget)
    if policy == "native" and run is c_run:
        # Each DOT or Q22 tile completely initializes its own X, W and Y.
        # Keep one C-model SDRAM allocation across thousands of these tiles.
        import ctypes

        ram = ctypes.create_string_buffer(abi.SDRAM_SIZE)

        def run(program, image):
            if len(program.steps) != 1 or not isinstance(program.steps[0], native.Step):
                return c_run(program, image)
            _, (raw,), _ = package._replay(program, image, ram=ram)
            return raw

    values = {**g.constants, **feeds}
    uses = Counter(k for n in g.nodes for k in n.inputs)
    uses.update(g.outputs)
    state = {}
    schedule = []
    i = 0
    while i < len(g.nodes):
        n = g.nodes[i]
        region = regions.get(i)
        stop = region.end if region else i + 1
        dst = region.dst if region else n.outputs[0]
        kind = "host"
        if region:
            kind = "stream"
            p = region.program
            x = values[region.src]
            raw = run(p, p.image(x))
            shape = g.shapes[dst]
            out = np.frombuffer(raw, np.int8).reshape(*shape[:-1], abi.align4(shape[-1]))[..., : shape[-1]]
        elif (
            extended
            and native.supports(g, n)
            and (not uart or (g.shapes[dst][-1] == 4 and prod(g.shapes[dst]) <= 1600))
        ):
            kind = "dot16"
            out = native.execute(g, n, values[n.inputs[0]], target, run)
        elif (
            extended
            and i + 1 < len(g.nodes)
            and uses[n.outputs[0]] == 1
            and native.supports_softmax(g, n, g.nodes[i + 1])
        ):
            kind = "q22"
            stop = i + 2
            quant = g.nodes[i + 1]
            dst = quant.outputs[0]
            out = native.softmax(g, n, quant, values[n.inputs[0]], target, run)
        elif digits.supports(g, n):
            kind = "digits"
            out = digits.execute(g, n, values[n.inputs[0]], target, run)
        elif policy == "wide" and wide_mac.supports(g, n):
            kind = "wide"
            out = wide_mac.execute(g, n, values[n.inputs[0]], target, run)
        elif policy != "uart" and dynamic.supports(g, n):
            kind = "dynamic"
            out = dynamic.execute(g, n, [values[k] for k in n.inputs], target, run)
        elif tiling.supports(g, n) and (not uart or (n.op == "Conv" and len(g.shapes[n.inputs[0]]) == 3)):
            kind = "tiled"
            out = tiling.execute(g, n, values[n.inputs[0]], target, run)
        if kind == "host" or check:
            for j in range(i, stop):
                _one(g, g.nodes[j], values, target, state)
        if kind != "host":
            if check and kind == "q22":
                integer = native.softmax_reference(g, n, quant, values[n.inputs[0]], target)
                _same(f"Q22 nodes {i}..{stop - 1} {dst}", out, integer)
                if np.max(np.abs(out.astype(np.int16) - values[dst])) > 1:
                    raise ValueError(f"Q22 nodes {i}..{stop - 1} differ by more than one code from FP32")
            elif check:
                _same(f"nodes {i}..{stop - 1} {dst}", out, values[dst])
            values[dst] = np.ascontiguousarray(out)
        for j in range(i, stop):
            node = g.nodes[j]
            schedule.append(
                {"index": j, "name": node.name, "op": node.op, "kind": kind, "macs": macs(g, node)}
            )
            for k in node.inputs:
                uses[k] -= 1
                if not uses[k]:
                    values.pop(k, None)
        i = stop
    if all(row["kind"] == "host" for row in schedule):
        raise compiler.Unsupported("No hardware region for this graph")
    return {k: values[k] for k in g.outputs}, schedule
