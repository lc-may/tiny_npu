"""One NPU region between two optional LiteRT subgraphs, retaining live skips."""

from dataclasses import asdict, dataclass
from math import prod
from struct import pack, pack_into
from types import SimpleNamespace

from . import compiler


@dataclass(frozen=True)
class Region:
    start: int
    end: int  # exclusive
    src: int
    dst: int

    def describe(self, nodes):
        return dict(
            **asdict(self),
            host_before=[k for k, _ in nodes[: self.start]],
            host_after=[k for k, _ in nodes[self.end :]],
        )


def edges(m, g, nodes):
    """Identify non-constant operands. An optional input has ID -1."""

    def live(k):
        return k >= 0 and m.Buffers(g.Tensors(k).Buffer()).DataLength() == 0

    used = [{int(k) for k in op.InputsAsNumpy() if live(k)} for _, op in nodes]
    made = [set(map(int, op.OutputsAsNumpy())) for _, op in nodes]
    return used, made


def _candidates(m, g, nodes, failed_at=None):
    # Try the whole prefix leading up to the first failure and long regions
    # ending just before a reduction. Keep the ordinary bounded search, too.
    used, made = edges(m, g, nodes)
    last = {k: i for i, inputs in enumerate(used) for k in inputs}
    last.update(dict.fromkeys(map(int, g.OutputsAsNumpy()), len(nodes)))
    t = g.Tensors
    stops = {j for j, (op, _) in enumerate(nodes) if op in ("REDUCE_MAX", "ARG_MAX", "GATHER_ND")}
    if failed_at:
        stops.add(failed_at)
    for i, (kind, first) in enumerate(nodes):
        prefix = i == 0 and bool(failed_at) and kind in ("QUANTIZE", "PAD")
        if (kind not in compiler.OPTIONS and not prefix) or len(used[i]) != 1:
            continue
        src = first.Inputs(0)
        if compiler.TYPES[t(src).Type()] not in (("UINT8", "INT8") if prefix else ("INT8",)):
            continue
        generated = set()
        macs = 0
        long_end = next((s for s in sorted(stops) if s > i), i)
        for j in range(i, min(max(long_end, i + 64), len(nodes))):
            k, op = nodes[j]
            if used[j] - generated - {src} or len(made[j]) != 1:
                break
            dst = op.Outputs(0)
            if compiler.TYPES[t(dst).Type()] != "INT8":
                break
            if k in compiler.OPTIONS:
                macs += prod(compiler.shape(t(op.Inputs(1)))) * prod(compiler.shape(t(dst))[:-1])
            generated.update(made[j])
            if j + 1 > i + 64 and j + 1 != long_end:
                continue
            if (
                macs
                and (k in compiler.OPTIONS or j + 1 == long_end)
                and {v for v in generated if last.get(v, -1) > j} == {dst}
            ):
                yield macs, Region(i, j + 1, src, dst)


@dataclass(frozen=True)
class OutputRegion:
    """All nodes except independent DEQUANTIZE leaves in output order."""

    start: int
    end: int
    src: int
    dst: list[int]
    host_indices: list[int]

    def describe(self, nodes):
        return dict(**asdict(self), host_before=[], host_after=[nodes[i][0] for i in self.host_indices])


def _quantized_heads(m, g, nodes, npu_io):
    # Detection heads can occur between backbone layers. Only remove leaves
    # whose values are never consumed by the graph itself.
    leaves = {
        int(op.Outputs(0)): (i, int(op.Inputs(0)))
        for i, (k, op) in enumerate(nodes)
        if k == "DEQUANTIZE" and op.OutputsLength() == op.InputsLength() == 1
    }
    used = {int(x) for _, op in nodes for x in op.InputsAsNumpy()}
    outputs = list(map(int, g.OutputsAsNumpy()))
    if any(y not in leaves or y in used for y in outputs):
        raise ValueError("Expected independent terminal dequantizations")
    indices, heads = map(list, zip(*(leaves[y] for y in outputs)))
    if len(set(heads)) != len(heads):
        raise ValueError("Expected distinct quantized outputs")
    for x, y in zip(heads, outputs, strict=True):
        compiler.q(g.Tensors(x))
        if compiler.TYPES[g.Tensors(y).Type()] != "FLOAT32" or compiler.shape(g.Tensors(x)) != compiler.shape(
            g.Tensors(y)
        ):
            raise ValueError("Invalid output dequantization")
    keep = [i for i in range(len(nodes)) if i not in indices]
    view = SimpleNamespace(
        Tensors=g.Tensors,
        Inputs=g.Inputs,
        InputsLength=g.InputsLength,
        Outputs=heads.__getitem__,
        OutputsLength=g.OutputsLength,
    )
    row = {"cpu": []}
    program = compiler.lower(m, view, [nodes[i] for i in keep], row)
    if [h["name"] for h in program.heads] != heads or program.image != g.Inputs(0):
        raise ValueError("Quantized head interface mismatch")
    for step in program.steps:
        step["node"] = keep[step["node"]]
    region = OutputRegion(0, len(nodes), program.image, heads, indices)
    if npu_io:
        row["omitted_io"] = region.describe(nodes)
        return program, None, row
    return program, region, row


def select(m, g, nodes, staged, npu_io=False):
    """Prefer the whole graph, then host I/O only, then a single weighted region."""
    row = {"cpu": []}
    failed_at = None
    # Keep the explicit quantized-core contract even when a device-side
    # dequantization is possible. Otherwise try to retain the original I/O.
    if npu_io and g.OutputsLength() > 1:
        if all(compiler.TYPES[g.Tensors(y).Type()] == "INT8" for y in g.OutputsAsNumpy()):
            return compiler.lower(m, g, nodes, row), None, row
        return _quantized_heads(m, g, nodes, True)
    if not npu_io:
        try:
            whole = compiler.lower(m, g, nodes, row)
        except ValueError as exc:
            if not staged:
                raise
            reason = str(exc)
            if isinstance(exc, compiler.NodeError):
                failed_at = exc.index
        else:
            return whole, None, row
    if g.OutputsLength() > 1:
        try:
            return _quantized_heads(m, g, nodes, False)
        except ValueError:
            pass
    row = {"cpu": []}
    try:
        program = compiler.lower(m, g, nodes, row, device_io=False)
    except ValueError:
        if not staged:
            raise
    else:
        if not row["cpu"]:
            return program, None, row
        # Execute actual boundary nodes in LiteRT, including reshapes on the same side of a cut.
        produced = {int(v): i + 1 for i, (_, op) in enumerate(nodes) for v in op.OutputsAsNumpy()}
        start = produced.get(program.image, 0)
        end = produced[program.head]
        region = Region(start, end, program.image, program.head)
        if npu_io:
            dropped = region.describe(nodes)
            allowed = {"QUANTIZE", "DEQUANTIZE", "RESHAPE", "SHAPE", "STRIDED_SLICE", "PACK", "TRANSPOSE"}
            if set(dropped["host_before"] + dropped["host_after"]) - allowed:
                raise ValueError("--npu-io cannot remove internal computations")
            row["omitted_io"] = dropped
            return program, None, row
        return program, region, row

    for _, region in sorted(
        _candidates(m, g, nodes, failed_at), key=lambda v: (-v[0], v[1].start, -v[1].end)
    ):
        view = SimpleNamespace(
            Tensors=g.Tensors,
            InputsLength=lambda: 1,
            OutputsLength=lambda: 1,
            Inputs=lambda _: region.src,
            Outputs=lambda _: region.dst,
        )
        row = {"cpu": [], "whole_graph_error": reason}
        try:
            program = compiler.lower(m, view, nodes[region.start : region.end], row)
        except ValueError:
            continue
        if not row["cpu"] and not program.pre and not program.post:
            return program, region, row
    raise ValueError(f"No supported INT8 weighted region. Whole graph: {reason}")


def cpu(data, g, start, end, feeds, outputs):
    """Run only the selected LiteRT operators. Tensor numbers remain unchanged."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    if start == end:
        return {k: feeds[k] for k in outputs}
    buf = bytearray(data)
    tab = g._tab

    def vector(field, ids):
        # TFLite SubGraph inputs and outputs are vectors of int32 tensor indices.
        offset = tab.Offset(field)
        if not offset:
            raise ValueError("Missing subgraph tensor vector")
        pos = tab.Pos + offset
        buf.extend(bytes(-len(buf) % 4))
        pack_into("<I", buf, pos, len(buf) - pos)
        buf.extend(pack("<I" + "i" * len(ids), len(ids), *ids))

    vector(6, feeds)
    vector(8, outputs)
    # A vector of table offsets is relative to its own elements. Move the
    # length field into the discarded prefix without moving any retained offsets.
    offset = tab.Offset(10)
    pos = tab.Vector(offset) - 4 + 4 * start
    pack_into("<I", buf, tab.Pos + offset, pos - tab.Pos - offset)
    pack_into("<I", buf, pos, end - start)
    net = Interpreter(
        model_content=bytes(buf), num_threads=1, experimental_op_resolver_type=OpResolverType.BUILTIN_REF
    )
    net.allocate_tensors()
    for k, val in feeds.items():
        net.set_tensor(k, val)
    net.invoke()
    return {k: net.get_tensor(k) for k in outputs}


def execute(data, graph, region, x, run):
    """Feed live prefix values and the real NPU result to the suffix."""
    m, g, nodes = graph
    inputs = list(map(int, g.InputsAsNumpy()))
    outputs = list(map(int, g.OutputsAsNumpy()))
    used, made = edges(m, g, nodes)
    i, end = region.start, region.end
    if not (0 <= i < end <= len(nodes)) or len(inputs) != 1:
        raise ValueError("Invalid TFLite region")
    tail = set.union(set(outputs), *used[end:]) - set.union(set(), *made[end:])
    skips = tail - {region.dst}
    prefix = set.union(set(inputs), *made[:i])
    if region.dst not in made[end - 1] or region.dst not in tail or not (skips | {region.src}) <= prefix:
        raise ValueError("TFLite cut loses a live tensor")
    values = cpu(data, g, 0, i, {inputs[0]: x}, sorted(skips | {region.src}))
    values[region.dst] = run(values[region.src])
    return cpu(data, g, end, len(nodes), {k: values[k] for k in sorted(tail)}, outputs)
