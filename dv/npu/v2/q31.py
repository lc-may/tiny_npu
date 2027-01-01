"""Stage v2 double-rounding tests from the immutable P7 classifier packages.

Run python -B -m dv.npu.v2.q31 [v2_q31] [--gap-raw] in the SDK U55
environment. The default gold is the unfused NumPy conv_double replay.
It keeps the original ADD, FC and softmax arithmetic. It is not a claim
of bit-exact agreement with LiteRT. --gap-raw additionally rounds the
signed codes directly in the same-domain global AVERAGE_POOL_2D.
--add16 also requires every ADD input pair to match the common-scale
reference. --all-pairs emits those pairs as a separate device suite.

    python -B -m dv.npu.v2.q31 v2_exact --gap-raw --add16
    python -B -m dv.npu.v2.q31 v2_add16 --all-pairs
    python -B -m dv.npu.v2.q31 --verify-exact
"""

import argparse
from copy import deepcopy
import csv
import ctypes as ct
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
import json
from math import floor
from pathlib import Path
from struct import pack
import tempfile

from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType
import flatbuffers
import numpy as np

from evaluation.npu.v2.design.rounding import ARTIFACTS, CASES, REPORTS, add, program, replay
from sdk.app.u55_models.tools.audit import graph
from tools.tinynpu.v1.abi import (
    A,
    B,
    C,
    ADD,
    EW,
    F_ADD,
    BASE,
    CONVOLUTIONS,
    DESC_FIELDS,
    GAP,
    OP_NAMES,
    PARAM2,
    PW,
    SDRAM_SIZE,
    npu_header,
)
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.graph.q31 import compile_q31, normalized_multiplier
from tools.tinynpu.v2.graph.add16 import ADD16, compile_add16
from tools.tinynpu.v2.isa import decode, encode

from .suite import KEYS, LIST, P1, bind, checked_name, contents, packet


def fixture(folder, name, stream, image, heads, gold, constants, *, resident=False):
    case = dict(
        name=name,
        count=len(decode(stream)) // 64,
        words=len(stream) // 4,
        heads=heads,
        cmd=packet(folder, name + ".cmd", LIST, stream),
        image=packet(folder, name + ".rgbx", A - BASE, image),
    )
    if resident:
        case["resident"] = constants
    else:
        case.update(constants)
    if heads:
        if sum(h["bytes"] for h in heads) != len(gold):
            raise ValueError("Output length mismatch")
        (folder / (name + ".gold")).write_bytes(gold)
    return case


def edge_cases(folder):
    # All input codes, all lanes, mixed legacy/Q31 records within an OC4.
    # Bias-only lanes exercise INT32 endpoints and shift 31. Opposite
    # signs at an exact first-stage half must round toward +infinity.
    samples = list(range(-128, 128)) + [-3, -1, 1, 3, 5]
    h, w = 9, 29
    image = bytes(v & 255 for v in samples for _ in range(4))
    m = (1 << 31) - 1
    rows = [
        (1, 0, 1 << 30, 32),
        (1, 0, 1, 1),
        (-1, -1, 1 << 30, 33),
        (1, 1, 1 << 30, 34),
        (0, -(1 << 31), m, 63),
        (0, m, m, 63),
        (0, 2240, 1269067171, 35),
        (0, -2240, 1269067171, 35),
        (127, 73, m, 32),
        (-128, -81, m, 32),
        (1, -113, 1 << 30, 32),
        (-1, 31, 1 << 30, 33),
    ]
    co = len(rows)
    addresses = A, 0, B, BASE, BASE + 4 * co
    shape = h, w, 4, co, h, w
    zeros = 0, -7, 0, -7
    desc = DESC_FIELDS.pack(
        npu_header(PW), *addresses, *shape, *([0] * 4), *zeros, -128, 127, 0, *([0] * 4)
    )
    # Only the first input channel contributes to each output lane.
    weights = b"".join(bytes(r[0] & 255 for r in rows[i : i + 4]) + bytes(12) for i in range(0, co, 4))
    params = weights + b"".join(pack("<iII", bias, mul, s) for _, bias, mul, s in rows)
    gold = bytearray()
    for x in samples:
        for wgt, bias, mul, shift in rows:
            p = (x * wgt + bias) * mul
            if shift & 32:
                p = floor(Fraction(p, 1 << 31) + Fraction(1, 2))
            q = Fraction(p, 1 << (shift & 31))
            y = int(abs(q) + Fraction(1, 2)) * (-1 if q < 0 else 1) - 7
            gold.append(max(-128, min(127, y)) & 255)
    for bad in (False, True):
        name = "q31_shift64" if bad else "q31_mixed"
        data = bytearray(params)
        if bad:
            data[4 * co + 11 * 4] = 64  # last shift in the first OC4 parameter burst
        constants = dict(params=packet(folder, name + ".params", 0, data))
        heads = [] if bad else [dict(address=B, bytes=len(gold), stride=0)]
        case = fixture(folder, name, encode(desc), image, heads, gold, constants)
        if bad:
            case.update(
                count=0, expected_status=0x404, expected_index=0, read_words=h * w + 16, write_words=0
            )
        else:
            case.update(read_words=h * w + 16 * (co // 4), write_words=len(gold) // 4)
        yield case


def joins(rows, steps):
    """Map each P7 join to the unfused ADD, including swapped branches."""
    j = 0
    for i, d in enumerate(rows):
        j += int(bool(d[0] & F_ADD))
        old, _, _, _, scales = steps[j]
        if d[0] & F_ADD or d[0] & 255 == ADD:
            if old[0] & 255 != ADD or d[19] != old[19]:
                raise ValueError("Unexpected P7 join")
            if (d[17:19], d[23:]) == (old[17:19], old[23:]):
                yield i, scales
            elif (d[17:19], d[23:]) == (old[17:19][::-1], old[25:] + old[23:25]):
                yield i, (scales[1], scales[0], scales[2])
            else:
                raise ValueError("Unrecognized ADD order")
        j += 1
    if j != len(steps):
        raise ValueError("Unmatched P7 schedule")


def add_fixture(folder, name, op, zeros, fields, left, right, expected, scales=None):
    h = 128 if len(left) == 65536 else 1
    shape = h, len(left) // (4 * h), 4, 4, h, len(left) // (4 * h)
    zm, zr, zy = zeros
    d = DESC_FIELDS.pack(
        npu_header(op), A, C, B, 0, 0, *shape, 0, 0, 0, 0, zm, zm, zr, zy, -128, 127, 0, *fields
    )
    stream = encode(d) if scales is None else compile_add16(d, {0: scales})
    heads = [dict(address=B, bytes=len(expected), stride=0)]
    case = fixture(folder, name, stream, left, heads, expected, {})
    case["rhs"] = packet(folder, name + ".rhs", C - BASE, right)
    return case


def add_edges(folder):
    pairs = [
        (-128, -128),
        (-128, 127),
        (127, -128),
        (127, 127),
        (-3, 0),
        (-1, 0),
        (1, 0),
        (3, 0),
        (-1, 2),
        (1, -2),
        (0, -1),
        (0, 1),
        (-127, 126),
        (126, -127),
        (-2, -3),
        (2, 3),
    ]
    left, right = (bytes(p[k] & 255 for p in pairs) for k in (0, 1))
    peak = (1 << 31) - 1
    for name, op, mul in (("add16_ties", ADD, 1 << 15), ("add16_limits", EW, peak)):
        gold = bytearray()
        for a, b in pairs:
            partial = sum(max(-peak - 1, min(peak, x * mul)) for x in (a, b))
            val = int(abs(Fraction(partial, 65536)) + Fraction(1, 2)) * (-1 if partial < 0 else 1)
            gold.append(max(-128, min(127, val + 7)) & 255)
        yield add_fixture(folder, name, op, (0, 0, 7), (mul, 0, mul, ADD16), left, right, gold)


def litert_pairs(source, tensor_id, left, right):
    """Keep the source ADD version, options and tensor quantization.

    Expose both operands directly as graph inputs and change the shape to
    enumerate every signed pair once. Do not modify the source model.
    """
    g = source.subgraphs[0]
    op = deepcopy(next(node for node in g.operators if node.outputs[0] == tensor_id))
    code = source.operatorCodes[op.opcodeIndex]
    if code.builtinCode != schema.BuiltinOperator.ADD:
        raise ValueError("Expected an original TFLite ADD")
    sub = schema.SubGraphT()
    sub.tensors = [deepcopy(g.tensors[t]) for t in (*op.inputs, *op.outputs)]
    for tensor in sub.tensors:
        tensor.shape = [1, 128, 128, 4]
        tensor.shapeSignature = None
        tensor.buffer = 0
    sub.inputs = op.inputs = [0, 1]
    sub.outputs = op.outputs = [2]
    op.opcodeIndex = 0
    sub.operators = [op]
    model = schema.ModelT()
    model.version = source.version
    model.operatorCodes = [code]
    model.buffers = [schema.BufferT()]
    model.subgraphs = [sub]
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    net = Interpreter(
        model_content=bytes(builder.Output()), experimental_op_resolver_type=OpResolverType.BUILTIN_REF
    )
    net.allocate_tensors()
    for k, x in enumerate((left, right)):
        net.set_tensor(k, x.astype(np.int8).reshape(1, 128, 128, 4))
    net.invoke()
    return net.get_tensor(2).ravel()


def pair_cases(folder):
    left = np.arange(-128, 128, dtype=np.int64).repeat(256)
    right = np.tile(np.arange(-128, 128, dtype=np.int64), 256)
    for key in ("resnet8", "lite0"):
        data, _, _, steps = program(key)
        source = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(data, 0))
        for i, (d, tensor_id, _, _, scales) in enumerate(steps):
            if d[0] & 255 != ADD:
                continue
            golden = litert_pairs(source, tensor_id, left, right)
            np.testing.assert_array_equal(
                golden, np.clip(add(left, right, d, scales, True) + d[19], -128, 127)
            )
            yield add_fixture(
                folder,
                f"add16_{key}_{i}",
                ADD if i % 2 else EW,
                d[17:20],
                d[23:],
                left.astype(np.int8).tobytes(),
                right.astype(np.int8).tobytes(),
                golden.tobytes(),
                scales,
            )


def classifiers(folder, key, gap_raw, add16):
    source = P1 / ("p7_" + key)
    cases = json.loads((source / "plan.json").read_text())["cases"]
    model, _, banks, steps = program(key)
    if gap_raw and add16:
        net = Interpreter(model_content=model, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
        net.allocate_tensors()
        (inp,) = net.get_input_details()
        (out,) = net.get_output_details()
    if gap_raw:
        _, g, nodes = graph(model)

        def domain(tid):
            q = g.Tensors(tid).Quantization()
            return q.Scale(0), q.ZeroPoint(0)

        eligible = {
            op.Outputs(0)
            for kind, op in nodes
            if kind == "AVERAGE_POOL_2D" and domain(op.Inputs(0)) == domain(op.Outputs(0))
        }
        if any(t not in eligible for d, t, *_ in steps if d[0] & 255 == GAP):
            raise ValueError("Raw GAP requires a same-domain AVERAGE_POOL_2D")
    # P7 fuses some residuals, but the physical quantization tables have
    # identical addresses. Synthetic strided samplers have no source scale.
    scales = {d[5]: r for d, _, _, _, r in steps if d[0] & 255 in CONVOLUTIONS and r is not None}
    saved = {}
    constants = {}
    seen = []
    for original in cases:
        for k in ("params", "params2"):
            if k in original:
                saved[k] = contents(source, original[k])
        if not original["name"].endswith("__p7"):
            continue
        name = original["name"].removesuffix("p7")
        seen.append(name.split("__")[1])
        base = ARTIFACTS / (name + "base")
        image = contents(source, original["image"])
        desc = contents(source, original["cmd"])
        if (
            image != base.with_suffix(".cmd.rgbx").read_bytes()
            or desc != (ARTIFACTS / (name + "p7.cmd")).read_bytes()
            or saved["params"] != banks[BASE]
            or saved.get("params2", b"") != banks[PARAM2]
        ):
            raise ValueError(f"{name} P7 input/program mismatch")
        rows = list(DESC_FIELDS.iter_unpack(desc))
        ratios = {
            i: scales[d[5]] for i, d in enumerate(rows) if d[0] & 255 in CONVOLUTIONS and d[5] in scales
        }
        if len(ratios) != len(scales):
            raise ValueError("Missing convolution scale table")
        gaps = {i for i, d in enumerate(rows) if d[0] & 255 == GAP} if gap_raw else set()
        p = compile_q31(desc, saved["params"], ratios, params2=saved.get("params2", b""), raw_gap=gaps)
        if not gap_raw and decode(p.stream) != desc:
            raise ValueError("Unexpected P7 graph rewrite")
        stream = p.stream
        if add16:
            domains = dict(joins(rows, steps))
            if len(domains) != (9 if key == "lite0" else 3):
                raise ValueError("Missing ADD domains")
            stream = compile_add16(decode(stream), domains)
        x = np.frombuffer(image, np.int8).reshape(rows[0][6], rows[0][7], 4)
        baseline = b"".join(replay(steps, x, "baseline"))
        if baseline != base.with_suffix(".reference.tensors").read_bytes():
            raise ValueError("Unfused reference mismatch")
        mode = "conv_double" + ("+add_common" if add16 else "") + ("+gap_raw" if gap_raw else "")
        result = list(replay(steps, x, mode))[-1]
        gold = result.tobytes()
        if gap_raw and add16:
            rgb = x[None, :, :, :3].astype(np.int16) + (128 if inp["dtype"] == np.uint8 else 0)
            net.set_tensor(inp["index"], rgb.astype(inp["dtype"]))
            net.invoke()
            ref = net.get_tensor(out["index"]).ravel().astype(np.int16)
            np.testing.assert_array_equal(
                result[: ref.size], ref - (128 if out["dtype"] == np.uint8 else 0)
            )
        resident = bool(constants)
        for k, data, addr in (("params", p.params, BASE), ("params2", p.params2, PARAM2)):
            if not data:
                continue
            if not resident:
                constants[k] = packet(folder, key + "." + k, addr - BASE, data)
            elif contents(folder, constants[k]) != data:
                raise ValueError("Model constants changed between samples")
        yield fixture(
            folder,
            name + ("exact" if gap_raw and add16 else "q31"),
            stream,
            image,
            original["heads"],
            gold,
            constants,
            resident=resident,
        )
    if seen != list(CASES[:3]):
        raise ValueError(f"Expected all three pinned inputs for {key}")


def prepare(folder, gap_raw=False, add16=False, all_pairs=False):
    for scale in (0, -1, float("inf"), float("nan"), 1.0, 2**-33):
        try:
            normalized_multiplier(scale)
        except ValueError:
            continue
        raise ValueError("Expected out-of-range scale rejection")
    if all_pairs:
        cases = list(pair_cases(folder))
    else:
        cases = list(add_edges(folder) if add16 else edge_cases(folder))
        for key in ("resnet8", "lite0"):
            cases.extend(classifiers(folder, key, gap_raw, add16))
    plan = dict(target=TARGET, abi=ABI_ID, cases=cases)
    for case in cases:
        bind(folder, plan, case)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(
        f"Prepared {len(cases)} cases, raw GAP {gap_raw}, ADD16 {add16 or all_pairs}, exhaustive {all_pairs}"
    )


def c_outputs(library, folder, case):
    """Copy each output at retirement before a later launch can reuse its slot."""
    from tools.tinynpu.v2.isa.selftest import Model, Result

    ram = ct.create_string_buffer(SDRAM_SIZE)
    ct.memset(ram, 0xA5, SDRAM_SIZE)
    model = Model(ct.addressof(ram), SDRAM_SIZE)
    for key in KEYS:
        part = case.get(key, case.get("resident", {}).get(key))
        if part:
            data = contents(folder, part)
            offset = part["offset"]
            if not 0 <= offset <= SDRAM_SIZE - len(data):
                raise ValueError("Out-of-range packet")
            ct.memmove(ct.addressof(ram) + offset, data, len(data))
    outputs = []

    @ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_void_p, ct.c_size_t)
    def trace(context, index, desc, data, size):
        if index != len(outputs) or size > SDRAM_SIZE:
            return 1
        outputs.append(ct.string_at(data, size))
        return 0

    result = Result()
    err = library.tn2_model_run(ct.byref(model), BASE + LIST, case["words"], ct.byref(result), trace, None)
    if err or result.status != 2 or result.index != case["count"] - 1 or len(outputs) != case["count"]:
        raise ValueError(f"{case['name']} failed at {result.index} with status {result.status:#x}")
    return outputs


def graph_reference(folder, case, rows):
    """Yield physical NumPy outputs and logical LiteRT tensors in P7 order."""
    key = case["name"].split("__")[0]
    data, _, _, steps = program(key)
    net = Interpreter(
        model_content=data,
        experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
    )
    net.allocate_tensors()
    (inp,) = net.get_input_details()
    _, h, w, _ = inp["shape"]
    x = np.frombuffer(contents(folder, case["image"]), np.int8).reshape(h, w, 4)
    rgb = x[None, :, :, :3].astype(np.int16) + (128 if inp["dtype"] == np.uint8 else 0)
    net.set_tensor(inp["index"], rgb.astype(inp["dtype"]))
    net.invoke()
    values = list(replay(steps, x, "conv_double+add_common+gap_raw"))
    j = 0
    for d in rows:
        # The intermediate convolution is internal to a fused ADD.
        j += int(bool(d[0] & F_ADD))
        tid = steps[j][1]
        logical = net.get_tensor(tid).tobytes() if tid >= 0 else None
        yield j, tid, values[j].tobytes(), logical
        j += 1
    if j != len(steps):
        raise ValueError("Unexpected fusion schedule")


def verify_suite(library, suite):
    """Rebuild independent goldens in scratch and bind them to immutable packets."""
    folder = P1 / suite
    pairs = suite == "v2_add16"
    with tempfile.TemporaryDirectory() as temp:
        fresh = Path(temp)
        prepare(fresh, gap_raw=not pairs, add16=not pairs, all_pairs=pairs)
        plan = json.loads((fresh / "plan.json").read_text())
        if plan != json.loads((folder / "plan.json").read_text()):
            raise ValueError(f"{suite} package differs from the compiler output")
        for case in plan["cases"]:
            name = case["name"]
            _, digest = bind(folder, plan, case)
            if digest != bind(fresh, plan, case)[1]:
                raise ValueError(f"{name} packet mismatch")
            rows = list(DESC_FIELDS.iter_unpack(decode(contents(folder, case["cmd"]))))
            outputs = c_outputs(library, folder, case)
            gold = (fresh / (name + ".gold")).read_bytes()
            if outputs[-1] != gold:
                raise ValueError(f"{name} final output mismatch")
            if name.endswith("__exact"):
                kind = "graph"
                refs = graph_reference(folder, case, rows)
            else:
                kind = "pairs" if pairs else "edge"
                refs = [("", "", gold, gold if pairs else None)]
            for i, (d, actual, ref) in enumerate(zip(rows, outputs, refs, strict=True)):
                base_idx, tid, physical, logical = ref
                if actual != physical:
                    raise ValueError(f"{name} launch {i} physical tensor mismatch")
                # The classifiers have tail lanes only at their 1x1 outputs.
                if logical is not None:
                    if len(actual) != len(logical) and d[10:12] != (1, 1):
                        raise ValueError("Unexpected per-pixel channel padding")
                    if actual[: len(logical)] != logical:
                        raise ValueError(f"{name} launch {i} LiteRT mismatch")
                yield dict(
                    scope=kind,
                    case=name,
                    launch=i,
                    op=OP_NAMES[d[0] & 255],
                    fused=int(bool(d[0] & F_ADD)),
                    base_cmd=base_idx,
                    tensor=tid,
                    physical_bytes=len(physical),
                    physical_equal=1,
                    litert_bytes=len(logical or b""),
                    litert_equal=1 if logical is not None else "",
                    c_sha256=sha256(actual).hexdigest(),
                    packet_sha256=digest,
                    litert=version("ai-edge-litert"),
                )


def verify_exact():
    """Run the production C implementation against independent host references."""
    from tools.tinynpu.v2.isa.selftest import StreamTest

    StreamTest.setUpClass()
    try:
        rows = [row for suite in ("v2_exact", "v2_add16") for row in verify_suite(StreamTest.lib, suite)]
    finally:
        StreamTest.doClassCleanups()
    with (REPORTS / "v2_quant_exact.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for scope in ("graph", "pairs", "edge"):
        selected = [r for r in rows if r["scope"] == scope]
        n = sum(1 for r in selected if r["litert_equal"])
        size = sum(r["litert_bytes"] for r in selected)
        print(f"PASS {scope} {len(selected)} C launches, {n} LiteRT tensors, {size} logical bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", type=checked_name)
    parser.add_argument("--gap-raw", action="store_true")
    parser.add_argument("--add16", action="store_true")
    parser.add_argument("--all-pairs", action="store_true")
    parser.add_argument("--verify-exact", action="store_true")
    args = parser.parse_args()
    if args.verify_exact:
        if args.suite or args.add16 or args.gap_raw or args.all_pairs:
            parser.error("--verify-exact reads the existing v2_exact and v2_add16 packages")
        return verify_exact()
    if args.all_pairs and (args.add16 or args.gap_raw):
        parser.error("--all-pairs generates the isolated ADD suite and takes no graph options")
    dest = P1 / (args.suite or "v2_q31")
    if dest.exists() or not dest.name.startswith("v2_"):
        raise ValueError("Use a fresh v2_* directory")
    with tempfile.TemporaryDirectory(dir=P1) as temp:
        staged = Path(temp) / dest.name
        staged.mkdir()
        prepare(staged, args.gap_raw, args.add16, args.all_pairs)
        staged.rename(dest)


if __name__ == "__main__":
    main()
