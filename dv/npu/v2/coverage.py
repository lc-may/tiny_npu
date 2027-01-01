"""Audit the archived v2.0 operator, model and detector evidence against Vela 5.3.

python3 -B -m dv.npu.v2.coverage [--json] [--require-local]
Read only. Counts classify restricted mathematical equivalents, not TFLite import support.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import re

from tools.tinynpu.v1.abi import DESC, EW, EW_MODES, OP_NAMES
from tools.tinynpu.v2.graph.activations import KINDS
from tools.tinynpu.v2.isa import decode
from . import suite

NPU = suite.ROOT / "evaluation/npu"
REF = NPU / "reports"
REPORT = NPU / "v2/reports"
# Group TFLite names by the strongest available TinyNPU route. Keep the old
# P2 labels separately: they predate TN_EW, fused activations and tensor views.
ROUTES = [
    ("primitive", "CONV_2D", "CONV3/PW/DENSE3", "Static window, see geometry limits"),
    ("primitive", "DEPTHWISE_CONV_2D", "DW/DW5", "Depth multiplier 1"),
    ("primitive", "FULLY_CONNECTED", "FC", "1x1 input, aligned Cin"),
    ("primitive", "ADD SUB MUL MINIMUM MAXIMUM", "EW", "Full X and RHS broadcast on H/W/C"),
    ("primitive", "AVERAGE_POOL_2D", "AVGPOOL/GAP", "Local through 5x5 or global signed codes, same domain"),
    ("primitive", "MAX_POOL_2D", "MAXPOOL", "Local kernels through 5x5"),
    ("primitive", "MEAN", "GAP", "Reduce H and W together"),
    ("primitive", "CONCATENATION", "CONCAT", "Aligned channels, matching H/W"),
    ("primitive", "SLICE", "SLICE", "Static contiguous aligned channels"),
    ("primitive", "RESIZE_NEAREST_NEIGHBOR", "UP2", "Exact 2x replication"),
    ("primitive", "RESIZE_BILINEAR", "BILINEAR2", "Asymmetric 2x, row <=2047 words"),
    ("primitive", "RELU RELU6 RELU_0_TO_1 RELU_N1_TO_1", "CLIP", "Clip codes in one quantization domain"),
    ("primitive", "SOFTMAX", "SOFTMAX", "1x1 vectors, scale 1/256, zero point -128"),
    ("lut", "ABS HARD_SWISH LEAKY_RELU LOGISTIC NEG TANH", "LUT", "Fixed INT8 domains, ONNX unary functions"),
    ("lut", " ".join(KINDS), "compile_activation", "Fixed INT8 domains via the v2 LUT API"),
    ("rewrite", "RESHAPE", "alias", "Layout-preserving NC/1x1 changes"),
    ("rewrite", "SQUEEZE EXPAND_DIMS", "alias", "Static ONNX singleton axes, same NHWC4 indexing"),
    ("rewrite", "SPLIT SPLIT_V STRIDED_SLICE", "SLICE/view", "Static aligned channels, unit step"),
    ("composition", "BATCH_MATMUL", "PW", "Constant signed K by N shared across batches"),
    ("composition", "SQUARED_DIFFERENCE", "EW SUB + LUT", "Same shape and input domain, saturation proof"),
    ("composition", "REDUCE_MAX REDUCE_MIN", "MAXPOOL/LUT", "H, W or both in one INT8 domain"),
    ("composition", "SUM", "DW/PW", "One exact accumulator over spatial axes or C"),
    ("composition", "TRANSPOSE REVERSE_V2 TILE", "PW", "Static aligned suffix of <=1280 bytes"),
    ("composition", "PAD PADV2 MIRROR_PAD", "PW", "INT8 constant code, REFLECT or SYMMETRIC"),
    ("composition", "PACK UNPACK", "CONCAT/SLICE/PW", "Stack or unstack exactly two tensors"),
    ("composition", "TRANSPOSE_CONV", "DENSE3 or PW+CONCAT", "3x3 s1 SAME or 2x2 s2 SAME/VALID"),
    ("composition", "ARG_MAX", "PW/EW", "First maximum on C <=128, one byte in an OC4 word"),
    ("composition", "UNIDIRECTIONAL_SEQUENCE_LSTM", "PW/LUT/EW", "Batch 1, T<=60, INT8 state, fixed scales"),
]


def require(cond, label):
    if not cond:
        raise ValueError(f"coverage evidence mismatch: {label}")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def unique(data, key):
    items = {r[key]: r for r in data}
    require(len(items) == len(data) and items, key)
    return items


def inventory(vela):
    previous = unique(rows(REF / "npu_p2_u55_ops.csv"), "operator")
    mapping = {}
    for tier, names, route, limit in ROUTES:
        for name in names.split():
            require(name not in mapping and name in previous, name)
            mapping[name] = dict(tier=tier, route=route, limit=limit, p2=previous[name]["evidence"])
    require(mapping.keys() == previous.keys(), "P2 operator names")
    if vela:
        md = vela.read_text(encoding="utf-8")
        require("Vela version: `5.3.0`" in md, "Vela version")
        block = md.split("## Ethos-U55 and Ethos-U65 TFLite Summary Table\n", 1)
        require(len(block) == 2, "U55/U65 TFLite summary table")
        ops = re.findall(r"^\|\s+([A-Z][A-Z0-9_]*)\s+\|", block[1].split("\n## ", 1)[0], re.M)
        require(sorted(ops) == sorted(previous), "Vela operator names")
    probes = unique(rows(REF / "npu_isa_u55_32.csv"), "probe")
    for p, r in probes.items():
        require(set(r["tflite_ops"].split()) <= mapping.keys() and int(r["compute_starts"]) > 0, p)
    return dict(
        vela_table_checked=bool(vela),
        tiers=Counter(v["tier"] for v in mapping.values()),
        operators=mapping,
        command_probes=len(probes),
    )


def archived(suite_name):
    records = rows(REPORT / (suite_name + ".csv"))
    inputs = json.loads((REPORT / (suite_name + "_simulated.json")).read_text())["inputs"]
    require({r["case"] for r in records} == inputs.keys(), suite_name)
    for r in records:
        require(r["result"] == "PASS" and r["input_sha256"] == inputs[r["case"]], r["case"])
        if r["status"] == "2":
            require(int(r["index"]) + 1 == int(r["launches"]) and int(r["board_bytes"]) > 0, r["case"])
        else:
            require(suite_name == "v2_full" and r["case"].startswith("v2_boundary__"), r["case"])
    return records


def check_bundle(report, names, group_by=lambda n: n.split("__", 1)[0]):
    """Report a missing archive explicitly. Never infer passes from case generation."""
    groups = Counter(group_by(n) for n in names)
    sizes = Counter()
    for n, (_, size) in names.items():
        sizes[group_by(n)] += size
    result = dict(
        expected_cases=len(names),
        groups=groups,
        expected_bytes_by_group=sizes,
        expected_bytes=sum(sizes.values()),
        report_checked=False,
    )
    packets = suite.P1 / report
    signatures = {}
    if (packets / "plan.json").is_file():
        plan = json.loads((packets / "plan.json").read_text())
        cases = unique(plan["cases"], "name")
        for name, spec in names.items():
            case = cases[name]
            require((case["count"], sum(h["bytes"] for h in case["heads"])) == spec, name)
            signatures[name] = suite.bind(packets, plan, case)[1]
    result["packets_checked"] = bool(signatures)
    if not (REPORT / (report + ".csv")).is_file():
        return result
    cases = [r for r in archived(report) if group_by(r["case"]) in groups]
    require({r["case"] for r in cases} == names.keys(), report)
    repeats = Counter(row["case"] for row in cases)
    require(len(set(repeats.values())) == 1, report + " repeats")
    for name, spec in names.items():
        matches = [r for r in cases if r["case"] == name]
        require(sorted(int(r["trial"]) for r in matches) == list(range(1, len(matches) + 1)), name)
        require(len({r["board_sha256"] for r in matches}) == 1, name)
        for row in matches:
            require((int(row["launches"]), int(row["board_bytes"])) == spec, name)
            if signatures:
                require(row["input_sha256"] == signatures[name], name)
                require(
                    row["board_sha256"]
                    == hashlib.sha256((packets / (name + ".gold")).read_bytes()).hexdigest(),
                    name,
                )
    return dict(
        result, report_checked=True, trials=len(cases), board_bytes=sum(int(r["board_bytes"]) for r in cases)
    )


def avgpool():
    names = {f"avg_pair_{index:02d}": (1, 1024) for index in range(64)}
    for sample in ("FudanPed00001", "FudanPed00006", "PennPed00002"):
        names["avg_layer_" + sample] = (1, 64)
        names["avg_net_" + sample] = (14, 12)
    return check_bundle("v2_avgpool", names, group_by=lambda n: n.rsplit("_", 1)[0])


def extensions():
    from .activations import vectors

    names = {}
    for kind, variant, *_ in vectors():
        names[f"v2_activations__{kind.lower()}_{variant}"] = (1, 4096 if variant == "channels" else 256)
    for graph in ("squeeze_fc", "squeeze_chain", "expand_pw", "expand_output", "spatial_roundtrip"):
        for index in range(3):
            names[f"v2_shapes__{graph}__sample_{index:04}"] = (
                2 if graph.startswith("squeeze") else 1,
                4 if graph == "spatial_roundtrip" else 8,
            )
    return check_bundle("v2_extensions", names)


def math_cases():
    # Independent suite expectations. Keep this audit runnable without NumPy,
    # model files, the compiler environment or generated packet directories.
    names = {}
    layout = ["transpose", "reverse_v2", "tile", "padv2", "mirror_pad"]
    sizes = (48, 80, 320, 96, 672, 128, 192, 80, 84, 384)
    for i, size in enumerate(sizes):
        names[f"v2_layout__{layout[i // 2]}_{i}"] = (1, size)
    for i in range(10, 18):
        op = "unpack" if i % 2 else "pack"
        names[f"v2_layout__{op}_{i}"] = (2 if i % 2 or i == 16 else 1, 240)

    for op, extra in (("max", 0), ("min", 2)):
        for tag, launches, size in (
            ("odd_hw", 3, 4),
            ("mixed_hw", 3, 8),
            ("height", 3, 40),
            ("width", 4, 12),
            ("line", 7, 4),
            ("unit", 1, 4),
        ):
            names[f"v2_reductions__reduce_{op}_{tag}"] = (launches + extra, size)
    for tag, size in (
        ("dw_hw", 8),
        ("dw_height", 36),
        ("dw_width", 24),
        ("packed_hw", 4),
        ("packed_height", 12),
        ("packed_width", 40),
        ("ties", 4),
    ):
        names[f"v2_reductions__sum_{tag}"] = (1, size)
    for tag, size in (
        ("batch_matmul_tail", 56),
        ("batch_matmul_broadcast", 216),
        ("batch_matmul_tile", 200),
        ("sum_channel_tail", 60),
        ("sum_channel_half_ties", 28),
        ("sum_channel_max", 24),
        ("squared_difference_all_pairs", 65536),
        ("squared_difference_threshold", 512),
    ):
        names[f"v2_algebra__{tag}"] = (2 if tag.startswith("squared_") else 1, size)
    for tag, size in (
        ("tconv3_impulse", 80),
        ("tconv3_overlap", 420),
        ("tconv3_max_k", 24),
        ("tconv3_one_pixel", 8),
        ("tconv2_phases", 480),
        ("tconv2_valid", 672),
        ("tconv2_row_limit", 3840),
    ):
        names[f"v2_tconv__{tag}"] = (1 if tag.startswith("tconv3") else 3, size)
    for h, w, c in (
        (1, 5, 1),
        (3, 7, 2),
        (2, 5, 3),
        (4, 7, 4),
        (3, 5, 5),
        (3, 9, 13),
        (5, 9, 31),
        (1, 9, 128),
    ):
        launches = 1 if c == 1 else 3 * (c - 1).bit_length() + 3
        names[f"v2_argmax__argmax_{h}x{w}x{c}"] = (launches, h * w * 4)
    for t, i, h in ((1, 4, 4), (2, 8, 4), (5, 12, 16), (8, 24, 8), (51, 4, 4), (60, 4, 4)):
        names[f"v2_lstm__lstm_{t}_{i}_{h}"] = (1 + 17 * t, t * h)
    return names


def program_coverage(full, folder):
    success = {n: r for n, r in full.items() if r["status"] == "2"}
    result = dict(successes=len(success), expected_errors=len(full) - len(success), streams_checked=False)
    require((len(success), len(full)) == (235, 247), "v2_full")
    if not folder:
        return result
    plan = json.loads((folder / "plan.json").read_text())
    cases = unique(plan["cases"], "name")
    require(cases.keys() == full.keys(), "full suite names")
    counts = Counter()
    single = Counter()
    ew = Counter()
    modes = {v: k for k, v in EW_MODES.items()}
    for name, row in success.items():
        case = cases[name]
        require(suite.bind(folder, plan, case)[1] == row["input_sha256"], name)
        desc = decode(suite.contents(folder, case["cmd"]))
        require(
            hashlib.sha256(desc).hexdigest() == row["descriptor_sha256"]
            and len(desc) == int(row["launches"]) * DESC.size,
            name,
        )
        for d in DESC.iter_unpack(desc):
            op = d[0] & 255
            counts[OP_NAMES[op]] += 1
            if len(desc) == DESC.size:
                single[OP_NAMES[op]] += 1
            if op == EW:
                ew[modes[d[9] & 7]] += 1
    require(set(single) == set(OP_NAMES[1:]) and set(ew) == set(EW_MODES), "opcodes or EW modes")
    return dict(result, streams_checked=True, launches=counts, single_cases=single, ew=ew)


def windows(full):
    p6 = unique(rows(REF / "npu_p6_windows.csv"), "case")
    p7 = unique(rows(REF / "npu_p7_windows.csv"), "case")
    require(p6.keys() == p7.keys() and len(p6) == 48, "windows")
    for n, row in p6.items():
        r = full["v2_p6_onnx__" + n]
        require(row["u55_all_npu"] == "1" and r["status"] == "2" and r["output_crc32"] == p7[n]["crc32"], n)
    limits = unique(rows(REF / "npu_p7_boundaries.csv"), "case")
    return dict(
        matched=Counter(r["kind"] for r in p6.values()),
        p7_rejected=[n for n, r in limits.items() if r["p7"] == "0"],
        p7_total=len(limits),
    )


def compare_litert(model, matches):
    # Reconstruct the physical NHWC4 bytes, then require every board trial
    # for the same named sample to match. Raw outputs can coincide across samples.
    failures, worst, seen = [], 0, set()
    for row in rows(REF / "npu_u55_public_outputs.csv"):
        key = "kws_ref_model" if model == "kws" else model
        if row["model"] != key or row["suite"] == "u55_kws_hybrid":
            continue
        name = ("" if model == "kws" else model + "__") + row["sample"] + "__p7"
        runs = [r for r in matches if r["case"] == name]
        require(runs and name not in seen and row["dtype"] in ("uint8", "int8"), name)
        seen.add(name)
        a, b = (bytes.fromhex(row[k]) for k in ("output_hex", "litert_hex"))
        unsigned = row["dtype"] == "uint8"
        raw = bytes(x ^ (128 if unsigned else 0) for x in a) + bytes([128]) * (-len(a) % 4)
        require(
            len(a) == len(b) == int(row["classes"])
            and hashlib.sha256(b).hexdigest() == row["litert_sha256"]
            and all(
                hashlib.sha256(raw).hexdigest() == row["raw_sha256"] == r["board_sha256"]
                and len(raw) == int(r["board_bytes"])
                for r in runs
            ),
            name,
        )
        # Order unsigned bytes or flip the sign bit to compare INT8 probabilities.
        x, y = ([v ^ (0 if unsigned else 128) for v in buf] for buf in (a, b))
        worst = max(worst, max(abs(i - j) for i, j in zip(x, y)))
        if x.index(max(x)) != y.index(max(y)):
            failures.append(row["sample"])
    require(seen == {r["case"] for r in matches}, model)
    return dict(max_lsb=worst, top1_matches=len(seen) - len(failures), top1_differences=failures)


def classifiers():
    vela = unique(rows(REF / "npu_u55_public_vela_summary.csv"), "model")
    work = rows(NPU / "v2/perf/workload.csv")
    bench = archived("v2_benchmark")
    result = {}
    require(set(vela) == set(suite.MODELS) == {r["model"] for r in work}, "model set")
    for model, v in vela.items():
        require(
            (v["status"], v["compiler"], v["accelerator"], v["npu_subgraphs"], v["cpu_ops"])
            == ("PASS", "5.3.0", "ethos-u55-32", "1", "0"),
            model,
        )
        layers = [r for r in work if r["model"] == model]
        require(
            [int(r["index"]) for r in layers] == list(range(len(layers)))
            and len({r["cmd_sha256"] for r in layers}) == 1,
            model,
        )
        cmd_bytes = sum(int(r["v20_cmd_B"]) for r in layers)
        matches = [r for r in bench if r["descriptor_sha256"] == layers[0]["cmd_sha256"]]
        names = set(r["case"] for r in matches)
        require(len(names) == (5 if model == "kws" else 3), model)
        for name in names:
            runs = [r for r in matches if r["case"] == name]
            require(
                sorted(int(r["trial"]) for r in runs) == [1, 2, 3]
                and len({r["board_sha256"] for r in runs}) == 1
                and all(int(r["launches"]) == len(layers) and int(r["words"]) * 4 == cmd_bytes for r in runs),
                name,
            )
        result[model] = dict(
            litert=compare_litert(model, matches),
            tflite_ops=int(v["original_ops"]),
            vela_arena=v["sram"],
            samples=len(names),
            trials=len(matches),
            launches=len(layers),
            command_bytes=cmd_bytes,
            histogram=Counter(r["op"] for r in layers),
            residual=sum(int(r["residual"]) for r in layers),
        )
    require(sum(x["trials"] for x in result.values()) == len(bench), "unmatched benchmark rows")
    return result


def detector(full, require_local):
    folder = NPU / "yolo/ped035"
    meta = json.loads((folder / "ped.json").read_text())
    size = sum(h["h"] ** 2 * h["channels"] for h in meta["heads"])
    base = (folder / "ped.cmd").read_bytes()
    old = full["v2_tn_model_p7__ped035"]
    require(
        hashlib.sha256(base).hexdigest() == old["descriptor_sha256"] and int(old["board_bytes"]) == size,
        "ped035 original",
    )
    current = unique(archived("v2_yolo"), "case")
    require(
        len(current) == 3
        and len({r["descriptor_sha256"] for r in current.values()}) == 1
        and all(int(r["board_bytes"]) == size and r["launches"] == "95" for r in current.values()),
        "ped035 optimized",
    )
    packets = suite.P1 / "v2_yolo"
    extra = dict(pipe_report_checked=False)
    if (REPORT / "v2_pipe_yolo.csv").is_file():
        pipeline = unique(archived("v2_pipe_yolo"), "case")
        require(pipeline.keys() == current.keys(), "ped035 pipeline samples")
        for name, new in pipeline.items():
            earlier = current[name]
            for field in (
                "launches",
                "words",
                "input_sha256",
                "descriptor_sha256",
                "image_crc32",
                "board_bytes",
                "board_sha256",
                "output_crc32",
                "hz",
                "read_words",
                "write_words",
            ):
                require(new[field] == earlier[field], name + " " + field)
        extra.update(
            pipe_report_checked=True,
            pipe_samples=len(pipeline),
            pipe_board_bytes=sum(int(r["board_bytes"]) for r in pipeline.values()),
            original_board_mean=sum(int(r["board_cycles"]) for r in current.values()) / len(current),
            pipe_board_mean=sum(int(r["board_cycles"]) for r in pipeline.values()) / len(pipeline),
        )
    if (REPORT / "v2_yolo_all.csv").is_file():
        held_out = unique(archived("v2_yolo_all"), "case")
        require(len(held_out) == 34 and current.keys() <= held_out.keys(), "ped035 validation set")
        for name, row in held_out.items():
            require(row["launches"] == "95" and int(row["board_bytes"]) == size, name)
            if name in current:
                for key in ("input_sha256", "board_sha256"):
                    require(row[key] == current[name][key], name + " " + key)
        extra.update(
            validation_samples=len(held_out),
            validation_board_bytes=len(held_out) * size,
            validation_board_mean=sum(int(r["board_cycles"]) for r in held_out.values()) / len(held_out),
        )
    if require_local or (packets / "plan.json").is_file():
        plan = json.loads((packets / "plan.json").read_text())
        require(
            suite.contents(packets, plan["params"]) == (folder / "ped.cmd.params").read_bytes(),
            "ped035 weights",
        )
        cases = unique(plan["cases"], "name")
        require(cases.keys() == current.keys(), "ped035 samples")
        for name, case in cases.items():
            require(suite.bind(packets, plan, case)[1] == current[name]["input_sha256"], name)
            desc = decode(suite.contents(packets, case["cmd"]))
            require(hashlib.sha256(desc).hexdigest() == current[name]["descriptor_sha256"], name)
        extra["optimized_histogram"] = Counter(OP_NAMES[d[0] & 255] for d in DESC.iter_unpack(desc))
    return dict(
        **extra,
        base_launches=len(base) // DESC.size,
        optimized_launches=95,
        optimized_samples=len(current),
        head_bytes=size,
        parameters_B=meta["params"],
        macs=meta["mac"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--require-local", action="store_true", help="Require the Vela report and original suite packets"
    )
    args = parser.parse_args()
    vela = suite.ROOT / "work/u55-compare/SUPPORTED_OPS.md"
    folder = suite.P1 / "v2_full"
    if not args.require_local:
        if not vela.is_file():
            vela = None
        if not (folder / "plan.json").is_file():
            folder = None
    data = inventory(vela)
    full = unique(archived("v2_full"), "case")
    data.update(
        functional=program_coverage(full, folder),
        extensions=extensions(),
        math=check_bundle("v2_math", math_cases()),
        avgpool=avgpool(),
        windows=windows(full),
        models=classifiers(),
        ped035=detector(full, args.require_local),
    )
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        for label, section in data.items():
            if label == "operators":
                for op, v in sorted(section.items()):
                    print(f"{op:32} {v['tier']:12} {v['route']:20} {v['limit']}")
            else:
                print(label, json.dumps(section, ensure_ascii=False))


if __name__ == "__main__":
    main()
