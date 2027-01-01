"""Audit the compact build without replacing historical evidence.

python3 -B -m dv.npu.v2.compact_gate --current-build --require-local
python3 -B -m dv.npu.v2.compact_gate --current-build --partial v2_slim_bench
python3 -B -m dv.npu.v2.compact_gate

The last form checks the archived resource, equivalence and summary CSVs.
Use --require-local to recompute packet identities and replay the UART audit.
"""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from statistics import fmean

from tools.tinynpu.v1.abi import CONV3, DENSE3, DESC_FIELDS, OP_NAMES

from . import compact_resources as resources
from . import gate, suite
from .before_after import REPORTS, read
from .compact import SETS
from .gate import check
from .layers import load_profiles

BASELINES = {"v2_slim_" + key: value for key, value in SETS.items()}
COUNTS = dict(full=247, bench=17, yolo=34, extras=31, math=66, avg=70, pruned=3)
SIZES = {"v2_slim_" + key: COUNTS[key] for key in SETS}
SIZES.update(v2_ring=10, v2_q31=8, v2_exact=8, v2_add16=12)
MODELS = {"v2_slim_bench", "v2_slim_yolo", "v2_slim_pruned"}
SCRATCH = suite.ROOT / "work/npu_v2/compact"
UNCHANGED = (
    "launches",
    "words",
    "status",
    "index",
    "write_words",
    "dv_tensor_bytes",
    "board_bytes",
    "hz",
    "image_crc32",
    "output_crc32",
    "descriptor_sha256",
    "board_sha256",
    "result",
)


def quant_reference(name, cases):
    """Bind the exact classifier and exhaustive ADD packets to q31.verify_exact."""
    groups = defaultdict(list)
    for ref in read(REPORTS / "v2_quant_exact.csv"):
        if (ref["scope"] == "pairs") == (name == "v2_add16"):
            groups[ref["case"]].append(ref)
    check(groups.keys() == cases.keys(), name + " reference case set")
    for key, refs in groups.items():
        r = cases[key]
        expected = "graph" if key.endswith("__exact") else "pairs" if name == "v2_add16" else "edge"
        check(len(refs) == int(r["launches"]), key + " reference count")
        for i, t in enumerate(refs):
            # Two synthetic DW samplers per ResNet8 graph have no LiteRT tensor.
            sampler = key.startswith("resnet8__") and i in (5, 9)
            logical = expected != "edge" and not sampler
            check(
                int(t["launch"]) == i
                and t["scope"] == expected
                and t["packet_sha256"] == r["input_sha256"]
                and t["physical_equal"] == "1"
                and int(t["physical_bytes"]) > 0
                and t["litert_equal"] == ("1" if logical else "")
                and (
                    0 < int(t["litert_bytes"]) <= int(t["physical_bytes"])
                    if logical
                    else t["litert_bytes"] == "0"
                )
                and (not sampler or (t["op"] == "DW" and int(t["tensor"]) < 0)),
                f"{key}/{i} reference mismatch",
            )
        check(
            refs[-1]["c_sha256"] == r["board_sha256"] and refs[-1]["physical_bytes"] == r["board_bytes"],
            key + " final reference mismatch",
        )


def edge_cases(name, rows, local=False):
    by_name = {r["case"]: r for r in rows}
    if name == "v2_ring":
        # Include the last legal fast MAXPOOL pitch and its scalar successor.
        limits = {
            "dw5_w124_s1": 1401,
            "dw5_w125_s1": 1412,
            "dw5_w224_s2": 2501,
            "dw8x3_d2_w50_s1": 986,
            "dw8x3_d2_w51_s1": 1005,
            "dw8x3_d2_w114_s2": 2202,
            "max3_pitch1024": 2976,
            "max3_pitch1025": 4500,
            "pw_c1024": 8496,
            "pw_c1028": 8529,
        }
        check(by_name.keys() == limits.keys(), "Ring case set")
        for key, reads in limits.items():
            r = by_name[key]
            check(
                r["launches"] == "1"
                and r["status"] == "2"
                and int(r["read_words"]) == reads
                and int(r["board_bytes"]) == 4 * int(r["write_words"]),
                key + " counters",
            )
        return
    if name == "v2_q31":
        # Pin q31.py's conv_double goldens, which differ from the exact suite.
        digest = hashlib.sha256("".join(k + by_name[k]["board_sha256"] for k in sorted(by_name)).encode())
        check(
            digest.hexdigest() == "872c8d4b9029e860426c3f322e57a200046b80c4741f336645012902c36b93c1",
            name + " reference outputs changed",
        )
    else:
        quant_reference(name, by_name)
    if name == "v2_add16":
        indices = {"resnet8": [3, 8, 13], "lite0": [9, 16, 23, 27, 34, 38, 45, 49, 53]}
        check(
            by_name.keys() == {f"add16_{m}_{i}" for m, ops in indices.items() for i in ops},
            "ADD16 quantization domain set",
        )
        for key, r in by_name.items():
            fields = ("launches", "status", "index", "read_words", "write_words", "board_bytes")
            check(tuple(int(r[k]) for k in fields) == (1, 2, 0, 32768, 16384, 65536), key + " counters")
        if local:
            folder = suite.P1 / name
            plan = json.loads((folder / "plan.json").read_text())
            codes = bytes(range(128, 256)) + bytes(range(128))
            left = b"".join(bytes([a]) * 256 for a in codes)
            for item in plan["cases"]:
                check(
                    suite.contents(folder, item["image"]) == left
                    and suite.contents(folder, item["rhs"]) == codes * 256
                    and suite.bind(folder, plan, item)[1] == by_name[item["name"]]["input_sha256"],
                    item["name"] + " incomplete input pairs",
                )
        return
    fixtures = {
        "v2_q31": (("q31_mixed", 2, 309, 783), ("q31_shift64", 1028, 277, 0)),
        "v2_exact": (("add16_ties", 2, 8, 4), ("add16_limits", 2, 8, 4)),
    }
    for key, status, reads, writes in fixtures[name]:
        r = by_name.pop(key)
        check(
            (
                int(r["status"]),
                int(r["index"]),
                int(r["read_words"]),
                int(r["write_words"]),
                int(r["board_bytes"]),
            )
            == (status, 0, reads, writes, 4 * writes),
            key + " counters",
        )
    original = {
        r["case"].removesuffix("p7") + name.removeprefix("v2_"): r
        for r in read(REPORTS / "v2_pipe_bench.csv")
        if r["case"].startswith(("resnet8__", "lite0__"))
    }
    check(by_name.keys() == original.keys(), name + " model set")
    for key, r in by_name.items():
        check(
            r["status"] == "2"
            and all(
                r[k] == original[key][k]
                for k in ("image_crc32", "board_bytes", "launches", "index", "write_words")
            ),
            key + " input or shape mismatch",
        )


def persist(path, records, create):
    """Only create missing files. Subsequent runs must reproduce identical fields."""
    serialized = [{k: str(v) for k, v in r.items()} for r in records]
    if create and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(serialized[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(serialized)
    check(read(path) == serialized, f"{path}: archived records differ")


def paired(name, rows, local):
    """Only a declared read count may change. Bind the restored record to the
    new command, constant, image and gold files, including resident parameters."""
    source = BASELINES[name]
    previous = read(REPORTS / (source + ".csv"))
    old = {(r["case"], r["trial"]): r for r in previous}
    now = {(r["case"], r["trial"]): r for r in rows}
    check(len(old) == len(previous) == len(rows) and old.keys() == now.keys(), name + " trial set")
    folder = suite.P1 / name
    if local:
        plan = json.loads((folder / "plan.json").read_text())
        cases = {c["name"]: c for c in plan["cases"]}
        check(len(cases) == len(plan["cases"]) == SIZES[name], name + " plan count")
    proof = []
    for key, r in sorted(now.items()):
        ref = old[key]
        for field in UNCHANGED:
            check(r[field] == ref[field], f"{name}/{key}: changed {field}")
        sample, trial = key
        for collection in (old, now):
            first = collection[sample, "1"]
            fields = ("read_words", "write_words", "input_sha256", "board_sha256", "descriptor_sha256")
            check(all(collection[key][k] == first[k] for k in fields), f"{name}/{key}: inconsistent repeat")
        if trial != "1":
            continue
        if local:
            item = cases[sample]
            check(suite.bind(folder, plan, item)[1] == r["input_sha256"], sample + " new payload")
            restored = item.copy()
            if "read_words" in item:
                check(item["read_words"] == int(r["read_words"]), sample + " declared reads")
                restored["read_words"] = int(ref["read_words"])
            check(suite.bind(folder, plan, restored)[1] == ref["input_sha256"], sample + " restored payload")
        proof.append(
            dict(
                suite=name,
                case=sample,
                source=source,
                original_input_sha256=ref["input_sha256"],
                compact_input_sha256=r["input_sha256"],
                old_read_words=ref["read_words"],
                new_read_words=r["read_words"],
                write_words=r["write_words"],
                old_dv_cycles=ref["dv_cycles"],
                new_dv_cycles=r["dv_cycles"],
                old_board_trial1=ref["board_cycles"],
                new_board_trial1=r["board_cycles"],
                delta_board_trial1=int(r["board_cycles"]) - int(ref["board_cycles"]),
                output_sha256=r["board_sha256"],
            )
        )
    print(
        name,
        "changed DMA reads",
        sum(r["old_read_words"] != r["new_read_words"] for r in proof),
        "/",
        len(proof),
    )
    return old, proof


def references():
    targets = {}
    for r in read(REPORTS.parents[1] / "reports/npu_p7_summary.csv"):
        targets[r["model"]] = (
            int(r["deep_vela_est_cycles"]),
            int(r["high_vela_est_cycles"]),
            int(r["useful_macs"]),
        )
    check(set(targets) == set(suite.MODELS), "Expected the P7 model set")
    params = hashlib.sha256((REPORTS.parents[1] / "yolo/ped035/ped.cmd.params").read_bytes()).hexdigest()
    deep, high = read(REPORTS / "v2_yolo_all_vela.csv")
    for system, r in (("Deep", deep), ("High_End", high)):
        check(
            r["system"] == f"Ethos_U55_{system}_Embedded"
            and r["memory"] == "Shared_Sram"
            and r["accelerator"] == "Ethos_U55_32"
            and r["params_sha256"] == params
            and r["cpu_ops"] == "0"
            and r["npu_subgraphs"] == "1"
            and r["images"] == "34"
            and r["macs"] == "57792560"
            and r["vela_version"] == "5.3.0",
            "Invalid detector estimate",
        )
    targets["ped035"] = (int(deep["vela_cycles"]), int(high["vela_cycles"]), int(deep["macs"]))
    return targets


def layer_deltas(name, model, runs, profile, previous, local):
    """Compare physical LAUNCHes including standalone DW resampling before PW_RES.

    An archived descriptor per index allows offline verification of the
    operator labels against the original and new descriptor hashes. The
    final launch includes END, consistent with load_profiles on both sides.
    """
    if local:
        folder = suite.P1 / name
        cases = json.loads((folder / "plan.json").read_text())["cases"]
        first = next(c for c in cases if c["name"] == runs[0]["case"])
        desc = suite.decode(suite.contents(folder, first["cmd"]))
    else:
        desc = b"".join(
            bytes.fromhex(r["descriptor_hex"])
            for r in read(REPORTS / "v2_slim_layers.csv")
            if r["suite"] == name and r["model"] == model
        )
    check(
        {r["descriptor_sha256"] for r in runs} == {hashlib.sha256(desc).hexdigest()}
        and {int(r["launches"]) for r in runs} == {len(desc) // DESC_FIELDS.size},
        model + " layer mapping mismatch",
    )
    samples = sorted({r["case"] for r in runs})
    layers = []
    for i, d in enumerate(DESC_FIELDS.iter_unpack(desc)):
        opcode = d[0] & 255
        op = {CONV3: "RGB", DENSE3: "DENSE"}.get(opcode, OP_NAMES[opcode])
        h, w, ci, co, oh, ow = d[6:12]
        layer = dict(
            suite=name,
            model=model,
            index=i,
            op=op,
            samples=len(samples),
            h=h,
            w=w,
            ci=ci,
            co=co,
            oh=oh,
            ow=ow,
            stride=(d[0] >> 16) & 255,
        )
        for k, field in enumerate(("dv_cycles", "dot_cycles", "ahead_cycles", "captures")):
            before, after = [fmean(data[n][i][k] for n in samples) for data in (previous, profile)]
            layer["old_" + field] = before
            layer[field] = after
            layer["delta_" + field] = after - before
        layer["descriptor_hex"] = DESC_FIELDS.pack(*d).hex()
        layers.append(layer)
    return layers


def summarize(name, rows, old, layers=None, local=True):
    targets = references()
    groups = defaultdict(list)
    per_case = defaultdict(list)
    for r in rows:
        case = r["case"]
        model = "kws" if case.startswith("tst_") else case.split("__")[0]
        groups[model].append(r)
        per_case[case].append(r)
    expected = {"v2_slim_pruned": {"vww"}, "v2_slim_yolo": {"ped035"}}.get(name, set(suite.MODELS))
    check(groups.keys() == expected, name + " model set")
    profile = load_profiles(name, per_case)
    baseline_profile = load_profiles(BASELINES[name], {n: [old[n, "1"]] for n in per_case})
    result = []
    for model, runs in sorted(groups.items()):
        samples = {r["case"] for r in runs}
        check(len(samples) == {"ped035": 34, "kws": 5}.get(model, 3), model + " sample set")
        baseline = [old[r["case"], r["trial"]] for r in runs]
        deep, high, macs = targets[model]
        primary = name != "v2_slim_pruned"
        if not primary:
            metadata = json.loads((REPORTS / "v2_pruned_equivalence.json").read_text())
            proofs = {p["name"]: p for p in metadata["cases"]}
            for r in baseline:
                proof = proofs[r["case"]]
                check(
                    r["input_sha256"] == proof["pruned_input_sha256"]
                    and r["board_sha256"] == proof["pruned_output_sha256"] == proof["baseline_gold_sha256"],
                    "VWW pruned reference mismatch",
                )
            (macs,) = {p["pruned_macs"] for p in proofs.values()}

        def average(field, data=runs):
            return fmean(int(r[field]) for r in data)

        def dma(data):
            return 4 * (average("read_words", data) + average("write_words", data))

        cycles = [int(r["board_cycles"]) for r in runs]
        mean = fmean(cycles)
        previous = average("board_cycles", baseline)
        total_dot = sum(t[1] for sample in samples for t in profile[sample])
        ahead = sum(t[2] for sample in samples for t in profile[sample])
        label = model if primary else "vww_pruned"
        launches = layer_deltas(name, label, runs, profile, baseline_profile, local)
        changes = [layer["delta_dv_cycles"] for layer in launches]
        if layers is not None:
            layers.extend(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in launches
            )
        check(
            abs(sum(changes) - (average("dv_cycles") - average("dv_cycles", baseline))) < 1e-5,
            model + " profile total",
        )
        worst = max(range(len(changes)), key=changes.__getitem__)
        verdict = "PASS" if max(cycles) <= min(deep, high) else "FAIL"
        row = dict(
            suite=name,
            model=label,
            samples=len(samples),
            trials=len(runs),
            old_board_mean=previous,
            board_mean=mean,
            board_min=min(cycles),
            board_max=max(cycles),
            delta_cycles=mean - previous,
            delta_pct=100 * (mean / previous - 1),
            board_fetch=average("board_fetch"),
            board_exec=average("board_exec"),
            dv_mean=average("dv_cycles"),
            dv_delta=average("dv_cycles") - average("dv_cycles", baseline),
            old_dma_B=dma(baseline),
            dma_B=dma(runs),
            delta_dma_B=dma(runs) - dma(baseline),
            read_words=average("read_words"),
            write_words=average("write_words"),
            useful_macs=macs,
            macs_per_cycle=macs / mean,
            dot_cycles=total_dot / len(samples),
            ahead_cycles=ahead / len(samples),
            slower_layers=sum(d > 0 for d in changes),
            largest_delta_index=worst,
            largest_delta_dv_cycles=changes[worst],
            deep=deep,
            high=high,
            ratio_deep=mean / deep,
            ratio_high=mean / high,
            worst_ratio_deep=max(cycles) / deep,
            worst_ratio_high=max(cycles) / high,
            margin_cycles=min(deep, high) - max(cycles),
            bound=verdict if primary else "separate",
        )
        for op in ("RGB", "DW", "DW5"):
            group = [r for r in launches if r["op"] == op]
            prefix = op.lower()
            row[prefix + "_launches"] = len(group)
            for field in ("old_dv_cycles", "dv_cycles", "delta_dv_cycles"):
                row[prefix + "_" + field] = sum(r[field] for r in group)
        print(row["model"], f"mean {mean:.2f}", "max", max(cycles), "Deep", deep, "High", high, row["bound"])
        result.append({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    return result


def check_resources(build):
    # CSV fields are strings on offline replay. Recompute storage totals, then
    # apply the same strict capacity and routed timing checks used on the build.
    n = {k: int(v) for k, v in build.items() if k.startswith("npu_") and k != "npu_fmax_mhz"}
    counts = {k: int(build[k]) for k in resources.RAM16_WIDTHS}
    blocks = n["npu_bsram_blocks"]
    ssram = sum(counts.values())
    regs = n["npu_register_bits"]
    payload = sum(counts[k] * width * 2 for k, width in resources.RAM16_WIDTHS.items())
    upper = blocks * resources.BLOCK_BYTES + ssram * 8 + (regs + 7) // 8
    check(
        build["build"] == "npu_v2_slim"
        and 0 < blocks <= int(build["BSRAM"])
        and 0 < regs <= int(build["Register"])
        and min(counts.values()) >= 0
        and 0 < ssram == n["npu_ssram_count"]
        and int(build["SSRAM"]) - ssram in (0, 24)
        and n["npu_ssram_payload_bytes"] == payload
        and n["npu_ssram_upper_bytes"] == ssram * 8
        and n["npu_bsram_bytes"] == blocks * resources.BLOCK_BYTES
        and n["npu_register_upper_bytes"] == (regs + 7) // 8
        and n["npu_storage_upper_bytes"] == upper
        and int(build["limit_exclusive_bytes"]) == resources.LIMIT
        and int(build["margin_to_limit_bytes"]) == resources.LIMIT - upper,
        "Inconsistent NPU storage breakdown",
    )
    resources.check(dict(build, **n))
    print("NPU storage upper bound", upper, "bytes, exclusive limit", resources.LIMIT)


def detections(rows):
    boxes = read(REPORTS / "v2_slim_yolo_detections.csv")
    prior = read(REPORTS / "v2_yolo_all_detections.csv")
    keys = ("targets", "predictions", "tp")
    for run, box, before in zip(rows, boxes, prior, strict=True):
        check(
            run["board_bytes"] == "20580"
            and run["board_cycles"] == box["board_cycles"]
            and all(run[k] == box[k] == before[k] for k in ("case", "trial", "board_sha256"))
            and all(box[k] == before[k] for k in keys),
            run["case"] + " detection report mismatch",
        )
    totals = [sum(int(box[k]) for box in boxes) for k in keys]
    check(totals == [84, 101, 69], "ped035 validation results changed")
    print("ped035 targets, predictions, TP", *totals)


def run(current_build=False, require_local=False, partial=None):
    selected = partial or list(SIZES)
    check(len(set(selected)) == len(selected), "Repeated suite")
    resource_path = REPORTS / resources.OUTPUT.name
    if partial and not resource_path.is_file():
        current_build = True
    if current_build:
        build = resources.collect()
    else:
        (build,) = read(resource_path)
    check_resources(build)
    digest = suite.source_digest()
    verified = {}
    evidence = []
    summary = []
    layers = []
    for name in selected:
        repeats = 3 if name in ("v2_slim_bench", "v2_slim_pruned") else 1
        rows = gate.verify(name, SIZES[name], repeats, {build["fs_sha256"]}, digest, require_local)
        verified[name] = rows
        if name in BASELINES:
            old, proof = paired(name, rows, current_build or require_local)
            evidence.extend(proof)
            if name in MODELS:
                summary.extend(summarize(name, rows, old, layers, current_build or require_local))
        else:
            edge_cases(name, rows, current_build or require_local)
    check(len({r["firmware_sha256"] for rows in verified.values() for r in rows}) == 1, "Firmware mismatch")
    if "v2_slim_avg" in verified and "v2_slim_bench" in verified:
        gate.average_pool(verified["v2_slim_avg"], verified["v2_slim_bench"])
    if "v2_slim_yolo" in verified and (not partial or (REPORTS / "v2_slim_yolo_detections.csv").exists()):
        detections(verified["v2_slim_yolo"])
    failed = [r["model"] for r in summary if r["bound"] == "FAIL"]
    if partial and not current_build and not require_local:
        archived = [r for r in read(REPORTS / "v2_slim_equivalence.csv") if r["suite"] in selected]
        restored = [{k: str(v) for k, v in r.items()} for r in evidence]
        check(sorted(archived, key=str) == sorted(restored, key=str), "Partial equivalence mismatch")
    if partial or failed:
        if summary:
            key = hashlib.sha256(json.dumps([summary, layers], sort_keys=True).encode()).hexdigest()[:10]
            for suffix, data in (("summary", summary), ("layers", layers)):
                path = SCRATCH / ("_".join(selected) + "_" + key + "_" + suffix + ".csv")
                persist(path, data, True)
                print("Partial", suffix, path)
    else:
        persist(resource_path, [build], current_build)
        persist(REPORTS / "v2_slim_equivalence.csv", evidence, current_build)
        persist(REPORTS / "v2_slim_summary.csv", summary, current_build)
        persist(REPORTS / "v2_slim_layers.csv", layers, current_build)
    check(not failed, f"Over cycle budget: {failed}")
    print(
        "PARTIAL" if partial else "PASS", len(verified), "suites", sum(map(len, verified.values())), "trials"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-build", action="store_true")
    parser.add_argument("--require-local", action="store_true")
    parser.add_argument("--partial", nargs="+", choices=tuple(SIZES))
    args = parser.parse_args()
    run(args.current_build, args.require_local, args.partial)
