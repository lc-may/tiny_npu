"""Join ESP-DL source files, converted packages, C/DV/FPGA audits and official timing rows.

python3 -B -m evaluation.npu.v2.espdl.compare [--suites v2_ed_224 ...]
Add --check to compare existing CSVs or --require-complete to reject incomplete suites.
Use --p2 for the six optimized groups and fresh rejection records. Their reports
use the separate v2_opt_ prefix, leaving the original 31-model results intact.
"""

import argparse
import csv
from collections import defaultdict, Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import fmean

from dv.npu.v2 import gate, suite
from tools.tinynpu.v2.codegen import inspect_package
from .public import COMMIT, ROOT, require

REPORTS = ROOT / "evaluation/npu/v2/reports"
PACKAGES = ROOT / "work/espdl/packages"
RESULTS = REPORTS / "espdl_results.csv"
COMPARISONS = REPORTS / "espdl_compare.csv"
PROFILE = REPORTS / "espdl_dv_profile.csv"
GROUPS = ("q224", "qsmall", "qocr", "q416", "qlarge")
OPTIMIZED = tuple("v2_opt_" + g for g in GROUPS)
COCO = ("v2_opt_320", "v2_ed_q320")
P2_REJECTED = "v2_opt_unsupported"


def report(kind, p2):
    return REPORTS / (("v2_opt_" if p2 else "espdl_") + kind + ".csv")


def package_dir(group, name):
    """optimization.prepare stages by group, espdl.prepare uses a shared directory."""
    if group in OPTIMIZED:
        return ROOT / "work/opt" / group / suite.checked_name(name)
    return PACKAGES / suite.checked_name(name)


def folders(p2, root=None):
    """Resolve the measured model set without accidentally including stale packages."""
    rows = read(report("results", p2))
    selected = [r for r in rows if r["status"] in ("C_PASS", "DV_PASS", "PASS")]
    require(len(rows) == 55 and len(selected) == (33 if p2 else 31), "Incomplete package inventory")
    models = {}
    for row in selected:
        name = suite.checked_name(row["name"])
        require(name not in models, "Duplicate package " + name)
        models[name] = root / name if root is not None else package_dir(row["suite"], name)
    return [models[name] for name in sorted(models)]


def capture_folder(group):
    """Bind each group to its own archived UART log, even if run tags differ."""
    name = suite.checked_name(group)
    uart = (REPORTS / (name + "_uart.txt")).read_text()
    for path in sorted((suite.P1 / name).glob("board-npu_v2-*/uart.log")):
        if path.read_text() == uart:
            return path.parent
    raise ValueError(name + ": no local capture matches the archived UART log")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def differences(source, outputs):
    """TinyNPU and ESP32 NumPy semantics on each logical output element, excluding padding."""
    shapes = {t["name"]: t["shape"] for t in json.loads(source["outputs"])}
    require(outputs and outputs.keys() == shapes.keys(), source["path"] + " output set")
    total = changed = absolute = peak = 0
    for name, values in outputs.items():
        n = values["elements"]
        d = values["different"]
        m = values["max_abs"]
        error = n * values["mae"]
        units = round(error)
        require(
            n == math.prod(shapes[name])
            and n > 0
            and 0 <= d <= n
            and 0 <= m <= 255
            and (d == 0) == (m == 0) == (values["tiny_sha256"] == values["esp_sha256"])
            and (d + m - 1 if d else 0) <= units <= d * m
            and abs(error - units) < 1e-5,
            f"{source['path']} inconsistent error counts for {name}",
        )
        total += n
        changed += d
        absolute += units
        peak = max(peak, m)
    return dict(
        output_heads=len(outputs),
        elements=total,
        different=changed,
        different_pct=round(100 * changed / total, 8),
        abs_lsb_sum=absolute,
        mae=round(absolute / total, 9),
        max_abs=peak,
        outputs=encode(outputs),
    )


def verify_outputs(source, heads, plan_heads, gold, outputs):
    """Recover logical output codes in channel order, checking coverage before removing padding.

    Older single-head packages omitted physical_shape. For each output the
    number of pixels comes from the upstream tensor, the pitch from its bytes.
    OCR's six heads share one logical name and have independent channel offsets.
    """
    shapes = {t["name"]: t["shape"] for t in json.loads(source["outputs"])}
    groups = defaultdict(list)
    cursor = 0
    for head, entry in zip(heads, plan_heads, strict=True):
        name = head["name"]
        shape = shapes[name]
        pixels = math.prod(shape[:-1])
        pitch, residual = divmod(head["bytes"], pixels)
        channels = head.get("channels", shape[-1])
        offset = head.get("offset", 0)
        require(
            not residual
            and 0 < channels <= pitch
            and 0 <= offset < shape[-1]
            and head.get("shape", shape) == shape
            and ("offset" in head) == ("channels" in head)
            and all(head[k] == entry[k] for k in ("address", "bytes")),
            name + " invalid physical output layout",
        )
        if "physical_shape" in head:
            h, w, c = head["physical_shape"]
            require(h * w == pixels and c == pitch, name + " invalid physical output shape")
        end = cursor + head["bytes"]
        groups[name].append((offset, channels, pitch, gold[cursor:end]))
        cursor = end
    require(
        cursor == len(gold) and groups.keys() == outputs.keys() == shapes.keys(),
        "Incomplete physical outputs",
    )
    for name, parts in groups.items():
        parts.sort(key=lambda t: t[0])
        covered = 0
        for offset, count, _, _ in parts:
            require(offset == covered, name + " output overlap or gap")
            covered += count
        require(covered == shapes[name][-1], name + " missing output channels")
        digest = sha256()
        for i in range(math.prod(shapes[name][:-1])):
            for _, count, pitch, data in parts:
                digest.update(data[i * pitch : i * pitch + count])
        require(digest.hexdigest() == outputs[name]["tiny_sha256"], name + " logical output differs from C")


def package(source, name, folder, plan, case):
    base = package_dir(folder.name, name)
    m = inspect_package(base)
    esp = m["espdl"]
    meta = esp["metadata"]
    require(
        m["target"] == plan["target"] == "tinynpu_v2"
        and m["abi"] == plan["abi"] == "0x544e0200"
        and esp["source"] == Path(source["path"]).name
        and esp["source_sha256"] == source["sha256"]
        and esp["target"] == source["target"]
        and meta.get("input_sha256", esp["input_sha256"]) == esp["input_sha256"]
        and m["command_count"] == case["count"]
        and m["command_words"] == case["words"]
        and m["command_bytes"] == 4 * case["words"]
        and 0 <= esp["compared_steps"] <= case["count"]
        and all(esp[k] == case[k] for k in ("read_words", "write_words")),
        name + " source, target or command mismatch",
    )
    artifact = m["artifact_sha256"]
    image_plan = load(base / "plan.json")
    (model_case,) = image_plan["cases"]
    require(model_case["heads"] == case["heads"], name + " output layout changed")
    for k in suite.KEYS:
        original = model_case.get(k, image_plan.get(k))
        if not original:
            require(k not in case, name + " unexpected packet " + k)
            continue
        packet = case[k]
        require(
            all(original[field] == packet[field] for field in ("length", "offset", "crc"))
            and sha256(suite.contents(folder, packet)).hexdigest() == artifact[original["file"]],
            name + " staged " + k + " changed",
        )
    gold = (folder / (name + ".gold")).read_bytes()
    gold_sha = sha256(gold).hexdigest()
    require(
        gold_sha == artifact["sample_0.gold"] and len(gold) == sum(h["bytes"] for h in case["heads"]),
        name + " staged golden mismatch",
    )
    verify_outputs(source, m["outputs"], case["heads"], gold, esp["outputs"])
    _, packet_sha = suite.bind(folder, plan, case)
    return dict(
        input_source=meta.get("source", ""),
        input_source_sha256=meta.get("sha256", ""),
        input_sha256=esp["input_sha256"],
        metadata=encode(meta),
        packet_sha256=packet_sha,
        descriptor_sha256=m["reference"]["descriptor_sha256"],
        gold_sha256=gold_sha,
        launches=case["count"],
        compared_steps=esp["compared_steps"],
        command_bytes=m["command_bytes"],
        parameter_bytes=m["parameter_bytes"] + m["parameter2_bytes"],
        read_words=esp["read_words"],
        write_words=esp["write_words"],
        board_bytes=len(gold),
        physical_heads=len(case["heads"]),
        **differences(source, esp["outputs"]),
    )


def simulation(row, folder):
    name = row["name"]
    status, idx, reads, writes, size, cycles, fetch, execute = map(
        int, (folder / (name + ".dv")).read_text().split()
    )
    require(
        (status, idx, reads, writes) == (2, row["launches"] - 1, row["read_words"], row["write_words"])
        and cycles == fetch + execute + row["launches"]
        and cycles > 0
        and size > 0,
        name + " DV counters differ from C",
    )
    stamp = load(folder / "simulated.json")
    row.update(
        status="DV_PASS",
        dv_sources_sha256=stamp["sources"],
        dv_result_sha256=stamp["results"][name],
        dv_profile_sha256=stamp["profiles"][name],
        dv_cycles=cycles,
        dv_tensor_bytes=size,
        dv_us_at_54mhz=round(cycles / 54, 6),
        reason="pending board report",
    )


def measured(row, runs):
    name = row["name"]
    require(all(r["result"] == "PASS" for r in runs), name + " failed run")
    fields = dict(
        status=2,
        index=row["launches"] - 1,
        launches=row["launches"],
        words=row["command_bytes"] // 4,
        read_words=row["read_words"],
        write_words=row["write_words"],
        board_bytes=row["board_bytes"],
        input_sha256=row["packet_sha256"],
        board_sha256=row["gold_sha256"],
        descriptor_sha256=row["descriptor_sha256"],
    )
    for i, r in enumerate(runs, 1):
        require(
            int(r.get("trial", i)) == i and all(r[k] == str(v) for k, v in fields.items() if k in r),
            f"{name} trial {i} does not match package",
        )
    (hz,) = {int(r["hz"]) for r in runs}
    (dv,) = {int(r["dv_cycles"]) for r in runs}
    clocks = [int(r["board_cycles"]) for r in runs]
    require(min([hz, dv, *clocks]) > 0 and row.get("dv_cycles", dv) == dv, name + " invalid timing")
    mean = fmean(clocks)
    row.update(
        status="PASS",
        reason="",
        trials=len(runs),
        hz=hz,
        board_cycles=mean if len(runs) > 1 else clocks[0],
        board_min=min(clocks),
        board_max=max(clocks),
        dv_cycles=dv,
        fpga_us=round(mean * 1e6 / hz, 6),
        bitstream_sha256=runs[0].get("bitstream_sha256", ""),
        firmware_sha256=runs[0].get("firmware_sha256", ""),
    )


def archived_capture(name, jobs, folder):
    """Check immutable local records against their recorded revision, never claim a new run."""
    stamp = load(REPORTS / (name + "_simulated.json"))
    require(stamp == load(folder / "simulated.json"), name + " archived DV signature changed")
    require(stamp["inputs"] == {k: r["packet_sha256"] for k, r in jobs.items()}, name + " archived packets")
    profiles = []
    for key, row in jobs.items():
        for kind, suffix in (("results", ".dv"), ("profiles", ".profile")):
            require(
                sha256((folder / (key + suffix)).read_bytes()).hexdigest() == stamp[kind][key],
                key + " changed DV " + kind,
            )
        case = {"name": key, "count": row["launches"]}
        profiles.extend(
            {k: str(v) for k, v in sample.items()}
            for sample in suite.profile_rows(folder, case, row["dv_cycles"])
        )
    require(profiles == read(REPORTS / (name + "_profile.csv")), name + " changed profile report")
    board = capture_folder(name)
    rows = read(REPORTS / (name + ".csv"))
    for trial in rows:
        key = suite.checked_name(trial["case"])
        i = int(trial["trial"])
        stem = key + "-npu" + (f"-r{i}" if i > 1 else "")
        actual = (board / (stem + ".raw")).read_bytes()
        require(sha256(actual).hexdigest() == jobs[key]["gold_sha256"], stem + " changed archived readback")
    return stamp["sources"]


def verify_suite(name, jobs, complete, archived=False):
    if not jobs:
        require(not (REPORTS / (name + ".csv")).exists(), name + " stale board report")
        return
    folder = suite.P1 / name
    if (folder / "simulated.json").exists():
        if not archived:
            suite.audit(name)
        for row in jobs.values():
            simulation(row, folder)
    elif complete:
        raise ValueError(name + " missing DV record")
    path = REPORTS / (name + ".csv")
    if not path.exists():
        require(not complete, name + " missing board report")
        return
    rows = read(path)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["case"]].append(r)
    require(grouped.keys() == jobs.keys(), name + " missing, extra or stale board cases")
    (repeats,) = {len(v) for v in grouped.values()}
    if complete or (REPORTS / (name + "_simulated.json")).is_file():
        (fs,) = {r["bitstream_sha256"] for r in rows}
        digest = archived_capture(name, jobs, folder) if archived else suite.source_digest()
        gate.verify(name, len(jobs), repeats, {fs}, digest, require_local=not archived)
    for key, runs in grouped.items():
        measured(jobs[key], runs)


def optimized_records(group, cases, baseline):
    """The optimization driver records successful cases in the plan, without conversion.json."""
    original = group.replace("v2_opt_", "v2_ed_", 1)
    rows = {r["name"]: r for r in baseline.values() if r["suite"] == original}
    require(rows and rows.keys() == cases.keys(), group + " changed baseline model set")
    return [dict(path=rows[k]["path"], name=k, suite=group, status="C_PASS", reason="") for k in cases]


def results(suites=None, complete=False, *, p2=False, archived=False):
    if archived:
        require(complete, "Historical verification requires all recorded groups")
    inventory = read(REPORTS / "espdl_inventory.csv")
    jobs = {}
    for src in inventory:
        path = src["path"]
        require(path not in jobs and src["revision"] == COMMIT, path + " duplicate or unpinned inventory")
        jobs[path] = dict(
            path=path,
            family=src["family"],
            target=src["target"],
            model=src["model"],
            name=suite.checked_name(src["target"] + "_" + src["model"]),
            suite="",
            status="pending",
            reason="pending conversion",
            source_sha256=src["sha256"],
            source_bytes=src["bytes"],
            nodes=src["nodes"],
            revision=COMMIT,
        )
    require(len(jobs) == 55, "Expected the entire 55-package inventory")
    sources = {src["path"]: src for src in inventory}
    baseline = {}
    if p2:
        baseline = {r["path"]: r for r in read(RESULTS) if r["status"] == "PASS"}
        require(len(baseline) == 31, "Expected the original 31 passing models")
        if not suites:
            if any((suite.P1 / g / "plan.json").exists() for g in OPTIMIZED):
                coco = COCO[0] if (suite.P1 / COCO[0] / "plan.json").exists() else COCO[1]
                suites = (*OPTIMIZED, coco, P2_REJECTED)
            else:
                suites = (*("v2_ed_" + g for g in GROUPS), COCO[1], "v2_ed_unsupported")
    elif not suites:
        suites = [*("v2_ed_" + g for g in GROUPS), "v2_ed_unsupported"]
    require(len(set(suites)) == len(suites), "Repeated suite")
    for name in suites:
        folder = suite.P1 / suite.checked_name(name)
        plan_file = folder / "plan.json"
        plan = {"cases": []} if name == P2_REJECTED and not plan_file.exists() else load(plan_file)
        cases = {case["name"]: case for case in plan["cases"]}
        require(len(cases) == len(plan["cases"]), name + " duplicate case")
        if name in OPTIMIZED:
            conversion = optimized_records(name, cases, baseline)
        else:
            conversion = load(folder / "conversion.json")
        require(conversion, name + " empty conversion log")
        if name == P2_REJECTED:
            require(not cases and len(conversion) == 22, "Expected 22 P2 rejection records")
        c_log = REPORTS / (name + "_c.csv")
        records = {}
        if name in OPTIMIZED and c_log.is_file():
            entries = read(c_log)
            records = {r["name"]: r for r in entries}
            require(
                len(entries) == len(records) and cases.keys() <= records.keys(), name + " missing C result"
            )
        accepted = {}
        for record in conversion:
            path = record["path"]
            job = jobs[path]
            key = job["name"]
            require(
                not job["suite"] and record["suite"] == name and key == record["name"],
                f"{path} belongs to multiple suites or has an inconsistent name",
            )
            job.update(suite=name, status=record["status"], reason=record["reason"])
            if record["status"] == "unsupported":
                require(record["reason"].strip() and key not in cases, key + " missing unsupported reason")
                continue
            require(record["status"] == "C_PASS", key + " unknown conversion status")
            job.update(package(sources[path], key, folder, plan, cases[key]))
            if path in baseline:
                require(
                    all(
                        job[k] == baseline[path][k]
                        for k in ("name", "source_sha256", "input_sha256", "gold_sha256")
                    ),
                    key + " changed baseline source, input or final outputs",
                )
            if records:
                log = records[key]
                require(
                    all(
                        log[k] == str(job[field])
                        for k, field in (
                            ("launches", "launches"),
                            ("command_bytes", "command_bytes"),
                            ("reads", "read_words"),
                            ("writes", "write_words"),
                            ("compared", "compared_steps"),
                            ("gold_sha256", "gold_sha256"),
                        )
                    )
                    and log["cmd_sha256"] == sha256(suite.contents(folder, cases[key]["cmd"])).hexdigest(),
                    key + " stale optimization C result",
                )
            job["reason"] = "pending DV and board reports"
            accepted[key] = job
        require(accepted.keys() == cases.keys(), name + " inconsistent plan")
        verify_suite(name, accepted, complete, archived)
    if complete:
        require(all(j["status"] in ("PASS", "unsupported") for j in jobs.values()), "Missing conversions")
        if p2:
            expected = baseline.keys() | {
                p for p, row in jobs.items() if row["model"] == "coco_detect_yolo11n_320_s8_v1"
            }
            require(
                len(expected) == 33 and expected == {p for p, row in jobs.items() if row["status"] == "PASS"},
                "Expected both COCO-320 targets and the 31 original models",
            )
    return jobs


def compare(jobs):
    public = read(REPORTS / "espdl_public.csv")
    keys = {(r["path"], r["target"], r["setting"]) for r in public}
    require(
        len(keys) == len(public) == 85 and {k[0] for k in keys} == jobs.keys(),
        "Incomplete public timing table",
    )
    output = []
    for ref in public:
        path = ref["path"]
        job = jobs[path]
        official = int(ref["inference_us"])
        require(official > 0 and ref["commit"] == COMMIT, path + " invalid official timing")
        ratio = ""
        if job["status"] == "PASS":
            ratio = round(job["board_cycles"] * 1e6 / (job["hz"] * official), 9)
        output.append(
            dict(
                path=path,
                target=ref["target"],
                model=ref["model"],
                setting=ref["setting"],
                family=job["family"],
                package_target=job["target"],
                name=job["name"],
                suite=job["suite"],
                status=job["status"],
                reason=job["reason"],
                inference_us=official,
                metric=ref["metric"],
                accuracy=ref["accuracy"],
                metric_scope=ref["metric_scope"],
                dv_us_at_54mhz=job.get("dv_us_at_54mhz", ""),
                dv_over_esp_at_54mhz=(
                    round(job["dv_cycles"] / (54 * official), 9) if "dv_cycles" in job else ""
                ),
                fpga_us=job.get("fpga_us", ""),
                tiny_over_esp=ratio,
                board_cycles=job.get("board_cycles", ""),
                hz=job.get("hz", ""),
                dv_cycles=job.get("dv_cycles", ""),
                trials=job.get("trials", ""),
                input_source=job.get("input_source", ""),
                different=job.get("different", ""),
                elements=job.get("elements", ""),
                mae=job.get("mae", ""),
                max_abs=job.get("max_abs", ""),
                preprocess_us=ref["preprocess_us"],
                postprocess_us=ref["postprocess_us"],
                source=ref["source"],
                config=ref["config"],
                revision=ref["commit"],
            )
        )
    return output


def profiles(jobs):
    """Resolve each simulated instruction to the original tensor or a compiler temporary."""
    for row in jobs.values():
        if not row.get("dv_result_sha256"):
            continue
        name = row["name"]
        steps = load(package_dir(row["suite"], name) / "manifest.json")["steps"]
        case = {"name": name, "count": len(steps)}
        for counters in suite.profile_rows(suite.P1 / row["suite"], case, row["dv_cycles"]):
            i = counters["index"]
            step = steps[i] if i >= 0 else {"y": "", "op": "END", "physical_shape": []}
            yield dict(
                suite=row["suite"],
                **counters,
                op=step["op"],
                tensor=step["y"],
                hwc="x".join(map(str, step["physical_shape"])),
            )


def save(path, rows, check):
    # Keep all columns available even when the first run has no board data.
    columns = (
        list(
            dict.fromkeys(
                [k for r in rows for k in r]
                + [
                    "trials",
                    "hz",
                    "dv_cycles",
                    "board_cycles",
                    "board_min",
                    "board_max",
                    "fpga_us",
                    "bitstream_sha256",
                    "firmware_sha256",
                ]
            )
        )
        if path.name in ("espdl_results.csv", "v2_opt_results.csv")
        else list(rows[0])
    )
    data = io.StringIO()
    writer = csv.DictWriter(data, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if check:
        require(path.read_text(encoding="utf-8") == data.getvalue(), f"{path.name} is out of date")
    else:
        path.write_bytes(data.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="+", type=suite.checked_name)
    parser.add_argument("--p2", action="store_true", help="use P2 groups and separate v2_opt_* reports")
    parser.add_argument(
        "--audit-only", action="store_true", help="validate inputs without publishing reports"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--archived",
        action="store_true",
        help="read-only check against the recorded DV revision, without a current-source claim",
    )
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    p2 = args.p2 or any(g in (*OPTIMIZED, *COCO, P2_REJECTED) for g in args.suites or [])
    if args.audit_only and (args.check or args.archived):
        parser.error(
            "--audit-only skips published summaries and cannot be combined with --check or --archived"
        )
    if args.archived:
        args.require_complete = args.check = True
        print("Checking archived evidence only. Current RTL and C sources are not revalidated.")
    jobs = results(args.suites, args.require_complete, p2=p2, archived=args.archived)
    comparisons = compare(jobs)
    if not args.audit_only:
        detail = list(profiles(jobs))
        if args.require_complete:
            from .board import publish

            publish(jobs, comparisons, args.check, p2=p2)
        save(report("results", p2), list(jobs.values()), args.check)
        save(report("compare", p2), comparisons, args.check)
        if detail:
            save(report("dv_profile", p2), detail, args.check)
    print("Packages", dict(Counter(r["status"] for r in jobs.values())))
    print("Measured comparisons", sum(r["tiny_over_esp"] != "" for r in comparisons), "/", len(comparisons))


if __name__ == "__main__":
    main()
