"""Audit the archived pipeline build and enforce per-model Vela cycle bounds.

Check the original five P7 packages and a separate matched-weight detector.
This does not imply full U55 compatibility, bit parity with LiteRT or SRAM closure.
"""

import argparse
import csv
import hashlib
import json
from statistics import fmean

from .before_after import REPORTS, compare, read
from .coverage import avgpool, extensions, math_cases, check_bundle
from .layers import layers
from .suite import P1, audit, source_digest


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(suite, samples, repeats, builds, digest, require_local=False, *, errors=None, partial_dma=None):
    # MOVE checks every address at issue. Only explicitly listed faults
    # may have completed DMA words, with exact read and write counts.
    partial_dma = partial_dma or {}
    check(partial_dma.keys() <= (errors or {}).keys(), f"{suite}: missing expected DMA fault")
    rows = read(REPORTS / (suite + ".csv"))
    stamp_file = REPORTS / (suite + "_simulated.json")
    stamp = json.loads(stamp_file.read_text())
    uart = (REPORTS / (suite + "_uart.txt")).read_text()
    if require_local:
        tags = [
            p.parent.name.removeprefix("board-npu_v2-")
            for p in (P1 / suite).glob("board-npu_v2-*/uart.log")
            if p.read_text() == uart
        ]
        check(tags, f"{suite}: missing local UART log")
        audit(suite, tag=tags[0], verify_only=True)
    check(stamp["sources"] == digest, f"{suite}: stale simulation")
    check(
        "simulation_sha256=" + hashlib.sha256(stamp_file.read_text().encode()).hexdigest().upper() in uart,
        f"{suite}: simulation identity mismatch",
    )
    check("tick PASS" in uart, f"{suite}: missing firmware heartbeat")
    check(len(stamp["inputs"]) == samples, f"{suite}: missing inputs")
    lines = uart.splitlines()
    counters = [line for line in lines if " rc=" in line]
    verdicts = {line for line in lines if line.endswith(" PASS")}
    check(len(counters) == len(rows), f"{suite}: UART trial count")
    trials = {(case, i) for case in stamp["inputs"] for i in range(1, repeats + 1)}
    for r, line in zip(rows, counters):
        name = r["case"]
        key = name, int(r["trial"])
        check(key in trials, f"{suite}: duplicate or unexpected {key}")
        trials.remove(key)
        check(r["input_sha256"] == stamp["inputs"][name], f"{name}: input mismatch")
        dv_fields = (
            "status",
            "index",
            "read_words",
            "write_words",
            "dv_tensor_bytes",
            "dv_cycles",
            "dv_fetch",
            "dv_exec",
        )
        dv = " ".join(r[k] for k in dv_fields) + "\n"
        check(hashlib.sha256(dv.encode()).hexdigest() == stamp["results"][name], f"{name}: DV mismatch")
        stem = name + "-npu" + (f"-r{key[1]}" if key[1] > 1 else "")
        board_fields = dict(
            status="status",
            index="index",
            cycles="board_cycles",
            fetch="board_fetch",
            exec="board_exec",
            reads="read_words",
            writes="write_words",
            hz="hz",
        )
        data = dict(s.split("=", 1) for s in line.split()[1:])
        success = r["status"] == "2"
        check(int(data["rc"]) == (0 if success else 0xFFFFFFFD), f"{name}: return code")
        if not success:
            check(stem + " expected error PASS" in verdicts, f"{name}: missing error verdict")
        if success or int(r["board_bytes"]):
            check(f"{stem} matched={r['board_bytes']} bytes PASS" in verdicts, f"{name}: missing readback")
        check(
            line.split()[0] == stem and all(data[k] == r[v] for k, v in board_fields.items()),
            f"{name}: report differs from captured UART counters",
        )
        check(
            r["bitstream_sha256"] in builds and "fs_sha256=" + r["bitstream_sha256"].upper() in uart,
            f"{name}: FPGA identity mismatch",
        )
        check("firmware_sha256=" + r["firmware_sha256"] in uart, f"{name}: firmware identity mismatch")
        check(r["result"] == "PASS" and r["hz"] == "54000000", f"{name}: failed run or wrong clock")
        if errors is not None and name in errors:
            check(
                (int(r["status"]), int(r["index"])) == errors[name]
                and int(r["launches"]) == 0
                and (int(r["read_words"]), int(r["write_words"])) == partial_dma.get(name, (0, 0)),
                f"{name}: wrong rejection or unexpected tensor access",
            )
        elif suite not in ("v2_pipe_full", "v2_slim_full", "v2_q31"):
            check(r["status"] == "2", f"{name}: unexpected failure")
        if r["status"] == "2":
            for device in ("dv", "board"):
                check(
                    int(r[device + "_cycles"])
                    == int(r[device + "_exec"]) + int(r[device + "_fetch"]) + int(r["launches"]),
                    f"{name}: invalid counters",
                )
    check(not trials, f"{suite}: missing trials")
    if errors is not None:
        check(set(errors) <= stamp["inputs"].keys(), f"{suite}: missing negative cases")
    print(suite, len(rows), "trials", sum(int(r["board_bytes"]) for r in rows), "output bytes")
    return rows


def detector(rows, boxes):
    ref = read(REPORTS / "v2_yolo_all_litert.csv")
    for run, board, sample in zip(rows, boxes, ref, strict=True):
        for key in ("case", "board_sha256", "board_cycles"):
            check(run[key] == board[key] == sample[key], f"YOLO: inconsistent {key}")
        for key in ("targets", "predictions", "tp"):
            check(board[key] == sample[key if key == "targets" else "board_" + key], f"YOLO: {key} mismatch")
    totals = [sum(int(b[k]) for b in boxes) for k in ("targets", "predictions", "tp")]
    check(totals == [84, 101, 69], "ped035 validation results changed")
    vela = read(REPORTS / "v2_yolo_all_vela.csv")
    params = REPORTS.parents[1] / "yolo/ped035/ped.cmd.params"
    signature = hashlib.sha256(params.read_bytes()).hexdigest()
    cycles = [int(r["board_cycles"]) for r in rows]
    for target, v in zip(("Deep", "High_End"), vela, strict=True):
        check(
            v["system"] == f"Ethos_U55_{target}_Embedded"
            and v["accelerator"] == "Ethos_U55_32"
            and v["memory"] == "Shared_Sram"
            and v["vela_version"] == "5.3.0"
            and v["params_sha256"] == signature
            and v["cpu_ops"] == "0"
            and v["npu_subgraphs"] == "1"
            and v["macs"] == "57792560"
            and int(v["images"]) == len(rows)
            and float(v["board_mean"]) == round(fmean(cycles), 4)
            and int(v["board_max"]) == max(cycles),
            "Stale ped035 reference or board run",
        )
        check(max(cycles) <= int(v["vela_cycles"]), f"ped035 over {target} estimate")
        print("ped035", target, v["vela_cycles"], "FPGA mean", v["board_mean"], "max", max(cycles))


def average_pool(rows, benchmark):
    # Compute the signed pair oracle independently of the TFLite test generator.
    by_name = {r["case"]: r for r in rows}
    for chunk in range(64):
        output = bytearray()
        for index in range(1024 * chunk, 1024 * (chunk + 1)):
            x, y = divmod(index, 256)
            s = (x if x < 128 else x - 256) + (y if y < 128 else y - 256)
            output.append(((s + (s > 0)) // 2) & 255)
        r = by_name.pop(f"avg_pair_{chunk:02d}")
        check(r["board_sha256"] == hashlib.sha256(output).hexdigest(), "Incorrect pair rounding")
    samples = {r["case"].split("__")[1]: r for r in benchmark if r["case"].startswith("resnet8__")}
    for name, original in samples.items():
        layer = by_name.pop("avg_layer_" + name)
        net = by_name.pop("avg_net_" + name)
        check(layer["board_bytes"] == "64" and layer["launches"] == "1", "ResNet8 pool output")
        for field in ("image_crc32", "board_bytes", "launches", "read_words", "write_words"):
            check(net[field] == original[field], f"{name}: pool variant changed {field}")
    check(not by_name, "Unexpected average pool cases")
    print("Verified all 65536 signed INT8 averages, 3 ResNet8 pools and 3 graph variants")


def gate(current_build=False, require_local=False, archive_only=False):
    if archive_only and (current_build or require_local):
        raise ValueError("Historical audit cannot certify a local build or current sources")
    if current_build:
        from dv.p6_board import resource_summary

        builds = [dict(resource_summary("npu_v2"), build="npu_v2_pipe")]
    else:
        builds = read(REPORTS / "v2_pipe_fpga.csv")
    for b in builds:
        check(
            float(b["setup_ns"]) >= 0 and float(b["hold_ns"]) >= 0 and float(b["npu_fmax_mhz"]) >= 54,
            "Timing not met",
        )
    hashes = {b["fs_sha256"] for b in builds}
    if archive_only:
        # The immutable Phase B dataset predates the compact RAM datapath.
        digest = "69a651437bf264ba46c587909f681527ecf5fbac23962be7edc40289c802bba9"
        print("Historical Phase B captures only. Current RTL is outside this audit.")
    else:
        digest = source_digest()
    suites = [
        ("v2_pipe_full", 247, 1),
        ("v2_pipe_bench", 17, 3),
        ("v2_pipe_yolo", 3, 1),
        ("v2_yolo_all", 34, 1),
        ("v2_pruned", 3, 3),
        ("v2_extensions", 31, 1),
        ("v2_math", 66, 1),
        ("v2_avgpool", 70, 1),
    ]
    results = {s: verify(s, count, repeat, hashes, digest, require_local) for s, count, repeat in suites}
    if require_local:
        print("Verified local packets, C/DV records, profiles and raw FPGA outputs")
    check(
        len({r["firmware_sha256"] for rows in results.values() for r in rows}) == 1,
        "Expected the same test firmware",
    )
    original = {r["case"]: r for r in read(REPORTS / "v2_full.csv")}
    check(len(original) == len(results["v2_pipe_full"]), "Missing baseline")
    for r in results["v2_pipe_full"]:
        old = original[r["case"]]
        for k in ("input_sha256", "status", "index", "read_words", "write_words", "board_sha256"):
            check(r[k] == old[k], f"{r['case']}: baseline mismatch in {k}")
    check(
        extensions()["report_checked"]
        and check_bundle("v2_math", math_cases())["report_checked"]
        and avgpool()["report_checked"],
        "Missing operator evidence",
    )
    average_pool(results["v2_avgpool"], results["v2_pipe_bench"])
    models = compare("v2_pipe_bench")
    compare("v2_pipe_full", operators=True)
    groups = layers("v2_pipe_bench")
    print("Groups above Deep", sum(r["dv_minus_deep"] > 0 for r in groups), "/", len(groups))
    failed = []
    targets = {r["model"]: r for r in read(REPORTS.parents[1] / "reports/npu_p7_summary.csv")}
    for m in models:
        check(m["dma_changed_samples"] == 0, f"{m['model']}: DMA counts changed")
        ref = targets[m["model"]]
        check(m["deep_cycles"] == int(ref["deep_vela_est_cycles"]), "Deep reference mismatch")
        high = int(ref["high_vela_est_cycles"])
        print(
            m["model"],
            "mean",
            m["after_board_cycles"],
            "max",
            m["after_board_max"],
            "Deep",
            m["deep_cycles"],
            "High End",
            high,
            "ratio",
            m["after_board_ratio_deep"],
        )
        if m["after_board_max"] > min(m["deep_cycles"], high):
            failed.append(m["model"])
    check(not failed, f"Trials over Deep or High End in {failed}")
    original = {r["case"]: r for r in results["v2_pipe_bench"]}
    proof = json.loads((REPORTS / "v2_pruned_equivalence.json").read_text())
    retained = {r["name"]: r for r in proof["cases"]}
    for r in results["v2_pruned"]:
        ref, p = original[r["case"]], retained[r["case"]]
        check(
            p["baseline_input_sha256"] == ref["input_sha256"]
            and p["pruned_input_sha256"] == r["input_sha256"]
            and p["baseline_gold_sha256"]
            == ref["board_sha256"]
            == r["board_sha256"]
            == p["pruned_output_sha256"],
            "VWW pruning equivalence mismatch",
        )
    yolo = results["v2_yolo_all"]
    check(
        all(r["launches"] == "95" and r["board_bytes"] == "20580" for r in yolo),
        "Expected all three YOLO heads per image",
    )
    boxes = read(REPORTS / "v2_yolo_all_detections.csv")
    detector(yolo, boxes)
    print("Verified", sum(map(len, results.values())), "FPGA trials")
    if current_build:
        with (REPORTS / "v2_pipe_fpga.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=builds[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(builds)
    print("PASS five P7 models and matched-weight ped035 against Vela Deep and High End cycle estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--current-build",
        action="store_true",
        help="Require every run to use the current .fs and archive its post-route summary",
    )
    parser.add_argument(
        "--require-local", action="store_true", help="Recheck every raw FPGA and simulator capture"
    )
    parser.add_argument(
        "--archive-only", action="store_true", help="Check Phase B evidence against its frozen source hash"
    )
    args = parser.parse_args()
    gate(args.current_build, args.require_local, args.archive_only)
