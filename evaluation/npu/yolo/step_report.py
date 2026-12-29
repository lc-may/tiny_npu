"""Validate a paired board run before exporting its UART trace and counters."""
import argparse
import csv
import hashlib
import json
import statistics
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "work/ped"


def packet(kind, part):
    raw = (ROOT / part["file"]).read_bytes()
    assert len(raw) == part["length"] and zlib.crc32(raw) == part["crc"]
    return (f"{kind} {part['file']} addr=0x{0x30000000+part['offset']:08X} "
            f"bytes={len(raw)} crc={part['crc']:08X} PASS")


def verify(variant, tag, modes, repeat):
    plan = json.loads((ROOT / "plan.json").read_text())
    folder = ROOT / f"board-{variant}-{tag}"
    fs = REPO / f"fpga/{variant}/impl/pnr/tangnano20k_{variant}.fs"
    digest = hashlib.sha256(fs.read_bytes()).hexdigest().upper()
    log = (folder / "uart.log").read_text()
    lines = iter(log.splitlines())

    def expect(s):
        got = next(lines)
        if got != s:
            raise ValueError(f"Expected {s!r}, saw {got!r}")

    assert next(lines).endswith(f" SRAM {variant} BOOT=True")
    if variant != "yolo32" or log.splitlines()[1].startswith("fs_sha256="):
        expect(f"fs_sha256={digest} repeat={repeat}")
    assert next(lines).endswith("device=GW2AR-18C")
    expect(packet("W", plan["params"]))
    rows = []
    for case in plan["cases"]:
        key = case["name"]
        gold = (ROOT / (key+".gold")).read_bytes()
        expect(packet("W", case["png"]))
        expect(packet("W", case["image"]))
        for trial in range(1, repeat+1):
            for mode in (modes if trial % 2 else modes[::-1]):
                model = plan["models"][mode]
                stem = f"{key}-{mode}" + (f"-r{trial}" if trial > 1 else "")
                expect(packet("W", model["cmd"]))
                s = json.loads((folder / (stem+".json")).read_text())
                expect(stem + " " + " ".join(f"{k}={v}" for k, v in s.items()))
                assert s["rc"] == 0 and s["status"] == 2 and s["index"]+1 == model["count"]
                assert s["hz"] == 54000000 and s["cycles"] == s["fetch"]+s["exec"]+model["count"]
                ms, cpu_ms = s["cycles"]/54000, s["cpu_ticks"]/27000
                assert abs(ms-cpu_ms) < .1
                raw = (folder / (stem+".raw")).read_bytes()
                assert raw == gold and len(raw) == 20580
                for h in model["heads"]:
                    block, raw = raw[:h["bytes"]], raw[h["bytes"]:]
                    expect(f"head stride={h['stride']} bytes={len(block)} crc={zlib.crc32(block):08X}")
                assert not raw
                expect(f"{stem} matched={len(gold)} bytes PASS")
                expect(packet("C", case["image"]))
                rows.append(dict(variant=variant, image=key, trial=trial, mode=mode, **s,
                                 ms=f"{ms:.6f}", cpu_ms=f"{cpu_ms:.6f}",
                                 head_sha256=hashlib.sha256(gold).hexdigest()))
    for case in plan["cases"]:
        expect(packet("C", case["png"]))
    heartbeat = next(lines)
    assert "FreeRTOS" in heartbeat and heartbeat.endswith("tick PASS") and not list(lines)
    return rows, log


def export(tag, groups):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    data, logs = [], []
    for variant, suffix, modes, count in groups:
        rows, log = verify(variant, tag+suffix, modes, count)
        data.extend(rows)
        logs.append(log)
        for mode in modes:
            group = [r for r in rows if r["mode"] == mode]
            rw = {(r["reads"], r["writes"]) for r in group}
            assert len(rw) == 1
            cyc = [r["cycles"] for r in group]
            print(variant, mode, len(cyc), *rw, "cycles", statistics.mean(cyc),
                  "ms", *(round(f(cyc)/54000, 6) for f in (min, statistics.mean, max)))
            for key in dict.fromkeys(r["image"] for r in group):
                avg = statistics.mean(r["cycles"] for r in group if r["image"] == key)
                print(key, avg, f"{avg/54000:.6f}")
    reports = REPO / "evaluation/npu/reports"
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / ("npu_"+tag)
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    out.with_name(out.name+"_uart.txt").write_text("\n".join(logs))
    return data


def compare(before, after, same_program):
    def by_trial(rows):
        return {(r["image"], r["trial"]): r for r in rows}
    a, b = by_trial(before), by_trial(after)
    assert len(a) == len(before) == len(after) == 12 and a.keys() == b.keys()
    for k, row in a.items():
        assert row["head_sha256"] == b[k]["head_sha256"]
        if same_program:
            for field in ("mode", "index", "reads", "writes", "hz"):
                assert row[field] == b[k][field], (k, field)
    old, new = (statistics.mean(r["cycles"] for r in group) for group in (before, after))
    print(f"Paired latency {old/54000:.6f} -> {new/54000:.6f} ms, "
          f"saved {(old-new)/54000:.6f} ms ({100*(1-new/old):.3f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["step01", "step02", "step03"])
    args = parser.parse_args()
    if args.step == "step01":
        data = export(args.step, [("yolo32", "-before", ["base", "ped"], 1),
                                  ("silu", "", ["ped", "silu"], 4)])
        compare([r for r in data if r["variant"] == "silu" and r["mode"] == "ped"],
                [r for r in data if r["mode"] == "silu"], False)
    else:
        old, tag, new = {"step02": ("silu", "step01", "early"),
                         "step03": ("early", "step02", "route_reg")}[args.step]
        prior, _ = verify(old, tag, ["ped", "silu"], 4)
        data = export(args.step, [(new, "", ["ped", "silu"], 4)])
        for name in ("ped", "silu"):
            compare([r for r in prior if r["mode"] == name],
                    [r for r in data if r["mode"] == name], True)
