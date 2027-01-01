"""Build, replay and audit the same v2.0 stream on C11, BL4 RTL and the FPGA.

Run from the repository root. All generated inputs live in work/p1 for
compatibility with the SRAM-only UART loader. No historical capture fallback.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import csv
import hashlib
import json
import re
import struct
import subprocess
import zlib
from pathlib import Path

from tools.tinynpu.v2.isa import decode, encode, END

ROOT = Path(__file__).resolve().parents[3]
P1 = ROOT / "work/p1"
LIST = 0x750000
KEYS = ("params", "params2", "image", "rhs", "cmd")
BASE = 0x30000000
MODELS = ("resnet8", "vww", "kws", "mbv2", "lite0")


def checked_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(f"Invalid case or suite name {name!r}")
    return name


def contents(folder, part):
    file = folder / part["file"]
    if file.parent != folder or any(c.isspace() for c in file.name):
        raise ValueError(file)
    data = file.read_bytes()
    if len(data) != part["length"] or zlib.crc32(data) != part["crc"]:
        raise ValueError(f"Packet mismatch: {file}")
    return data


def packet(folder, name, offset, data):
    (folder / name).write_bytes(data)
    return dict(file=name, offset=offset, length=len(data), crc=zlib.crc32(data))


def converted(src, dst, prefix="", match=None, first=False, share_constants=False):
    plan = json.loads((src / "plan.json").read_text())
    resident = {k: plan[k] for k in ("params", "params2") if k in plan}
    selected = 0
    previous = {}
    for case in plan["cases"]:
        # Several archived suites upload constants once then reuse them.
        resident.update({k: case[k] for k in ("params", "params2") if k in case})
        if match and not case["name"].endswith(match):
            continue
        if case.get("hybrid") or case.get("tile"):
            raise ValueError("Only single-submission NPU graphs are supported")
        name = checked_name(prefix + case["name"])
        old = contents(src, case["cmd"])
        cmd = encode(old)
        if decode(cmd) != old or len(old) != case["count"] * 64:
            raise ValueError(f"{name} opcode round trip")
        item = dict(name=name, count=case["count"], words=len(cmd)//4,
                    heads=case["heads"], cmd=packet(dst, name+".cmd", LIST, cmd))
        for k in ("read_words", "write_words"):
            if k in case:
                item[k] = case[k]
        for k in KEYS[:-1]:
            part = case.get(k, resident.get(k))
            if part:
                data = contents(src, part)
                if data:
                    if share_constants and k in ("params", "params2"):
                        # The UART loader retains constants between submissions.
                        # Every standalone C/DV case still loads its own copy.
                        if k in previous and previous[k]["offset"] == part["offset"] and contents(dst, previous[k]) == data:
                            item.setdefault("resident", {})[k] = previous[k]
                            continue
                    filename = name+".cmd."+k
                    item[k] = packet(dst, filename, part["offset"], data)
                    previous[k] = item[k]
        (dst / (name+".gold")).write_bytes((src / (case["name"]+".gold")).read_bytes())
        yield item
        selected += 1
        if first:
            break
    if not selected:
        raise ValueError(f"No cases selected from {src}")


def boundaries(dst):
    def add(name, data, status=0x204, index=0, launches=0):
        data = struct.pack(f"<{len(data)}I", *data)
        c = dict(name=name, count=launches, words=len(data)//4, heads=[],
                 read_words=launches, write_words=launches,
                 cmd=packet(dst, name+".cmd", LIST, data))
        if status != 2:
            c.update(expected_status=status, expected_index=index)
        if launches:
            c["image"] = packet(dst, name+".rgbx", 0x390000, bytes([128, 254, 3, 127]))
            c["heads"] = [dict(address=0x304D0000, bytes=4, stride=0)]
            (dst/(name+".gold")).write_bytes(bytes([253, 254, 3, 100]))
        return c

    # 1x1x4 CLAMP. The first 32-bit payload crosses the 16-word line.
    setup = [0x81390000, 0x834D0000, 0x86010001, 0x87040004, 0x88010001]
    full = setup + [0x8F000000]*10 + [0x9B000000, 0x64FD]
    op = 0x02010005
    yield add("split_set32", full+[op, END], 2, launches=1)
    yield add("fresh_registers", [op, END], 0x304)
    yield add("max_stream", [0x8F000000]*(16384-1025-len(full))+full+[op]*1024+[END], 2, launches=1024)
    yield add("launch_limit", full+[op]*1025+[END], index=1024, launches=1024)
    yield add("end_only", [END])
    yield add("late_error", full+[op, END, 0], index=1, launches=1)
    yield add("missing_end", full+[op], index=1, launches=1)
    yield add("truncated_set32", [0x95000000])
    yield add("reserved_register", [0x80000000, END])
    yield add("reserved_bits", [0x91000001, 0, END])
    yield add("bad_address", [0x81390001]+full[1:]+[op, END], 0x304)
    yield add("in_place", full+[0x83390000, op, END], 0x404)
    yield add("wrong_abi", [0x01010005]+[0]*15)
    yield add("bad_opcode", full+[0x020100ff, END])
    yield add("recovered", full+[op, END], 2, launches=1)


def prepare(suite, source):
    dst = P1 / suite
    if not suite.startswith("v2_") or dst.exists():
        raise ValueError("Use a separate v2_* test directory")
    dst.mkdir(parents=True)
    if source == "boundary":
        cases = list(boundaries(dst))
    elif source == "models":
        cases = [c for m in MODELS for c in converted(P1/("p7_"+m), dst, match="__p7", first=True)]
    elif source == "benchmark":
        cases = []
        for m in MODELS:
            samples = list(converted(P1/("p7_"+m), dst, match="__p7", share_constants=True))
            if len(samples) != (5 if m == "kws" else 3):
                raise ValueError(f"Incomplete P7 inputs for {m}")
            cases.extend(samples)
    elif source == "graphs":
        graphs = ROOT / (ROOT/"work/p7/latest_graphs.txt").read_text().strip()
        packages = sorted((graphs / "packages").glob("*/plan.json"))
        if len(packages) != 34:
            raise ValueError("Generate the 34 graph fixtures with dv/run_p7.sh first")
        cases = [c for p in packages for c in converted(p.parent, dst, p.parent.name+"__")]
    else:
        cases = list(converted(P1 / checked_name(source), dst))
    plan = dict(target="tinynpu_v2", abi="0x544e0200", cases=cases)
    (dst/"plan.json").write_text(json.dumps(plan, indent=2)+"\n")
    # Imported packets can contain P7 counts for larger X/W banks.
    # Recompute with the v2 C model and verify the existing gold bytes.
    if source != "boundary" and any("read_words" in c for c in cases):
        from .compact import remeasure
        remeasure(dst)
    print(f"Prepared {suite}: {len(cases)} cases, {sum(c['words'] for c in cases)} words")


def bundle(suite, suites):
    """Combine fixtures before running DV so a single JTAG load covers all suites."""
    if not suite.startswith("v2_") or suite in suites:
        raise ValueError("Use a new v2_* suite")
    dst = P1 / suite
    dst.mkdir(parents=True, exist_ok=False)
    cases = []
    for src_name in suites:
        src = P1/src_name
        plan = json.loads((src/"plan.json").read_text())
        if plan["target"] != "tinynpu_v2" or plan["abi"] != "0x544e0200":
            raise ValueError(f"Expected a pure v2.0 suite: {src_name}")
        for c in plan["cases"]:
            old = checked_name(c["name"])
            new = src_name+"__"+old
            item = dict(c, name=new)
            resident = item.pop("resident", {})
            for k in KEYS:
                part = c.get(k, resident.get(k, plan.get(k)))
                if part:
                    item[k] = packet(dst, new+"."+k, part["offset"], contents(src, part))
            if c["heads"]:
                (dst/(new+".gold")).write_bytes((src/(old+".gold")).read_bytes())
            cases.append(item)
    result = dict(target="tinynpu_v2", abi="0x544e0200", cases=cases)
    (dst/"plan.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"Prepared {suite}: {len(cases)} cases in {len(suites)} suites")


def expected(c):
    return c.get("expected_status", 2), c.get("expected_index", c["count"]-1)


def check_upload(part):
    """Mirror tn_board_test's W-packet bounds before opening the UART."""
    off, length = part["offset"], part["length"]
    end = off + length
    if (off < 0 or length <= 0 or (off | length) & 3 or not (
            end <= 0x4D0000 or  # primary parameters and all of slot A
            (off == 0x610000 and length <= 0x10000) or
            (0x630000 <= off and end <= LIST) or
            (LIST <= off and end <= 0x760000))):
        raise ValueError(f"{part['file']}: firmware rejects upload at {off:#x} ({length} bytes)")


def restage(suite, source):
    """Copy immutable packets only. Preserve names and resident-weight reuse."""
    if not suite.startswith("v2_") or not source.startswith("v2_"):
        raise ValueError("Expected v2_* suite names")
    src, dst = P1/source, P1/suite
    plan = json.loads((src/"plan.json").read_text())
    if plan["target"] != "tinynpu_v2" or plan["abi"] != "0x544e0200":
        raise ValueError("Expected a v2.0 package")
    dst.mkdir(parents=True, exist_ok=False)
    for case in plan["cases"]:
        name = checked_name(case["name"])
        for key in KEYS:
            part = case.get(key, case.get("resident", {}).get(key, plan.get(key)))
            if part:
                data = contents(src, part)
                (dst/part["file"]).write_bytes(data)
        if case["heads"]:
            (dst/(name+".gold")).write_bytes((src/(name+".gold")).read_bytes())
        if bind(src, plan, case) != bind(dst, plan, case):
            raise ValueError(f"{name}: packet identity changed")
    (dst/"plan.json").write_bytes((src/"plan.json").read_bytes())
    print(f"Staged {len(plan['cases'])} fresh cases in {suite}")


def bind(folder, plan, case):
    # Record the exact payloads validated by C and DV, including inputs and outputs.
    name = checked_name(case["name"])
    parts = [case.get(k, case.get("resident", {}).get(k, plan.get(k))) for k in KEYS]
    parts = [p for p in parts if p]
    digest = hashlib.sha256(json.dumps(case, sort_keys=True).encode())
    heads = case["heads"]
    hdr = [case["words"], *expected(case), case.get("read_words", 0xffffffff),
           case.get("write_words", 0xffffffff), len(parts), len(heads)]
    lines = [" ".join(map(str, hdr))]
    for p in parts:
        data = contents(folder, p)
        digest.update(struct.pack("<II", p["offset"], len(data)))
        digest.update(data)
        lines.append(f"{p['offset']} {len(data)} {p['file']}")
    if case["cmd"]["length"] != case["words"]*4 or case["cmd"]["offset"] != LIST:
        raise ValueError(f"{name}: invalid command span")
    for h in heads:
        lines.append(f"{h['address']-BASE} {h['bytes']}")
    if heads:
        digest.update((folder / (name+".gold")).read_bytes())
    return "\n".join(lines)+"\n", digest.hexdigest()


def source_digest():
    sources = hashlib.sha256()
    for pattern in ("rtl/npu/v1/*.sv", "rtl/npu/v2/**/*.sv", "rtl/memory/*sdram*.sv",
                    "dv/npu/testbench.hpp", "dv/npu/v2/tb_stream.cpp", "dv/tb_tn_stream.sv",
                    "dv/npu/v2/run.sh", "sdk/include/tiny_npu_ops.h",
                    "tools/tinynpu/v1/tn_model.[ch]", "tools/tinynpu/v2/cmodel/tn2_model.[ch]"):
        for src in sorted(ROOT.glob(pattern)):
            sources.update(src.relative_to(ROOT).as_posix().encode())
            sources.update(src.read_bytes().replace(b"\r\n", b"\n"))
    return sources.hexdigest()


def simulation_record(folder, signatures):
    return {"sources": source_digest(), "inputs": signatures,
            "results": {name: hashlib.sha256((folder/(name+".dv")).read_bytes()).hexdigest()
                        for name in signatures},
            "profiles": {name: hashlib.sha256((folder/(name+".profile")).read_bytes()).hexdigest()
                         for name in signatures}}


def profile_rows(folder, case, cycles):
    """One row per retired launch. Keep END and malformed streams separate."""
    name = case["name"]
    parts = [tuple(map(int, line.split())) for line in (folder/(name+".profile")).read_text().splitlines()]
    if (len(parts) != case["count"]+1 or sum(p[0] for p in parts) != cycles
            or parts[-1][1:] != (0, 0, 0)):
        raise ValueError(f"{name}: inconsistent per-launch cycle counters")
    for i, (total, dot, ahead, captures) in enumerate(parts):
        if not (0 <= ahead <= dot <= total and 0 <= captures <= dot):
            raise ValueError(f"{name}: invalid DOT counters at launch {i}")
        yield dict(case=name, index=i if i < case["count"] else -1,
                   cycles=total, dot_cycles=dot, ahead_cycles=ahead, captures=captures)


def audit(suite, sim=None, tag=None, *, verify_only=False):
    if verify_only and (sim is not None or tag is None):
        raise ValueError("Capture verification needs a board tag and no simulator")
    folder = P1 / suite
    plan = json.loads((folder/"plan.json").read_text())
    cases = plan["cases"]
    names = [checked_name(c["name"]) for c in cases]
    if plan["target"] != "tinynpu_v2" or plan["abi"] != "0x544e0200" or not names or len(names) != len(set(names)):
        raise ValueError(f"Invalid v2 suite {suite}")
    signatures = {}
    constants = {k: plan[k] for k in ("params", "params2") if k in plan}
    for case in cases:
        if not sim:
            for key in KEYS:
                part = case.get(key, case.get("resident", {}).get(key, plan.get(key)))
                if part:
                    check_upload(part)
        for k, part in case.get("resident", {}).items():
            if k not in constants or part != constants[k] or k in case:
                raise ValueError(f"{case['name']}: no matching resident constants for {k}")
        constants.update({k: case[k] for k in ("params", "params2") if k in case})
        spec, key = bind(folder, plan, case)
        signatures[case["name"]] = key
        if sim:
            (folder/(case["name"]+".case")).write_text(spec)
    stamp = folder/"simulated.json"
    if sim:
        stamp.unlink(missing_ok=True)
        sources = source_digest()
        for name in names:
            (folder/(name+".dv")).unlink(missing_ok=True)
            (folder/(name+".profile")).unlink(missing_ok=True)
        # Independent cases each initialize their own SDRAM from the packet.
        # Keep report order stable even when large models run concurrently.
        jobs = min(len(names), int(os.environ.get("TN_CASE_JOBS", 1)))
        if jobs < 1:
            raise ValueError("TN_CASE_JOBS must be positive")
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = [pool.submit(subprocess.run, [str(sim.resolve()), *names[j::jobs]],
                                   cwd=folder, check=True) for j in range(jobs)]
            for future in results:
                future.result()
        record = simulation_record(folder, signatures)
        if record["sources"] != sources:
            raise ValueError("C or RTL sources changed during simulation")
        stamp.write_text(json.dumps(record, indent=2)+"\n")
        return
    if json.loads(stamp.read_text()) != simulation_record(folder, signatures):
        raise ValueError(f"{suite}: sources, inputs or results changed after simulation")
    if tag is None:
        return
    profiles = [r for c in cases for r in profile_rows(
        folder, c, int((folder/(c["name"]+".dv")).read_text().split()[5]))]
    board = folder/("board-npu_v2-"+checked_name(tag))
    log = (board/"uart.log").read_text()
    if "TNV2 baud=" not in log or "tick PASS" not in log:
        raise ValueError("Incomplete FPGA run")
    if "simulation_sha256="+hashlib.sha256(stamp.read_bytes()).hexdigest().upper() not in log:
        raise ValueError("Board log refers to a different set of inputs")
    fs, fw = [re.search(k+r"_sha256=([0-9a-fA-F]{64})",log)[1].lower() for k in ("fs","firmware")]
    rows = []
    repeat = int(re.search(r"repeat=(\d+)", log)[1])
    if not 1 <= repeat <= 100:
        raise ValueError("Invalid trial count")
    uart_stats = [line for line in log.splitlines() if " rc=" in line]
    if len(uart_stats) != len(cases)*repeat:
        raise ValueError("Unexpected FPGA result count")
    counters = ("rc", "status", "index", "cycles", "fetch", "exec", "reads", "writes", "hz", "cpu_ticks")
    for c, trial in ((c, t) for c in cases for t in range(1, repeat+1)):
        name = c["name"]
        stem = name+"-npu"+(f"-r{trial}" if trial>1 else "")
        status, idx, r, w, size, cycles, fetch, execute = map(int, (folder/(name+".dv")).read_text().split())
        stats = json.loads((board/(stem+".json")).read_text(encoding="ascii"))
        if uart_stats[len(rows)] != stem + " " + " ".join(f"{k}={stats[k]}" for k in counters):
            raise ValueError(f"{stem}: saved FPGA counters differ from the UART log")
        target = (status, idx, r, w, 54000000, 0 if status==2 else 0xfffffffd)
        if (status, idx) != expected(c) or tuple(stats[k] for k in ("status","index","reads","writes","hz","rc")) != target:
            raise ValueError(f"{name}: C, DV and FPGA status/index/counters disagree")
        if status == 2 and (stats["cycles"] != stats["fetch"]+stats["exec"]+c["count"]
                            or cycles != fetch+execute+c["count"]):
            raise ValueError(f"{name}: inconsistent cycle counters")
        actual = (board/(stem+".raw")).read_bytes() if c["heads"] else b""
        if c["heads"] and actual != (folder/(name+".gold")).read_bytes():
            raise ValueError(f"{name}: final outputs differ")
        cmd = contents(folder, c["cmd"])
        desc_hash = hashlib.sha256(decode(cmd)).hexdigest() if status == 2 else ""
        rows.append(dict(case=name, trial=trial, launches=c["count"], words=c["words"], status=status, index=idx,
                         read_words=r, write_words=w, dv_tensor_bytes=size, board_bytes=len(actual),
                         dv_cycles=cycles, dv_fetch=fetch, dv_exec=execute, board_cycles=stats["cycles"],
                         board_fetch=stats["fetch"], board_exec=stats["exec"], hz=stats["hz"],
                         image_crc32=f"{c['image']['crc']:08X}" if c.get("image") else "",
                         output_crc32=f"{zlib.crc32(actual):08X}", descriptor_sha256=desc_hash,
                         input_sha256=signatures[name], board_sha256=hashlib.sha256(actual).hexdigest(),
                         bitstream_sha256=fs, firmware_sha256=fw, result="PASS"))
    report = ROOT/"evaluation/npu/v2/reports"
    if verify_only:
        for suffix, records in [(".csv", rows), ("_profile.csv", profiles)]:
            with (report/(suite+suffix)).open(newline="") as f:
                saved = list(csv.DictReader(f))
            if saved != [{k: str(v) for k, v in r.items()} for r in records]:
                raise ValueError(f"{suite+suffix}: disagrees with local captures")
        if ((report/(suite+"_uart.txt")).read_text() != log
                or (report/(suite+"_simulated.json")).read_text() != stamp.read_text()):
            raise ValueError(f"{suite}: archived UART or DV record changed")
        return
    report.mkdir(parents=True,exist_ok=True)
    with (report/(suite+"_profile.csv")).open("w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=profiles[0], lineterminator="\n")
        wcsv.writeheader()
        wcsv.writerows(profiles)
    with (report/(suite+".csv")).open("w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        wcsv.writeheader()
        wcsv.writerows(rows)
    (report/(suite+"_uart.txt")).write_text(log)
    (report/(suite+"_simulated.json")).write_bytes(stamp.read_bytes())
    print(f"PASS C + BL4 DV + FPGA {suite}: {len(rows)} cases, {sum(r['board_bytes'] for r in rows)} output bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    bundle_cli = sub.add_parser("bundle")
    bundle_cli.add_argument("suite", type=checked_name)
    bundle_cli.add_argument("sources", nargs="+", type=checked_name)
    prepare_cli = sub.add_parser("prepare")
    prepare_cli.add_argument("source")
    clone_cli = sub.add_parser("restage")
    clone_cli.add_argument("source", type=checked_name)
    clone_cli.add_argument("suite", type=checked_name)
    simulate_cli = sub.add_parser("simulate")
    simulate_cli.add_argument("--sim", type=Path, required=True)
    check_cli = sub.add_parser("audit")
    check_cli.add_argument("--tag", required=True)
    for cli in (prepare_cli, simulate_cli, check_cli, sub.add_parser("preflight")):
        cli.add_argument("suite", type=checked_name)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.suite,args.source)
    elif args.action == "restage":
        restage(args.suite,args.source)
    elif args.action == "bundle":
        bundle(args.suite, args.sources)
    elif args.action == "simulate":
        audit(args.suite,sim=args.sim)
    else:
        audit(args.suite,tag=getattr(args, "tag", None))
