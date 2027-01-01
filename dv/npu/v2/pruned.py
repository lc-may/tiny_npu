"""Prepare a separate v2 suite for bit-exact channel pruning of the P7 VWW graph.

Run from the repository root with python3 -B -m dv.npu.v2.pruned [v2_NAME].
No new .gold values: all reference bytes come from the archived baseline.
"""

import argparse
import csv
import ctypes as ct
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from tools.tinynpu.v1.abi import A, BASE, CONV3, DESC_FIELDS, DW, FC, LIST, PW, SDRAM_SIZE, align4
from tools.tinynpu.v2.graph.prune import prune
from tools.tinynpu.v2.isa import decode
from . import suite


class Model(ct.Structure):
    _fields_ = [("sdram", ct.c_void_p), ("bytes", ct.c_size_t)]


class Result(ct.Structure):
    _fields_ = [(field, ct.c_uint32) for field in ("status", "index", "reads", "writes")]


TRACE = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_void_p, ct.c_size_t)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build_reference(folder):
    lib = Path(folder) / "tn2.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-shared",
            "-fPIC",
            "-iquote",
            "sdk/include",
            "-iquote",
            "tools/tinynpu/v1",
            "tools/tinynpu/v1/tn_model.c",
            "tools/tinynpu/v2/cmodel/tn2_model.c",
            "-o",
            str(lib),
        ],
        cwd=suite.ROOT,
        check=True,
    )
    fn = ct.CDLL(str(lib)).tn2_model_run
    fn.argtypes = [ct.POINTER(Model), ct.c_uint32, ct.c_uint32, ct.POINTER(Result), TRACE, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def replay(reference, cmd, params, image):
    ram = ct.create_string_buffer(SDRAM_SIZE)
    for offset, data in ((0, params), (A - BASE, image), (LIST - BASE, cmd)):
        ram[offset : offset + len(data)] = data
    model = Model(ct.addressof(ram), len(ram))
    result = Result()
    trace = []

    @TRACE
    def capture(_, index, desc, output, n):
        if index != len(trace):
            return -2
        trace.append(ct.string_at(output, n))
        return 0

    ret = reference(ct.byref(model), LIST, len(cmd) // 4, ct.byref(result), capture, None)
    if ret or result.status != 2 or result.index + 1 != len(trace):
        raise ValueError(f"C model failed at {result.index} status={result.status} error={ret}")
    return trace, result


def verify_trace(original, candidate, desc, channels, gold):
    if not len(original) == len(candidate) == len(channels) == len(desc):
        raise ValueError("Launch count changed")
    for i, (a, b, d, kept) in enumerate(zip(original, candidate, desc, channels)):
        co = align4(d[9])
        pixels = d[10] * d[11]
        if len(a) != pixels * co or len(b) != pixels * len(kept):
            raise ValueError(f"Trace size mismatch at {i}")
        for j, old in enumerate(kept):
            if a[old::co] != b[j :: len(kept)]:
                raise ValueError(f"Changed output at launch {i}, old channel {old}, new channel {j}")
    if original[-1] != gold or candidate[-1] != gold:
        raise ValueError("Original or transformed output differs from archived .gold")


def vww_macs(ds):
    return sum(d[9] * d[10] * d[11] * {CONV3: 27, DW: 9, PW: d[8], FC: d[8]}.get(d[0] & 255, 0) for d in ds)


def prepare_case(folder, plan, case, records, reference, dst):
    name = suite.checked_name(case["name"])
    if case["heads"] != [dict(address=A, bytes=4, stride=0)] or case["image"]["offset"] != A - BASE:
        raise ValueError(f"{name}: not the original VWW ABI")
    packet = case.get("params") or case["resident"]["params"]
    if packet["offset"] != 0 or "params2" in case or "rhs" in case:
        raise ValueError(f"{name}: expected single parameter bank")
    cmd = suite.contents(folder, case["cmd"])
    params = suite.contents(folder, packet)
    image = suite.contents(folder, case["image"])
    gold = (folder / (name + ".gold")).read_bytes()
    _, signature = suite.bind(folder, plan, case)
    descriptor = decode(cmd)
    rows = [row for row in records if row["case"] == name]
    if sorted(int(row["trial"]) for row in rows) != [1, 2, 3] or any(
        (row["result"], row["status"], row["input_sha256"], row["descriptor_sha256"], row["board_sha256"])
        != ("PASS", "2", signature, digest(descriptor), digest(gold))
        for row in rows
    ):
        raise ValueError(f"{name}: baseline payloads or board outputs differ")
    original = list(DESC_FIELDS.iter_unpack(descriptor))
    new = prune(cmd, params)
    new_desc = decode(new.stream)
    if len(new.params) >= len(params) or new_desc == descriptor:
        raise ValueError(f"{name}: no reduction")
    old_trace, old_result = replay(reference, cmd, params, image)
    new_trace, result = replay(reference, new.stream, new.params, image)
    # The P7-sized and compact X banks split different tiles. Validate
    # archived reads against that bitstream, then use current C counts.
    if old_result.writes != case["write_words"] or any(
        (int(r["read_words"]), int(r["write_words"])) != (case["read_words"], case["write_words"])
        for r in rows
    ):
        raise ValueError(f"{name}: invalid baseline DMA counters")
    verify_trace(old_trace, new_trace, original, new.channels, gold)
    item = dict(
        name=name,
        count=len(new.channels),
        words=len(new.stream) // 4,
        heads=case["heads"],
        read_words=result.reads,
        write_words=result.writes,
        cmd=suite.packet(dst, name + ".cmd", LIST - BASE, new.stream),
        params=suite.packet(dst, name + ".cmd.params", 0, new.params),
        image=suite.packet(dst, name + ".cmd.image", A - BASE, image),
    )
    (dst / (name + ".gold")).write_bytes(gold)
    _, new_signature = suite.bind(dst, {}, item)
    proof = dict(
        name=name,
        baseline_input_sha256=signature,
        pruned_input_sha256=new_signature,
        baseline_descriptor_sha256=digest(descriptor),
        pruned_descriptor_sha256=digest(new_desc),
        baseline_cmd_sha256=digest(cmd),
        pruned_cmd_sha256=digest(new.stream),
        baseline_params_sha256=digest(params),
        pruned_params_sha256=digest(new.params),
        image_sha256=digest(image),
        baseline_gold_sha256=digest(gold),
        pruned_output_sha256=digest(new_trace[-1]),
        baseline_macs=vww_macs(original),
        pruned_macs=vww_macs(DESC_FIELDS.iter_unpack(new_desc)),
        baseline_params_bytes=len(params),
        pruned_params_bytes=len(new.params),
        retained_tensor_bytes=sum(map(len, new_trace)),
        retained_sha256=digest(b"".join(new_trace)),
        channel_map=new.channels,
    )
    print(
        f"C PASS {name} retained={proof['retained_tensor_bytes']} B "
        f"params={len(params)}->{len(new.params)} B MACs={proof['baseline_macs']}->{proof['pruned_macs']}"
    )
    return item, proof


def prepare(name):
    if not suite.checked_name(name).startswith("v2_"):
        raise ValueError("Choose a new v2_ suite name")
    src = suite.P1 / "v2_benchmark"
    dst = suite.P1 / name
    plan = json.loads((src / "plan.json").read_text())
    cases = [c for c in plan["cases"] if c["name"].startswith("vww__")]
    report = suite.ROOT / "evaluation/npu/v2/reports/v2_benchmark.csv"
    with report.open(newline="") as f:
        records = list(csv.DictReader(f))
    if len({c["name"] for c in cases}) != 3 or len(cases) != 3:
        raise ValueError("Expected all three archived VWW inputs")
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    with tempfile.TemporaryDirectory() as build, tempfile.TemporaryDirectory(dir=suite.P1) as tmp:
        reference = build_reference(build)
        pending = Path(tmp)
        results = [prepare_case(src, plan, c, records, reference, pending) for c in cases]
        verification = dict(baseline_sha256=digest(report.read_bytes()), cases=[p for _, p in results])
        (pending / "equivalence.json").write_text(json.dumps(verification, indent=2) + "\n")
        bundle = dict(target="tinynpu_v2", abi="0x544e0200", cases=[c for c, _ in results])
        (pending / "plan.json").write_text(json.dumps(bundle, indent=2) + "\n")
        pending.rename(dst)
    print(f"Ready for BL4 DV and FPGA: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", default="v2_pruned")
    prepare(parser.parse_args().suite)
