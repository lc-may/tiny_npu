"""Restage verified inputs and recalculate DMA counts for compact operand RAM.

Only read_words can change. Every output byte is compared with the existing
golden file before Verilator and the UART test reuse the same plan.
"""

import argparse
import ctypes as ct
import json
import tempfile

from tools.tinynpu.v1.abi import BASE, LIST, SDRAM_SIZE
from . import pruned, suite


SETS = {
    "full": "v2_pipe_full",
    "bench": "v2_pipe_bench",
    "yolo": "v2_yolo_all",
    "extras": "v2_extensions",
    "math": "v2_math",
    "avg": "v2_avgpool",
    "pruned": "v2_pruned",
}


def remeasure(folder):
    path = folder / "plan.json"
    plan = json.loads(path.read_text())
    changed = 0
    ram = ct.create_string_buffer(SDRAM_SIZE)
    model = pruned.Model(ct.addressof(ram), SDRAM_SIZE)
    with tempfile.TemporaryDirectory() as tmp:
        run = pruned.build_reference(tmp)
        for case in plan["cases"]:
            name = suite.checked_name(case["name"])
            ct.memset(ram, 0xA5, SDRAM_SIZE)
            for key in suite.KEYS:
                part = case.get(key, case.get("resident", {}).get(key, plan.get(key)))
                if part:
                    suite.check_upload(part)
                    off = part["offset"]
                    ram[off:off+part["length"]] = suite.contents(folder, part)
            result = pruned.Result()
            rc = run(ct.byref(model), LIST, case["words"], ct.byref(result), pruned.TRACE(), None)
            if ((result.status, result.index) != suite.expected(case)
                    or rc != (result.status >> 8) or case.get("write_words", result.writes) != result.writes):
                raise ValueError(f"{name}: status={result.status}, rc={rc}, writes={result.writes}")
            if case["heads"]:
                out = b"".join(ram[h["address"]-BASE:h["address"]-BASE+h["bytes"]] for h in case["heads"])
                if out != (folder/(name+".gold")).read_bytes():
                    raise ValueError(f"{name}: changed output")
            if "read_words" in case:
                changed += case["read_words"] != result.reads
                case["read_words"] = result.reads
    path.write_text(json.dumps(plan, indent=2)+"\n")
    print(f"{folder.name}: checked {len(plan['cases'])} C runs, updated {changed} read counts", flush=True)


def prepare(tag, keys):
    for key in keys:
        name = f"v2_{tag}_{key}"
        suite.restage(name, SETS[key])
        remeasure(suite.P1 / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", type=suite.checked_name)
    parser.add_argument("sets", nargs="+", choices=SETS)
    args = parser.parse_args()
    prepare(args.tag, args.sets)
