"""Verify a TinyNPU v1 package against a fresh RTL run or its saved dumps."""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

from .abi import ABI_ID, BASE, SDRAM_SIZE, TARGET
from .package_io import json_file, sha256

ROOT = Path(__file__).resolve().parents[3]


def _load_manifest(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["target"] != TARGET or manifest.get("abi") != ABI_ID:
        raise ValueError(f"Expected a {TARGET} package with ABI {ABI_ID}")
    if manifest["format"] not in ("npu_v1", "hybrid_v1"):
        raise ValueError(f"unsupported package format {manifest['format']!r}")
    for name, expected_hash in manifest["artifact_sha256"].items():
        if Path(name).name != name:
            raise ValueError(f"invalid package artifact name: {name}")
        path = folder / name
        if not path.is_file() or sha256(path) != expected_hash:
            raise ValueError(f"package artifact changed or is missing: {name}")
    if not manifest["samples"] or any(not name or Path(name).name != name for name in manifest["samples"]):
        raise ValueError("invalid sample name in the package manifest")
    return manifest


def _check_outputs(folder: Path, command: Path, outputs: list[dict]) -> int:
    """Check every layer, then the still-live graph outputs in the final SDRAM image."""
    stem = command.stem
    trace = Path(str(command) + ".tensors").read_bytes()
    if trace != (folder / (stem + ".reference.tensors")).read_bytes():
        raise ValueError(f"{stem}: RTL intermediate tensor bytes differ from C reference")
    memory = Path(str(command) + ".sdram").read_bytes()
    if len(memory) != SDRAM_SIZE:
        raise ValueError(f"{stem}: RTL SDRAM dump has the wrong length")
    final = b"".join(memory[h["address"] - BASE : h["address"] - BASE + h["bytes"]] for h in outputs)
    if final != (folder / (stem + ".gold")).read_bytes():
        raise ValueError(f"{stem}: RTL output differs from C reference")
    return len(trace)


def _check_counters(command: Path, manifest: dict, trace_bytes: int, write_bytes: int) -> dict:
    stem = command.stem
    values = list(map(int, Path(str(command) + ".stats").read_text().split()))
    if manifest["format"] == "hybrid_v1":
        stages, npu_count, cpu_count, size, cycles, fetch, execute, reads, writes, hz = values
        expected = (manifest["stage_count"], manifest["npu_count"], manifest["cpu_count"])
        if (
            (stages, npu_count, cpu_count) != expected
            or size != trace_bytes
            or 4 * writes != write_bytes
            or cycles != fetch + execute + npu_count
            or hz != (54000000 if npu_count else 0)
            or (not npu_count and reads != 0)
        ):
            raise ValueError(f"{stem}: hybrid RTL stage or tensor counter mismatch")
        return {
            "sample": stem,
            "stages": stages,
            "npu_commands": npu_count,
            "cpu_stages": cpu_count,
            "checked_bytes": size,
            "npu_cycles": cycles,
            "read_words": reads,
            "write_words": writes,
            "npu_ms_at_54mhz": cycles / 54000,
        }
    count, size, cycles, reads, writes = values
    if count != manifest["command_count"] or size != trace_bytes or 4 * writes != write_bytes:
        raise ValueError(f"{stem}: RTL command or tensor counter mismatch")
    return {
        "sample": stem,
        "commands": count,
        "checked_bytes": size,
        "cycles": cycles,
        "read_words": reads,
        "write_words": writes,
        "ms_at_54mhz": cycles / 54000,
    }


def verify_package(folder: Path, *, existing: bool = False) -> list[dict]:
    """Check file integrity, tensor bytes and hardware counters for every packaged sample."""
    folder = folder.resolve()
    manifest = _load_manifest(folder)
    hybrid = manifest["format"] == "hybrid_v1"
    suffix = ".hybrid" if hybrid else ".cmd"
    commands = [folder / (name + suffix) for name in manifest["samples"]]
    if not existing:
        env = dict(
            os.environ,
            TN_STREAM="1",
            TN_PACKED="1",
            TN_DUMP_TENSORS="1",
            TN_DUMP_SDRAM="1",
            TN_LAYER_TRACE="0",
            TN_DWPW_TRACE="0",
            TN_PED_TRACE="0",
            TN_HYBRID="1" if hybrid else "0",
        )
        subprocess.run(
            ["bash", str(ROOT / "dv/run_npu.sh"), *map(str, commands)], cwd=ROOT, env=env, check=True
        )

    # View traces include the entire parent. Only the written channels count as DMA.
    with (folder / "schedule.csv").open(encoding="utf-8", newline="") as stream:
        write_bytes = sum(
            int(row["bytes"]) for row in csv.DictReader(stream) if not hybrid or row["device"] == "npu"
        )
    rows = []
    for command in commands:
        trace_bytes = _check_outputs(folder, command, manifest["outputs"])
        rows.append(_check_counters(command, manifest, trace_bytes, write_bytes))
    json_file(folder / "rtl_verification.json", {"target": TARGET, "result": "PASS", "cases": rows})
    return rows
