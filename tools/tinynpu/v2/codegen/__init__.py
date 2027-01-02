"""Emit pure-NPU v2.0 packages using the existing quantized graph lowering."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zlib
from pathlib import Path

from ...v1 import abi as v1
from ..isa import WORD, decode, encode

TARGET = "tinynpu_v2"
ABI_ID = "0x544e0200"
FORMAT = "npu_v2"
VERSION = "2.0.0"
_V1_IMAGE_LIMIT = 224 * 224 * 4
_COMPILE_METADATA = {
    "accuracy.json",
    "calibration.json",
    "instruction_quantization.json",
    "optimized.onnx",
    "quantization.json",
    "schedule.csv",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: expected an object")
    return data


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _output_path(path: Path) -> Path:
    if path.is_symlink() or path.exists():
        raise ValueError(f"output already exists: {path}")
    return path.resolve()


def _packet(path: Path, address: int) -> dict:
    data = path.read_bytes()
    return {"file": path.name, "offset": address - v1.BASE, "length": len(data), "crc": zlib.crc32(data)}


def _plan(folder: Path, manifest: dict, model: str, *, version: int) -> dict:
    """Rebuild board packets from local artifacts, never from external filenames."""
    count = manifest["command_count"]
    plan = {"model": model, "target": manifest["target"], "cases": []}
    if version == 2:
        plan["abi"] = ABI_ID
    for key, address in (("params", v1.BASE), ("params2", v1.PARAM2)):
        path = folder / ("model." + key)
        if path.stat().st_size:
            plan[key] = _packet(path, address)
    heads = [{"address": h["address"], "bytes": h["bytes"], "stride": 1} for h in manifest["outputs"]]
    image_limit = v1.SLOT_BYTES if version == 2 else _V1_IMAGE_LIMIT
    for stem in manifest["samples"]:
        image = _packet(folder / (stem + ".cmd.rgbx"), manifest["input"]["address"])
        if image["offset"] != v1.A - v1.BASE or image["length"] > image_limit:
            raise ValueError(f"{stem}: input exceeds the board loader range")
        case = {
            "name": stem,
            "count": count,
            "cmd": _packet(folder / (stem + ".cmd"), v1.LIST),
            "image": image,
            "heads": heads,
        }
        if version == 2:
            case["words"] = manifest["command_words"]
        plan["cases"].append(case)
    return plan


def write_sample(stage, manifest, model, program, image, trace, heads):
    """Write one native v2 sample into an empty staging directory."""
    (stem,) = manifest["samples"]
    (stage / "model.cmd").write_bytes(program.cmd)
    (stage / (stem + ".cmd")).write_bytes(program.cmd)
    for suffix, data in (".params", program.params), (".params2", program.params2):
        (stage / ("model" + suffix)).write_bytes(data)
        if suffix == ".params" or data:
            (stage / (stem + ".cmd" + suffix)).write_bytes(data)
    (stage / (stem + ".cmd.rgbx")).write_bytes(image)
    (stage / (stem + ".gold")).write_bytes(b"".join(heads))
    (stage / (stem + ".reference.tensors")).write_bytes(b"".join(trace))
    _write_json(stage / "plan.json", _plan(stage, manifest, model, version=2))
    manifest["artifact_sha256"] = {p.name: _sha256(p) for p in sorted(stage.iterdir())}
    _write_json(stage / "manifest.json", manifest)


def _check_artifacts(folder: Path, manifest: dict, version: int) -> None:
    samples = manifest["samples"]
    if (
        not isinstance(samples, list)
        or not samples
        or any(not isinstance(s, str) or not re.fullmatch(r"sample_[0-9]+", s) for s in samples)
        or len(set(samples)) != len(samples)
    ):
        raise ValueError("invalid or duplicate sample names")
    hashes = manifest["artifact_sha256"]
    if not isinstance(hashes, dict):
        raise ValueError("invalid artifact hash table")
    required = {"model.cmd", "model.params", "model.params2"}
    for stem in samples:
        required.update(stem + s for s in (".cmd", ".cmd.rgbx", ".cmd.params", ".gold", ".reference.tensors"))
        if manifest["parameter2_bytes"]:
            required.add(stem + ".cmd.params2")
    if manifest["board_plan"] is not None:
        if manifest["board_plan"] != "plan.json":
            raise ValueError("invalid board plan filename")
        required.add("plan.json")
    if not required.issubset(hashes):
        raise ValueError(f"missing artifact hashes: {sorted(required.difference(hashes))}")
    allowed = required | _COMPILE_METADATA
    if version == 2:
        allowed.remove("accuracy.json")
        allowed.add("v1_accuracy.json")
    for name, digest in hashes.items():
        if name not in allowed:
            raise ValueError(f"invalid artifact name: {name}")
        path = folder / name
        if path.is_symlink() or not path.is_file() or _sha256(path) != digest:
            raise ValueError(f"changed or missing artifact: {name}")


def _read_package(folder: Path, *, version: int) -> dict:
    manifest = _read_json(folder / "manifest.json")
    expected = (v1.TARGET, v1.ABI_ID, "npu_v1") if version == 1 else (TARGET, ABI_ID, FORMAT)
    if tuple(manifest.get(k) for k in ("target", "abi", "format")) != expected:
        raise ValueError(f"expected a pure {expected[0]} package with ABI {expected[1]}")
    _check_artifacts(folder, manifest, version)
    hashes = manifest["artifact_sha256"]
    stream = (folder / "model.cmd").read_bytes()
    if version == 2:
        if manifest["command_words"] * WORD.size != len(stream) or manifest["command_bytes"] != len(stream):
            raise ValueError("incorrect v2 stream size")
        stream = decode(stream)
        if hashlib.sha256(stream).hexdigest() != manifest["reference"]["descriptor_sha256"]:
            raise ValueError("v2 launches differ from the source descriptors")
    if len(stream) != manifest["command_count"] * v1.DESC.size:
        raise ValueError("incorrect launch count")
    for name, size, limit in (
        ("model.params", manifest["parameter_bytes"], v1.A - v1.BASE),
        ("model.params2", manifest["parameter2_bytes"], v1.LIST - v1.PARAM2),
    ):
        if not 0 <= size <= limit or size % 4 or (folder / name).stat().st_size != size:
            raise ValueError(f"incorrect parameter size: {name}")
    if not manifest["outputs"]:
        raise ValueError("missing graph outputs")
    for tensor in [manifest["input"], *manifest["outputs"]]:
        size, address = tensor["bytes"], tensor["address"]
        if size <= 0 or size % 4 or address % 4 or not v1.BASE <= address <= v1.BASE + v1.SDRAM_SIZE - size:
            raise ValueError("invalid tensor size or address")
    expected_gold = sum(head["bytes"] for head in manifest["outputs"])
    for stem in manifest["samples"]:
        for suffix, sample_suffix in (
            (".cmd", ".cmd"),
            (".params", ".cmd.params"),
            (".params2", ".cmd.params2"),
        ):
            name = stem + sample_suffix
            if suffix == ".params2" and not manifest["parameter2_bytes"]:
                if (folder / name).exists():
                    raise ValueError(f"unexpected parameter bank: {name}")
                continue
            if hashes[name] != hashes["model" + suffix]:
                raise ValueError(f"{name} differs from model{suffix}")
        if (folder / (stem + ".gold")).stat().st_size != expected_gold:
            raise ValueError(f"{stem}: incorrect reference output size")
        if (folder / (stem + ".cmd.rgbx")).stat().st_size != manifest["input"]["bytes"]:
            raise ValueError(f"{stem}: incorrect input size")
    if manifest["board_plan"]:
        plan = _read_json(folder / "plan.json")
        if plan != _plan(folder, manifest, plan["model"], version=version):
            raise ValueError("board plan disagrees with package artifacts")
    return manifest


def inspect_package(folder: Path) -> dict:
    """Check ABI, packet lengths, CRCs, hashes and syntax without claiming hardware verification."""
    return _read_package(folder, version=2)


def convert_package(source: Path, output: Path) -> dict:
    """Convert a v1 compiler package without touching the original or copying old run logs."""
    source = source.resolve()
    output = _output_path(output)
    if source in output.parents:
        raise ValueError("output must be outside the source package")
    original = _read_package(source, version=1)
    descriptors = (source / "model.cmd").read_bytes()
    stream = encode(descriptors)
    if decode(stream) != descriptors:
        raise ValueError("v2 stream failed descriptor round trip")
    manifest = {
        **original,
        "target": TARGET,
        "abi": ABI_ID,
        "format": FORMAT,
        "compiler_version": VERSION,
        "command_words": len(stream) // WORD.size,
        "command_bytes": len(stream),
        "reference": {
            "target": v1.TARGET,
            "compiler_version": original["compiler_version"],
            "manifest_sha256": _sha256(source / "manifest.json"),
            "descriptor_sha256": original["artifact_sha256"]["model.cmd"],
            "description": "v1 C model gold and intermediate tensors for comparison with v2",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="tn2-") as tmp:
        stage = Path(tmp)
        for name in original["artifact_sha256"]:
            if name == "plan.json":
                continue
            if name.endswith(".cmd"):
                (stage / name).write_bytes(stream)
            else:
                # Accuracy metrics compare the original v1 reference against FP32.
                dst = "v1_accuracy.json" if name == "accuracy.json" else name
                shutil.copyfile(source / name, stage / dst)
        # A valid large input may have suppressed the v1 loader plan.
        image = original["input"]
        if original["board_plan"] or (
            image["address"] == v1.A and _V1_IMAGE_LIMIT < image["bytes"] <= v1.SLOT_BYTES
        ):
            model = _read_json(source / "plan.json")["model"] if original["board_plan"] else source.name
            manifest["board_plan"] = "plan.json"
            _write_json(stage / "plan.json", _plan(stage, manifest, model, version=2))
        manifest["artifact_sha256"] = {p.name: _sha256(p) for p in sorted(stage.iterdir())}
        _write_json(stage / "manifest.json", manifest)
        inspect_package(stage)
        stage.rename(_output_path(output))
    return manifest


def compile_model(model_path: Path, calibration_path: Path, output: Path, **options) -> dict:
    """Run the v1 ONNX frontend, graph optimizations, PTQ and integer reference, then emit v2."""
    from ...v1.pipeline import compile_model as lower_onnx
    from ..graph.shapes import prepare_shapes

    output = _output_path(output)
    if options.get("hybrid"):
        raise ValueError("v2.0 supports pure NPU packages only")
    with tempfile.TemporaryDirectory(prefix="tn2-onnx-") as tmp:
        source = Path(tmp) / "v1"
        normalized = Path(tmp) / "graph" / model_path.name
        normalized.parent.mkdir()
        operators = prepare_shapes(
            model_path,
            normalized,
            options.get("validation_path") or calibration_path,
            options.get("samples", 3),
        )
        lower_onnx(normalized if operators else model_path, calibration_path, source, **options)
        if operators:
            # Retain both the user-supplied graph and the exact PTQ input in provenance.
            metadata = _read_json(source / "manifest.json")
            metadata["shape_alias_onnx_sha256"] = metadata["onnx_sha256"]
            metadata["onnx_sha256"] = _sha256(model_path)
            metadata["original_operators"] = operators
            _write_json(source / "manifest.json", metadata)
        return convert_package(source, output)
