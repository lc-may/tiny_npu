"""Host-assisted ESP-DL packages and replay of physical v2 output tensors."""

import json
import tempfile
import zlib
from hashlib import sha256
from pathlib import Path

import numpy as np

from ...v1 import abi
from . import compiler, package, reader, segments


def feeds(source, g, example_root=None, input_path=None):
    if len(g.inputs) != 1 or g.dtypes[g.inputs[0]] not in ("int8", "int16"):
        raise compiler.Unsupported("Expected a single quantized input, streaming float models are deferred")
    (k,) = g.inputs
    if input_path is not None:
        if example_root is not None or input_path.suffix.lower() != ".npy":
            raise ValueError("Supply one .npy file or an examples tree")
        x = np.load(input_path, allow_pickle=False)
        if g.shapes[k][0] == 1 and x.shape == g.shapes[k][1:]:
            x = x[None]
        return {k: x}
    if example_root is None:
        return {k: np.zeros(g.shapes[k], g.dtypes[k])}
    if source.stem.startswith("sv_tdnn"):
        from . import audio

        return audio.example(g, example_root)
    if source.stem.startswith("ltdetr"):
        from . import ltdetr

        return ltdetr.example(g, example_root)
    from . import samples

    return samples.example(source, g, example_root)


def digest(values):
    return {k: sha256(x.tobytes()).hexdigest() for k, x in values.items()}


class Packets:
    """Record each launch group or replay its measured output on identical inputs."""

    def __init__(self, folder, board=None):
        self.folder = folder
        self.board = board
        self.cases = []

    def __call__(self, p, image):
        key = f"{self.prefix}_s{len(self.cases):04d}"

        def save(suffix, data):
            path = self.folder / (key + "." + suffix)
            if self.board is None:
                path.write_bytes(data)
            elif path.read_bytes() != data:
                raise ValueError(f"{key} changed {suffix}")
            return path.name

        def packet(suffix, addr, data):
            return {
                "file": save(suffix, data),
                "offset": addr - abi.BASE,
                "length": len(data),
                "crc": zlib.crc32(data),
            }

        _, (raw,), result = package._replay(p, image)
        (h,) = p.heads
        case = {
            "name": key,
            "count": len(p.steps),
            "words": len(p.cmd) // 4,
            "read_words": result.reads,
            "write_words": result.writes,
            "heads": [{"address": h["address"], "bytes": h["bytes"], "stride": 1}],
            "cmd": packet("cmd", abi.LIST, p.cmd),
            "image": packet("image", abi.A, image),
        }
        for part, addr, data in (("params", abi.BASE, p.params), ("params2", abi.PARAM2, p.params2)):
            if data:
                case[part] = packet(part, addr, data)
        save("gold", raw)
        self.cases.append(case)
        if self.board is not None:
            actual = (self.board / (key + "-npu.raw")).read_bytes()
            if actual != raw:
                raise ValueError(f"{key} FPGA output differs from C")
            return actual
        return raw

    def finish(self):
        plan = {"target": "tinynpu_v2", "abi": "0x544e0200", "cases": self.cases}
        path = self.folder / "plan.json"
        if self.board is None:
            path.write_text(json.dumps(plan, indent=2) + "\n")
        elif plan != json.loads(path.read_text()):
            raise ValueError("Board plan changed")


def run_model(source, target, inputs, g, run, policy, *, prefix="sample", budget=segments.UART_BYTES):
    run.prefix = prefix
    start = len(run.cases)
    outputs, nodes = segments.execute(g, inputs, target, run, policy=policy, budget=budget, check=True)
    info = {
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "target": target,
        "policy": policy,
        "budget": budget,
        "first": start,
        "count": len(run.cases) - start,
        "inputs": digest(inputs),
        "outputs": digest(outputs),
        "nodes": nodes,
    }
    return info, outputs


def compile_file(
    source,
    folder,
    target=None,
    input_path=None,
    example_root=None,
    policy="compute",
    budget=segments.UART_BYTES,
):
    """Keep existing single-program packages whenever possible."""
    folder = package.codegen._output_path(folder)
    target = target or ("s3" if source.parent.name.lower() in ("s3", "esp32s3") else "p4")
    g = reader.load(source)
    try:
        compiler.lower(g, target)
    except compiler.Unsupported:
        pass
    else:
        return package.compile_file(source, folder, target, input_path, example_root)
    inputs = feeds(source, g, example_root, input_path)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="tn2-stage-") as tmp:
        stage = Path(tmp)
        recorder = Packets(stage)
        info, outputs = run_model(source, target, inputs, g, recorder, policy, budget=budget)
        recorder.finish()
        (stage / "model.espdl").write_bytes(source.read_bytes())
        np.save(stage / "input.npy", inputs[g.inputs[0]], allow_pickle=False)
        np.savez(stage / "outputs.npz", **outputs)
        info.update(
            format="tinynpu_v2_staged",
            version=1,
            artifact_sha256={p.name: package.codegen._sha256(p) for p in sorted(stage.iterdir())},
        )
        (stage / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        stage.rename(package.codegen._output_path(folder))
    return info


def inspect_staged(folder):
    info = json.loads((folder / "manifest.json").read_text())
    if info.get("format") != "tinynpu_v2_staged" or info.get("version") != 1:
        raise ValueError("Unknown staged package version")
    artifacts = info["artifact_sha256"]
    if not {"input.npy", "outputs.npz", "model.espdl", "plan.json"} <= artifacts.keys():
        raise ValueError("Missing required staged artifacts")
    for name, digest_hex in info["artifact_sha256"].items():
        path = folder / name
        if path.parent != folder or path.is_symlink() or package.codegen._sha256(path) != digest_hex:
            raise ValueError(f"Invalid artifact {name}")
    if info["source_sha256"] != package.codegen._sha256(folder / "model.espdl"):
        raise ValueError("Model mismatch")
    plan = json.loads((folder / "plan.json").read_text())
    if (plan["target"], plan["abi"], len(plan["cases"])) != ("tinynpu_v2", "0x544e0200", info["count"]):
        raise ValueError("Invalid v2 plan")
    expected = {"input.npy", "outputs.npz", "model.espdl", "plan.json"}
    for i, c in enumerate(plan["cases"]):
        key_name = f"sample_s{i:04d}"
        if c["name"] != key_name or len(c["heads"]) != 1 or c["cmd"]["length"] != 4 * c["words"]:
            raise ValueError("Invalid staged command group")
        expected.add(key_name + ".gold")
        for key in ("cmd", "image", "params", "params2"):
            if key not in c and key.startswith("params"):
                continue
            part = c[key]
            file = part["file"]
            if file != key_name + "." + key or file not in artifacts:
                raise ValueError("Unbound packet")
            expected.add(file)
            data = (folder / file).read_bytes()
            if zlib.crc32(data) != part["crc"] or len(data) != part["length"]:
                raise ValueError(f"Invalid packet {file}")
    if expected != artifacts.keys():
        raise ValueError("Inconsistent staged artifact inventory")
    with np.load(folder / "outputs.npz", allow_pickle=False) as outputs:
        if digest(outputs) != info["outputs"]:
            raise ValueError("Graph output hash mismatch")
    (name,) = info["inputs"]
    if digest({name: np.load(folder / "input.npy", allow_pickle=False)}) != info["inputs"]:
        raise ValueError("Graph input hash mismatch")
    return info


def infer(folder, x=None, run=segments.c_run, *, check=False):
    """Run the saved graph with an optional new quantized input and device callback."""
    info = inspect_staged(folder)
    g = reader.load(folder / "model.espdl")
    if x is None:
        x = np.load(folder / "input.npy", allow_pickle=False)
    outputs, nodes = segments.execute(
        g, {g.inputs[0]: x}, info["target"], run, policy=info["policy"], budget=info["budget"], check=check
    )
    if nodes != info["nodes"]:
        raise ValueError("Execution schedule differs from the package")
    if digest({g.inputs[0]: x}) == info["inputs"] and digest(outputs) != info["outputs"]:
        raise ValueError("Saved input produced different outputs")
    return outputs
