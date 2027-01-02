"""Reproduce the TFLite coverage table from a local checkout or LFS cache.

Run from the repository root using the TFLite conversion environment:
python -B -m evaluation.npu.v2.stm32_tflite MODEL_ZOO --ids 2 42 85 102
"""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.tinynpu.v2.tflite import package


TABLE = Path(__file__).parent / "reports" / "stm32_modelzoo.csv"


def sample(spec, seed):
    rng = np.random.default_rng(seed)
    dtype = np.dtype(spec["dtype"])
    if dtype == np.float32:
        return rng.uniform(-1, 1, spec["shape"]).astype(dtype)
    limits = np.iinfo(dtype)
    return rng.integers(limits.min, limits.max + 1, size=spec["shape"], dtype=dtype)


def check_samples(source, data, graph, root, *, core=False):
    m, g, nodes = graph
    key = g.Inputs(0)
    if core:
        program, _, _ = package.segments.select(m, g, nodes, False, True)
        key = program.image
    spec = package._spec(g, key)
    folder = root / ("core" if core else "model")
    path = root / "x.npy"
    np.save(path, sample(spec, 5532))
    info = package.compile_file(source, folder, path, staged=not core, npu_io=core, max_error=0)
    meta = info["tflite"]
    package.infer(folder)
    for seed in (5533, 5534, 5535):
        x = sample(spec, seed)
        actual = package.infer(folder, x)
        if core:
            cut = meta["omitted_io"]
            if not cut or meta["region"]:
                raise ValueError("Expected an independent quantized package")
            outputs = [v["id"] for v in meta["outputs"]]
            ref = package.segments.cpu(data, g, cut["start"], cut["end"], {key: x}, outputs)
            diff = package._metrics(ref, actual)
        else:
            diff = package._compare(data, x, actual)
        if any(v["different"] for v in diff.values()):
            raise ValueError(f"Mismatch at seed {seed}: {diff}")
    return info


def verify(models, row):
    source = models / row["上游路径"]
    if not source.is_file():
        source = models / (row["Git_blob"] + ".tflite")
    data = source.read_bytes()
    if sha256(data).hexdigest() != row["LFS_SHA256"]:
        raise ValueError(f"Expected the pinned model bytes at {source}. Check the LFS download.")
    graph = package._read(data)
    with TemporaryDirectory(prefix="tn2-st-") as tmp:
        info = check_samples(source, data, graph, Path(tmp))
        meta = info["tflite"]
        region = meta["region"]
        if not region:
            mode = "原接口整图 NPU"
        elif meta["reason"]:
            mode = "NPU + PC 内部分段"
        else:
            mode = "仅接口需 CPU"
            check_samples(source, data, graph, Path(tmp), core=True)
        host = len(region["host_before"]) + len(region["host_after"]) if region else 0
        return mode, len(graph[2]) - host, info["command_count"], info["command_words"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--ids", type=int, nargs="+", help="One-based TFLite path numbers")
    args = parser.parse_args()
    with TABLE.open(encoding="utf-8-sig", newline="") as f:
        rows = {int(r["TFLite序号"]): r for r in csv.DictReader(f) if r["格式"] == "TFLite"}
    ids = sorted(set(args.ids or rows))
    if set(ids) - rows.keys():
        parser.error("Unknown TFLite path number")
    verified = {}
    counts = Counter()
    failures = 0
    for i in ids:
        row = rows[i]
        key = row["LFS_SHA256"]
        expected = (row["结论"], int(row["下放节点数"]), int(row["LAUNCH"]), int(row["命令字"]))
        try:
            if key not in verified:
                verified[key] = verify(args.models, row)
            actual = verified[key]
            if actual != expected:
                raise ValueError(f"Coverage changed from {expected} to {actual}")
        except Exception as exc:
            failures += 1
            print(f"{i:03} FAIL {row['文件名']} {exc}", flush=True)
        else:
            counts[actual[0]] += 1
            print(f"{i:03} PASS {row['文件名']} {actual[0]} {actual[2]} LAUNCH", flush=True)
    print(dict(counts), f"{len(verified)} distinct files, {failures} failures")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
