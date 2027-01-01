"""Check every output step of a statically unrolled TinyNPU INT8 LSTM."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from tools.tinynpu.v1.abi import A, B
from tools.tinynpu.v2.graph.lstm import compile_lstm
from .suite import BASE, LIST, P1, checked_name, decode, packet


def reference(data, weights, bias):
    def quant(v, zero=0):
        rounded = np.sign(v) * np.floor(np.abs(v) + 0.5)
        return np.clip(rounded + zero, -128, 127).astype(np.int64)

    def sigmoid(pre):
        return quant((np.tanh(pre / 32) + 1) * 128, -128) + 128

    h = c = np.zeros(len(bias) // 4, dtype=np.int64)
    seq = []
    for x in data:
        z = weights @ np.concatenate([x, h]) + bias
        i, f, g, o = np.split(quant(z / 1024), 4)
        previous = quant(sigmoid(f) * c / 256)
        increment = quant(sigmoid(i) * quant(128 * np.tanh(g / 16)) / 1024)
        c = quant(previous + increment)
        h = quant(sigmoid(o) * quant(128 * np.tanh(c / 32)) / 256)
        seq.append(h)
    return np.asarray(seq, dtype=np.int8)


def prepare(dst):
    rng = np.random.default_rng(554)
    plan = dict(target="tinynpu_v2", abi="0x544e0200", cases=[])
    for t, i, h in [(1, 4, 4), (2, 8, 4), (5, 12, 16), (8, 24, 8), (51, 4, 4), (60, 4, 4)]:
        data = rng.integers(-128, 128, size=(t, i), dtype=np.int8)
        weights = rng.integers(-52, 53, size=(4 * h, i + h))
        bias = rng.integers(-32768, 32768, size=4 * h)
        if t == 51:
            bias[h : 2 * h] = 180000
            bias[:h] = 130000
            bias[2 * h : 3 * h] = [150000, -150000, 0, 7000]
        program = compile_lstm(t, i, h, weights, bias)
        gold = reference(data, weights, bias).tobytes()
        name = f"lstm_{t}_{i}_{h}"
        (dst / (name + ".gold")).write_bytes(gold)
        plan["cases"].append(
            dict(
                name=name,
                count=len(decode(program.stream)) // 64,
                words=len(program.stream) // 4,
                cmd=packet(dst, name + ".cmd", LIST, program.stream),
                params=packet(dst, name + ".params", 0, program.params),
                image=packet(dst, name + ".image", A - BASE, data.tobytes()),
                heads=[dict(address=B, bytes=len(gold), stride=0)],
            )
        )
    (dst / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", type=checked_name, nargs="?", default="v2_lstm")
    out = P1 / p.parse_args().suite
    if out.exists() or not out.name.startswith("v2_"):
        raise ValueError("Choose an unused v2_* suite")
    P1.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=P1) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        prepare(stage)
        stage.rename(out)
