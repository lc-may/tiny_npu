"""Stage integer algebra regressions with direct mathematical goldens.

Run python -B -m dv.npu.v2.algebra [v2_algebra] in the TinyNPU environment.
"""

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import random
import tempfile

from tools.tinynpu.v1.abi import A, B, BASE, C
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.graph.algebra import (
    compile_batch_matmul,
    compile_reduce_sum,
    compile_squared_difference,
)
from .suite import LIST, P1, bind, checked_name, packet


def quant(value, domain):
    scale, zero = domain
    code = int((value / Decimal(scale)).to_integral_value(rounding=ROUND_HALF_UP)) + zero
    return max(-128, min(127, code)) & 255


def operand(rows, depth, rng):
    # Poison every padding lane. Neither a real K reduction nor a channel
    # sum may include that byte, even if the activation zero point is nonzero.
    for row in range(rows):
        if row < 2:
            yield [-128 if row == 0 else 127] * depth
        elif row == 2:
            yield [-1, 0, 1, 2][:depth] + [0] * max(0, depth - 4)
        else:
            yield [rng.randint(-128, 127) for _ in range(depth)]


def packed(rows):
    return b"".join(bytes(v & 255 for v in row) + bytes([0xA5]) * (-len(row) % 4) for row in rows)


def products():
    rng = random.Random(55)
    src, dst = (1 / 16, -11), (1 / 8, 23)
    for name, batch, m, k, n in (
        ("batch_matmul_tail", 1, 7, 5, 7),
        ("batch_matmul_broadcast", 3, 9, 12, 8),
        ("batch_matmul_tile", 1, 25, 1280, 5),
    ):
        shape = (batch, m, k) if batch > 1 else (m, k)
        rows = list(operand(batch * m, k, rng))
        rhs = [[rng.randint(-9, 9) for _ in range(n)] for _ in range(k)]
        rhs[0][:2] = [-128, 127]
        scales = [2.0 ** (-2 - j) for j in range(n)]
        bias = [31 * j - 67 for j in range(n)]
        prog = compile_batch_matmul(shape, rhs, src, dst, weight_scales=scales, bias=bias)
        gold = bytearray()
        for row in rows:
            for j in range(n):
                acc = bias[j] + sum((x - src[1]) * rhs[i][j] for i, x in enumerate(row))
                gold.append(quant(acc * Decimal(src[0]) * Decimal(scales[j]), dst))
            gold.extend([dst[1] & 255] * (-n % 4))
        yield name, prog, packed(rows), None, bytes(gold)


def sums():
    rng = random.Random(32)
    for name, shape, src, dst in (
        ("sum_channel_tail", (3, 5, 7), (1 / 8, 37), (1 / 8, -51)),
        ("sum_channel_half_ties", (1, 7, 1), (1 / 16, 0), (1 / 8, 9)),
        ("sum_channel_max", (1, 6, 1280), (1 / 16, -5), (4, 0)),
    ):
        h, w, c = shape
        rows = list(operand(h * w, c, rng))
        if c == 1:
            rows[-2:] = [[-3], [3]]
        gold = bytearray()
        for row in rows:
            value = Decimal(src[0]) * (sum(row) - c * src[1])
            gold.extend([quant(value, dst)] + [dst[1] & 255] * 3)
        yield name, compile_reduce_sum(shape, src, dst), packed(rows), None, bytes(gold)


def differences():
    for name, shape, src, dst in (
        ("squared_difference_all_pairs", (128, 128, 4), (1 / 16, -19), (1 / 4, -125)),
        ("squared_difference_threshold", (1, 64, 8), (1, 37), (128, 1)),
    ):
        h, w, c = shape
        count = h * w * c
        left = bytes(i // 256 for i in range(count))
        right = bytes(i % 256 for i in range(count))
        # Evaluate the full signed difference, including +/-255, without
        # emulating a saturated intermediate or indexing the target LUT.
        gold = bytes(
            quant((Decimal(src[0]) * (x - y)) ** 2, dst)
            for x, y in zip(memoryview(left).cast("b"), memoryview(right).cast("b"))
        )
        yield name, compile_squared_difference(shape, src, src, dst), left, right, gold


def rejections():
    d = (1, 0)
    for fn in (
        lambda: compile_squared_difference((1, 1, 4), d, d, (128, 0)),
        lambda: compile_squared_difference((1, 1, 4), d, (1, -1), d),
        lambda: compile_squared_difference((1, 1, 4), d, (0.5, 0), d),
        lambda: compile_squared_difference((129, 128, 4), d, d, d),
        lambda: compile_squared_difference((1, 1, 3), d, d, d),
        lambda: compile_batch_matmul((1, 2), [[1]], d, d),
        lambda: compile_batch_matmul((1, 1), [[128]], d, d),
        lambda: compile_batch_matmul((1, 1), [[1]], d, d, weight_scales=[1, 2]),
        lambda: compile_batch_matmul((1, 1), [[1]], d, d, bias=[2**31 - 1]),
        lambda: compile_reduce_sum((1, 1, 1281), d, d),
        lambda: compile_reduce_sum((224, 224, 32), d, d),
    ):
        try:
            fn()
        except ValueError:
            continue
        raise ValueError(f"Missing rejection at line {fn.__code__.co_firstlineno}")


def prepare(folder):
    rejections()
    plan = dict(target=TARGET, abi=ABI_ID, cases=[])
    for name, program, image, rhs, gold in (*products(), *sums(), *differences()):
        stream, params = program
        item = dict(
            name=name,
            count=2 if rhs else 1,
            words=len(stream) // 4,
            cmd=packet(folder, name + ".cmd", LIST, stream),
            params=packet(folder, name + ".params", 0, params),
            image=packet(folder, name + ".rgbx", A - BASE, image),
            heads=[dict(address=B, bytes=len(gold), stride=0)],
        )
        if rhs:
            item["rhs"] = packet(folder, name + ".rhs", C - BASE, rhs)
        (folder / (name + ".gold")).write_bytes(gold)
        bind(folder, plan, item)
        plan["cases"].append(item)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Prepared {len(plan['cases'])} algebra cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", type=checked_name, default="v2_algebra")
    dst = P1 / parser.parse_args().suite
    if dst.exists() or not dst.name.startswith("v2_"):
        raise ValueError("Use a new v2_* suite directory")
    P1.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=P1) as tmp:
        staged = Path(tmp) / dst.name
        staged.mkdir()
        prepare(staged)
        staged.rename(dst)


if __name__ == "__main__":
    main()
