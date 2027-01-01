"""Generate exhaustive INT8 LUT checks with independent decimal references.

Run python3 -B -m dv.npu.v2.activations [v2_activations] from the repository root.
"""

import argparse
from decimal import Decimal, ROUND_HALF_UP, localcontext
import json
from pathlib import Path
from statistics import NormalDist
import tempfile

from tools.tinynpu.v1.abi import A, B, BASE
from tools.tinynpu.v2.codegen import ABI_ID, TARGET
from tools.tinynpu.v2.graph.activations import KINDS, compile_activation
from .suite import LIST, P1, bind, checked_name, packet


def reference(kind, value, slope):
    if kind == "ELU":
        return value if value >= 0 else Decimal(slope) * (value.exp() - 1)
    if kind == "PRELU":
        return max(value, 0) + Decimal(slope) * min(value, 0)
    if kind == "GELU":
        return value * Decimal(NormalDist().cdf(float(value)))
    if kind == "EXP":
        return value.exp()
    if kind == "LOG":
        return value.ln()
    if kind == "RSQRT":
        return 1 / value.sqrt()
    if kind == "QUANTIZE":
        return value
    raise ValueError(kind)


def gold(kind, data, src, dst, slopes):
    """Evaluate the formula on each real input, without reading the compiler table."""
    sx, zx = src
    sy, zy = dst
    out = bytearray()
    with localcontext() as ctx:
        ctx.prec = 48
        for i, code in enumerate(memoryview(data).cast("b")):
            x = Decimal(sx) * (code - zx)
            if not x and kind in ("LOG", "RSQRT"):
                q = -128 if kind == "LOG" else 127
            else:
                slope = slopes[i % 16] if isinstance(slopes, tuple) else slopes
                real = reference(kind, x, slope)
                q = int((real / Decimal(sy)).to_integral_value(rounding=ROUND_HALF_UP)) + zy
            out.append(max(-128, min(127, q)) & 255)
    return bytes(out)


def vectors():
    for kind in KINDS:
        restricted = kind in ("LOG", "RSQRT")
        src = (1 / 16, -128 if restricted else 0)
        alpha = {"PRELU": 0.125, "ELU": 1.0}.get(kind)
        yield kind, "base", src, (1 / 16, 0), alpha
        src = (1 / 8, -128 if restricted else 31)
        alpha = {"PRELU": 1.5, "ELU": 1.75}.get(kind)
        yield kind, "asymmetric", src, (1 / 32, -81), alpha
    yield "QUANTIZE", "half_ties", (1 / 16, -13), (1 / 8, 9), None
    yield "PRELU", "channels", (1 / 16, 17), (1 / 16, 5), tuple(i / 8 for i in range(16))


def check_rejections():
    valid = dict(kind="ELU", shape=(1, 1, 4), input_domain=(1, 0), output_domain=(1, 0))
    for invalid in (
        dict(kind="LOG"),
        dict(kind="RSQRT"),
        dict(kind="PRELU"),
        dict(kind="PRELU", alpha=[1] * 16),
        dict(kind="PRELU", shape=(1, 1, 16), alpha=[1] * 4),
        dict(alpha=float("inf")),
        dict(input_domain=(0, 0)),
        dict(output_domain=(1, -129)),
        dict(shape=(1, 1, 3)),
        dict(shape=(224, 224, 32)),
        dict(y=A),
        dict(table=A - 252),
    ):
        try:
            compile_activation(**{**valid, **invalid})
        except ValueError:
            continue
        raise ValueError(f"Unexpectedly accepted {invalid}")


def prepare(folder):
    check_rejections()
    plan = dict(target=TARGET, abi=ABI_ID, cases=[])
    for kind, variant, src, dst, alpha in vectors():
        name = f"{kind.lower()}_{variant}"
        multi = isinstance(alpha, tuple)
        shape = (16, 16, 16) if multi else (8, 8, 4)
        stream, params = compile_activation(kind, shape, src, dst, alpha=alpha)
        # A different permutation for every table exercises all 256 indices.
        lanes = 16 if multi else 1
        data = bytes((i * 73 + c * 29 + 91) % 256 for i in range(256) for c in range(lanes))
        expected = gold(kind, data, src, dst, alpha)
        actual = bytes(params[(i % lanes) * 256 + code] for i, code in enumerate(data))
        if actual != expected:
            pos = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
            raise ValueError(
                f"{name} mismatch at {pos}: input {data[pos]}, got {actual[pos]}, expected {expected[pos]}"
            )
        (folder / (name + ".gold")).write_bytes(expected)
        case = dict(
            name=name,
            count=1,
            words=len(stream) // 4,
            cmd=packet(folder, name + ".cmd", LIST, stream),
            params=packet(folder, name + ".params", 0, params),
            image=packet(folder, name + ".rgbx", A - BASE, data),
            heads=[dict(address=B, bytes=len(expected), stride=0)],
            read_words=(len(params) + len(data)) // 4,
            write_words=len(data) // 4,
            activation=dict(kind=kind, shape=shape, src=src, dst=dst, alpha=alpha),
        )
        bind(folder, plan, case)
        plan["cases"].append(case)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"PASS {len(plan['cases'])} activation cases across {len(KINDS)} functions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", type=checked_name, default="v2_activations")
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
