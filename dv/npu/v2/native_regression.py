"""Build work/p1/v2_ab_compat with python -B -m dv.npu.v2.native_regression.

Use the independent P7 fixtures from work/p1/{tn_model_p7,p7_ew} plus
the Q20 Softmax reference vectors. Replay on C before running
bash dv/npu/v2/run.sh v2_ab_compat and the normal UART loader.
"""

import json
import tempfile
from pathlib import Path

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.espdl.attention import SOFTMAX_ROWS
from tools.tinynpu.v2.isa import decode, encode

from . import attention, compact, suite


def archived(folder, source, labels):
    """Convert P7 cases, resolving the shared LUT for elementwise graphs."""
    src = suite.P1 / source
    plan = json.loads((src / "plan.json").read_text())
    records = {}
    resident = {}
    for case in plan["cases"]:
        if source == "p7_ew" and "params" in case:
            resident["params"] = case["params"]
        records[case["name"]] = {**resident, **case}
    for name in labels.split():
        record = records[name]
        cmd = suite.contents(src, record["cmd"])
        stream = encode(cmd)
        if decode(stream) != cmd or len(cmd) != record["count"] * abi.DESC.size:
            raise ValueError(f"{name}: stream round trip")
        item = {k: record[k] for k in ("name", "count", "heads", "read_words", "write_words")}
        item["words"] = len(stream) // 4
        for key in suite.KEYS:
            if key in record:
                part = record[key]
                data = stream if key == "cmd" else suite.contents(src, part)
                item[key] = suite.packet(folder, name + "." + key, part["offset"], data)
        (folder / (name + ".gold")).write_bytes((src / (name + ".gold")).read_bytes())
        yield item


def vectors(folder):
    yield from archived(
        folder,
        "tn_model_p7",
        """conv_rgb pw_add pw_bank2 dw3 fc_tail dense_small dw5 add_sat relu gap
        concat slice max5 im2col silu lut lut16 mul0 mul1 mul2
        up2 p3_up_1_4 maxpool avgpool
        p2_max3_3_3_4 p2_max3_9_10_12 p2_max3_6_7_44 p2_max3_16_16_16
        p2_avg2_3_3_4 p2_avg2_9_10_12 p2_avg2_6_7_44 p2_avg2_16_16_16
        p2_bilinear_1_1_4 p2_bilinear_1_5_8 p2_bilinear_7_1_4 p2_bilinear_3_5_12
        p2_bilinear_8_10_44 p2_equivalence softmax softmax_zero softmax_cap""",
    )
    yield from archived(folder, "p7_ew", "ew_add_1 ew_max_0 ew_min_2 ew_sub_1_left ew_mul_4")
    # Do not publish discarded large matrices or negative cases in the UART suite.
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        for case in attention.fixtures(src):
            name = case["name"]
            if not name.startswith(("p2_rows_", "p2_legacy_tail", "p2_matmul_1_4_4")):
                continue
            for key in suite.KEYS:
                if key in case:
                    part = case[key]
                    (folder / part["file"]).write_bytes(suite.contents(src, part))
            (folder / (name + ".gold")).write_bytes((src / (name + ".gold")).read_bytes())
            yield case


def window_reads(d):
    """BILINEAR2 caches the input. The route path reads each in-bounds tap."""
    op, stride = d[0] & 255, d[0] >> 16 & 255
    h, w, ci, _, oh, ow, top, _, left, _ = d[6:16]
    if op == abi.BILINEAR2:
        return h * w * ci // 4
    if op == abi.UP2:
        return oh * ow * ci // 4
    if op in (abi.MAXPOOL, abi.AVGPOOL):

        def taps(size, output, pad, kernel):
            return sum(0 <= i * stride + k - pad < size for i in range(output) for k in range(kernel))

        kh, kw = divmod(d[-4], 256)
        return taps(h, oh, top, kh) * taps(w, ow, left, kw) * (ci // 4)
    if op == abi.SOFTMAX:
        return 256 + 3 * w * (abi.align4(ci) // 4)
    return None


def check(folder, plan):
    ops, softmax = set(), set()
    total = 0
    for case in plan["cases"]:
        cmd = decode(suite.contents(folder, case["cmd"]))
        reads = []
        for d in abi.DESC_FIELDS.iter_unpack(cmd):
            op = d[0] & 255
            ops.add(op)
            if op == abi.SOFTMAX:
                softmax.add(d[-1])
            reads.append(window_reads(d))
        if None not in reads and sum(reads) != case["read_words"]:
            raise ValueError(f"{case['name']}: expected {sum(reads)} read words")
        total += sum(case[k]["length"] for k in suite.KEYS if k in case)
        total += sum(head["bytes"] for head in case["heads"])
        suite.bind(folder, plan, case)
    if ops != set(range(1, abi.EW + 1)) or softmax != {0, SOFTMAX_ROWS}:
        raise ValueError(f"Incomplete opcode or Softmax coverage: {ops}, {softmax}")
    if total > 200_000:
        raise ValueError(f"UART payload too large: {total}")
    print(f"PASS {folder.name}: {len(ops)} opcodes, {total} bytes upload + readback")


def main():
    folder = suite.P1 / "v2_ab_compat"
    folder.mkdir(parents=True, exist_ok=True)
    plan = {"target": "tinynpu_v2", "abi": "0x544e0200", "cases": list(vectors(folder))}
    path = folder / "plan.json"
    path.write_text(json.dumps(plan, indent=2) + "\n")
    # Validate original golden bytes and writes, then check the new read counts.
    compact.remeasure(folder)
    check(folder, json.loads(path.read_text()))


if __name__ == "__main__":
    main()
