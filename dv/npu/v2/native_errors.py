"""Build and C-check work/p1/v2_ab_invalid with python3 -B -m dv.npu.v2.native_errors."""

import json
import tempfile
from pathlib import Path

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.isa import decode, encode

from . import compact, suite

SUITE = "v2_ab_invalid"
Q22 = {8: 0x5351, 9: 0x5353, 11: 0x5355}
MOVE, DOT = 0x5357, 0x5359
END = abi.BASE + abi.SDRAM_SIZE


def descriptor(
    mode=DOT,
    *,
    rows=1,
    channels=4,
    x=abi.A,
    y=abi.B,
    weight=abi.BASE,
    rhs=1,
    flags=0,
    stride=1,
    control=0,
    d12=0,
    outer=0,
    inner=0,
):
    # Encode malformed operands directly, bypassing the compiler's shape checks.
    hw = (rows << 16) | 1
    return abi.DESC.pack(
        abi.npu_header(abi.SOFTMAX, stride, flags),
        x,
        rhs,
        y,
        weight,
        weight,
        hw,
        channels * 0x10001,
        hw,
        0,
        control,
        0,
        d12,
        outer,
        inner,
        mode,
    )


def protected(address, *, destination=False):
    # Use legal slot bases and all 19 offset bits. Only the issued word is illegal.
    high, low = divmod((address - abi.C) // 4, 1 << 16)
    if destination:
        return descriptor(MOVE, y=abi.C, rhs=low << 16, control=high << 8)
    return descriptor(MOVE, x=abi.C, rhs=low, control=high << 4)


HEADER = {
    "dot_relu_flag": descriptor(flags=abi.F_RELU),
    "dot_add_flag": descriptor(flags=abi.F_ADD),
    "dot_stride": descriptor(stride=2),
}
ADDRESS = {
    "dot_x_outside": descriptor(x=END),
    "dot_weight_unaligned": descriptor(weight=abi.BASE + 2),
}
EXEC = {
    "move_src_list": protected(abi.LIST),
    "move_dst_list_last": protected(abi.SCRATCH - 4, destination=True),
    "move_src_end": protected(END),
    "move_dst_end": protected(END, destination=True),
    # Issue one legal word, then step below A or backwards into the command list.
    "move_src_negative": descriptor(MOVE, rhs=0, channels=8, inner=0x0001FFFF),
    "move_dst_negative": descriptor(MOVE, rhs=0, rows=2, y=abi.SCRATCH, outer=0xFFFF0001),
    "move_reserved": descriptor(MOVE, rhs=0, d12=1),
    **{f"q22_{bits}_channels": descriptor(mode, channels=404) for bits, mode in Q22.items()},
    "q22_zero_point": descriptor(Q22[8], control=1 << 24),
    "q22_reserved": descriptor(Q22[9], outer=1),
    "dot_k_zero": descriptor(rhs=0),
    "dot_shift_lo": descriptor(rhs=1 | (48 << 12)),
    "dot_shift_hi": descriptor(rhs=1 | (48 << 18)),
    "dot_reserved_26": descriptor(rhs=1 | (1 << 26)),
    "dot_reserved_31": descriptor(rhs=1 | (1 << 31)),
    "dot_zero_point": descriptor(control=1),
    "dot_x_slot": descriptor(x=abi.C),
    "dot_y_slot": descriptor(y=abi.C),
    "dot_weight_span": descriptor(weight=abi.A - 16384 + 4),
    "dot_channels": descriptor(channels=8),
    "dot_rows": descriptor(rows=225),
}
REJECTIONS = {
    name: (status, 0)
    for status, group in ((0x204, HEADER), (0x304, ADDRESS), (0x404, EXEC))
    for name in group
}
# A rejected destination has already consumed its source read.
PARTIAL_DMA = {
    "move_dst_list_last": (1, 0),
    "move_dst_end": (1, 0),
    "move_src_negative": (1, 1),
    "move_dst_negative": (2, 1),
}


def fixtures(folder):
    for name, desc in {**HEADER, **ADDRESS, **EXEC}.items():
        stream = encode(desc)
        if decode(stream) != desc:
            raise ValueError(f"{name}: invalid stream round trip")
        status, index = REJECTIONS[name]
        reads, writes = PARTIAL_DMA.get(name, (0, 0))
        case = {
            "name": name,
            "count": 0,
            "words": len(stream) // 4,
            "heads": [],
            "read_words": reads,
            "write_words": writes,
            "expected_status": status,
            "expected_index": index,
            "cmd": suite.packet(folder, name + ".cmd", suite.LIST, stream),
        }
        if reads:
            image = bytes.fromhex("12345678 9abcdef0")[: 4 * reads]
            case["image"] = suite.packet(folder, name + ".image", abi.A - abi.BASE, image)
            if writes:
                # Check the first word on the UART even though the command did not retire.
                case["heads"] = [{"address": abi.DESC.unpack(desc)[3], "bytes": 4, "stride": 0}]
                (folder / (name + ".gold")).write_bytes(image[:4])
        yield case


def main():
    dest = suite.P1 / SUITE
    if dest.exists():
        raise ValueError(f"Use a fresh suite directory: {dest}")
    suite.P1.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=suite.P1) as tmp:
        folder = Path(tmp) / SUITE
        folder.mkdir()
        plan = {"target": "tinynpu_v2", "abi": "0x544e0200", "cases": list(fixtures(folder))}
        for case in plan["cases"]:
            suite.bind(folder, plan, case)
        path = folder / "plan.json"
        path.write_text(json.dumps(plan, indent=2) + "\n")
        # remeasure checks status/index, writes and output bytes. Reject any
        # change it makes to the independently predicted read counts.
        compact.remeasure(folder)
        if json.loads(path.read_text()) != plan:
            raise ValueError("Unexpected DMA reads before rejection")
        folder.rename(dest)


if __name__ == "__main__":
    main()
