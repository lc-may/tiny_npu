"""Generate matched P6/P7 board cases and check C outputs, including ped035.

From the repo root run python -B -m dv.p7_view. Use --no-ped without the
P5 detector assets. The ONNX micrographs use fixed, compatible Q4.4 domains
to isolate the effect of descriptors from the effect of calibration.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N

from dv.p5_ped import SOURCE
from dv.tn_model_vectors import A, B, BASE, C, LIST, PARAM2, desc, packet
from tools.tinynpu.backend import compile_ir
from tools.tinynpu.frontend import load_model, shapes
from tools.tinynpu.lower import lower
from tools.tinynpu.abi import F_VIEW
from tools.tinynpu.optimizations.tensor_views import optimize_commands, optimize_views
from tools.tinynpu.reference import build_reference

OUT = Path("work/p7/view")
RUNNER = OUT / "reference_runner"


def graph(name):
    nodes, init = [], []
    rng = np.random.default_rng(777)

    def value(key, c=16):
        return H.make_tensor_value_info(key, T.FLOAT, (1, c, 16, 16))

    def const(a):
        key = "w" + str(len(init))
        init.append(N.from_array(np.asarray(a), key))
        return key

    def op(kind, *inputs, **kw):
        key = "t" + str(len(nodes))
        nodes.append(H.make_node(kind, inputs, [key], **kw))
        return key

    def conv(x, k=1, co=16, dw=False):
        weights = rng.normal(0, .05, (co, 1 if dw else 16, k, k)).astype("f")
        return op("Conv", x, const(weights), group=16 if dw else 1, pads=[k//2]*4)

    extra = []
    co = 16
    if name in ("dw_concat", "dense_concat", "tap_concat"):
        left = conv("x", 3, dw=name != "dense_concat")
        right = conv("x", 3, dw=True)
        y = op("Concat", left, right, axis=1)
        co = 32
        if name == "tap_concat":
            extra.append(value(left))
    elif name == "pw_slice_dw":
        x = conv("x", co=32)
        y = conv(op("Slice", x, const([4]), const([20]), const([1])), 3, dw=True)
    elif name == "split_dw_concat":
        nodes.append(H.make_node("Split", [conv("x", co=32)], ["lo", "hi"], axis=1))
        y = op("Concat", conv("hi", 3, dw=True), conv("lo", 3, dw=True), axis=1)
        co = 32
    elif name == "pw_silu":
        x = conv("x")
        y = op("Mul", x, op("Sigmoid", x))
    elif name == "pw_lut_lut":
        y = op("Tanh", op("HardSwish", conv("x")))
    else:
        raise ValueError(name)
    model = H.make_model(H.make_graph(nodes, name, [value("x")], extra+[value(y, co)], init),
                         opset_imports=[H.make_opsetid("", 17)], ir_version=10)
    file = OUT / (name+".onnx")
    onnx.checker.check_model(model)
    onnx.save(model, file)
    model = load_model(file)
    ranges = {key: (-8., 127./16) for key in shapes(model)}
    args = lower(model, ranges)
    return args[0], compile_ir(*args)


def evaluate(name, cmd, params, image, heads):
    def upload(ext, raw, address):
        file = name+".cmd"+ext
        (OUT/file).write_bytes(raw)
        return packet(OUT, file, address-BASE)

    row = dict(name=name, count=len(cmd)//64, heads=heads, cmd=upload("", cmd, LIST),
               params=upload(".params", params, BASE), image=upload(".rgbx", image, A))
    trace = OUT / (name+".reference.tensors")
    run = subprocess.run([RUNNER, OUT/row["cmd"]["file"], OUT/row["params"]["file"], "-",
                          OUT/row["image"]["file"], trace], capture_output=True,
                         env=dict(os.environ, TN_MODEL_STATS="1"), check=True)
    status, index, reads, writes = map(int, run.stderr.split())
    assert status == 2 and index+1 == row["count"]
    row.update(read_words=reads, write_words=writes)
    gold = b"".join(run.stdout[h["address"]-BASE:h["address"]-BASE+h["bytes"]] for h in heads)
    (OUT/(name+".gold")).write_bytes(gold)
    print(name, row["count"], "commands,", 4*(reads+writes), "DMA bytes")
    return row, gold


def micrographs():
    image = np.random.default_rng(88).integers(-128, 128, 16**3, dtype="i1").tobytes()
    for name, reduced in (("dw_concat", 1), ("dense_concat", 1), ("pw_slice_dw", 1),
                          ("split_dw_concat", 3), ("pw_silu", 1), ("pw_lut_lut", 1),
                          ("tap_concat", 0)):
        steps, base = graph(name)
        plan, opt = optimize_views(steps, base)
        assert opt["outputs"] == base["outputs"] and len(plan)+reduced == len(steps), name
        assert len(opt["commands"]) == 64*len(plan)
        if name == "tap_concat":
            assert base["commands"] == opt["commands"]  # extra graph output must survive
            continue
        if name == "pw_silu":
            # One table entry differs. Sample-only validation could miss it.
            blob = bytearray(base["params"])
            blob[-1] ^= 1
            assert not optimize_views(steps, dict(base, params=bytes(blob)))[1]["view_optimizations"]
        heads = [dict(address=h["address"], bytes=h["bytes"], stride=1) for h in base["outputs"]]
        baseline, gold = evaluate(name+"__base", base["commands"], base["params"], image, heads)
        optimized, actual = evaluate(name+"__p7", opt["commands"], opt["params"], image, heads)
        assert gold == actual and baseline["write_words"] > optimized["write_words"]
        # Compare each surviving logical tensor even when its parent trace
        # still contains unwritten bytes or data from a previous assignment.
        data = (OUT/(name+"__base.reference.tensors")).read_bytes()
        start, ref = 0, {}
        for entry in base["schedule"]:
            ref[entry["output"]] = data[start:start+entry["bytes"]]
            start += entry["bytes"]
        assert start == len(data)
        data = (OUT/(name+"__p7.reference.tensors")).read_bytes()
        start = 0
        for entry, d in zip(opt["schedule"], struct.iter_unpack("<16I", opt["commands"]), strict=True):
            pitch = d[13] if d[0] & F_VIEW else d[7] >> 16
            size = (d[8] & 65535) * (d[8] >> 16) * pitch
            raw = np.frombuffer(data[start:start+size], np.uint8).reshape(-1, pitch)
            off = entry.get("view_offset", 0)
            assert raw[:, off:off+(d[7] >> 16)].tobytes() == ref[entry["output"]]
            start += size
        assert start == len(data)
        yield baseline
        yield optimized


def detector():
    base = SOURCE.read_bytes()
    params = SOURCE.with_suffix(".cmd.params").read_bytes()
    cases = json.loads((SOURCE.parent/"plan.json").read_text())["cases"]
    heads = next(c for c in cases if c["name"] == "ped035")["heads"]
    p5 = Path("work/p5/ped/ped_p5.cmd").read_bytes()
    p7, new_params = optimize_commands(base, params, [h["address"] for h in heads])
    assert len(p7) == len(p5) == 95*64 and new_params == params
    assert params == Path("work/p5/ped/ped_p5.cmd.params").read_bytes()
    for sample in ("synthetic", "FudanPed00001", "FudanPed00006", "PennPed00002"):
        original = SOURCE.with_suffix(".cmd.rgbx") if sample == "synthetic" else Path("work/ped")/(sample+".rgbx")
        image = original.read_bytes()
        name = "ped035__"+sample
        baseline, gold = evaluate(name+"__base", base, params, image, heads)
        if sample == "synthetic":
            assert gold == SOURCE.with_suffix(".gold").read_bytes()
        yield baseline
        for label, program in (("p5", p5), ("p7", p7)):
            row, actual = evaluate(name+"__"+label, program, params, image, heads)
            assert actual == gold
            yield row


def guard_cases():
    """Exercise shared tables, pinning, FC tail lanes and second-bank addresses."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)

        def execute(cmd, params, bank2, image, addr, size):
            for key, data in (("cmd", cmd), ("params", params), ("bank2", bank2), ("x", image)):
                (root/key).write_bytes(data)
            result = subprocess.run([RUNNER.resolve(), "cmd", "params", "bank2", "x", "trace"],
                                    check=True, cwd=root, capture_output=True)
            start = addr-BASE
            return result.stdout[start:start+size]

        # Two tables in the first bank can be collapsed. FC records in the
        # second bank retain their absolute addresses and all packed tail lanes.
        first = desc(18, 1, 1, 4, 4, weights=BASE, qparams=BASE)
        second = desc(18, 1, 1, 4, 4, x=B, y=C, weights=BASE+256, qparams=BASE+256)
        fc = desc(7, 1, 1, 4, 5, x=C, y=B, weights=PARAM2, qparams=PARAM2+32)
        table = bytes(reversed(range(256)))
        params = table + table
        bank2 = bytes(range(32)) + struct.pack("<iII", 11, 1, 5)*8
        x = bytes([128, 0, 7, 127])
        for op in (5, 13, 18):
            address = BASE+512 if op == 18 else 0
            activation = bytearray(desc(op, 1, 1, 8, 8, x=B, y=C, weights=address, qparams=address))
            struct.pack_into("<bb", activation, 44, 1, 64)
            data = params + (table if op == 18 else b"")
            before = first + second + fc + activation
            after, blob = optimize_commands(before, data, [C], params2=bank2)
            assert len(after) == 3*64 and len(blob) == len(data)-256
            assert struct.unpack_from("<II", after, 64+16) == (PARAM2, PARAM2+32)
            gold = execute(before, data, bank2, x, C, 8)
            assert gold == execute(after, blob, bank2, x, C, 8)
            assert gold[5:] == bytes([{5: 1, 13: 0, 18: 255}[op]])*3
        # A graph output keeps the corresponding table alive. Turning the
        # destination into the same physical slot as the input must also fail.
        for cmd, heads in ((first+second, [B, C]),
                           (first+desc(18, 1, 1, 4, 4, x=B, y=A, weights=BASE+256,
                                       qparams=BASE+256), [A])):
            assert optimize_commands(cmd, params, heads) == (cmd, params)
        # Exercise all 256 unsigned indices in all 16 channels, and both
        # directions of shared/per-channel composition.
        raw = np.repeat(np.arange(256, dtype="u1"), 16).tobytes()
        for left, right in ((0, 0), (16, 0), (0, 16), (16, 16)):
            offset = BASE + 256 * (left or 1)
            lut1 = desc(18, 16, 16, 16, 16, weights=BASE, qparams=BASE, scales=(left, 0, 0, 0))
            lut2 = desc(18, 16, 16, 16, 16, x=B, y=C, weights=offset, qparams=offset,
                        scales=(right, 0, 0, 0))
            data = np.random.default_rng(203).bytes(offset-BASE+256*(right or 1))
            after, blob = optimize_commands(lut1+lut2, data, [C])
            assert len(after) == 64 and len(blob) == 256 * max(1, left, right)
            gold = execute(lut1+lut2, data, b"", raw, C, 4096)
            assert gold == execute(after, blob, b"", raw, C, 4096)
    print("PASS P7 FC tails, bank 2, output pins, alias rejection and all LUT entries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-ped", action="store_true")
    parser.add_argument("--check-rtl", action="store_true",
                        help="Also verify existing TN_DUMP_TENSORS=1 traces and DMA counters")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this test")
    OUT.mkdir(parents=True, exist_ok=True)
    build_reference(RUNNER, "cc")
    guard_cases()
    rows = list(micrographs())
    if not args.no_ped:
        rows.extend(detector())
    if args.check_rtl:
        for case in rows:
            stem = case["name"]
            count, size, _, reads, writes = map(int, (OUT/(stem+".cmd.stats")).read_text().split())
            trace = (OUT/(stem+".cmd.tensors")).read_bytes()
            assert trace == (OUT/(stem+".reference.tensors")).read_bytes(), stem
            assert (count, size, reads, writes) == (
                case["count"], len(trace), case["read_words"], case["write_words"]), stem
        print(f"PASS {len(rows)} RTL traces and DMA counts")
    (OUT/"plan.json").write_text(json.dumps(dict(target="p2_p6", cases=rows), indent=2)+"\n")
    print(f"PASS {len(rows)} C reference cases")


if __name__ == "__main__":
    main()
