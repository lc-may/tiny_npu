"""Stage dynamic matrix and row Softmax tests for C, RTL and FPGA."""

import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import tempfile

import numpy as np

from tools.tinynpu.v1 import abi
from tools.tinynpu.v2.espdl import compiler, inputs, package, reader, reference
from tools.tinynpu.v2.espdl.attention import Attention, DYNAMIC, SOFTMAX_ROWS, q20
from tools.tinynpu.v2.isa import encode
from . import suite


class Block(Attention):
    def standalone(self, kind):
        src = self.src
        if kind == "qk":
            final = self.qk(self.piece(src, 0, 32), self.piece(src, 32, 32))
        elif kind == "av":
            final = self.av(self.piece(src, 0, 100), self.piece(src, 100, 64))
        elif kind == "attention":
            a, b = (self.head(src, i) for i in (0, 1))
            final = self.tmp()
            self.emit(abi.CONCAT, a, final, (1, 100, 128), rhs=b)
        else:
            raise ValueError(kind)
        self.heads = {final: dict(name=final)}
        addresses = self.allocate()
        cmd = encode(b"".join(s.pack(addresses, self.shapes) for s in self.steps))
        heads = [dict(name=final, address=addresses[final], bytes=prod(self.shapes[final]))]
        return compiler.Program(
            cmd, bytes(self.params), heads, self.steps, self.g.shapes[src], False, target=self.target
        )


def stage(folder, name, program, image, gold, result):
    def pkt(part, base, data):
        return suite.packet(folder, name + "." + part, base - abi.BASE, data)

    item = dict(
        name=name,
        count=len(program.steps),
        words=len(program.cmd) // 4,
        heads=[dict(address=h["address"], bytes=h["bytes"], stride=0) for h in program.heads],
        read_words=result.reads,
        write_words=result.writes,
        cmd=pkt("cmd", abi.LIST, program.cmd),
        image=pkt("image", abi.A, image),
        params=pkt("params", abi.BASE, program.params),
    )
    if program.params2:
        item["params2"] = pkt("params2", abi.PARAM2, program.params2)
    (folder / (name + ".gold")).write_bytes(gold)
    return item


def real_inputs(folder, root):
    for target in ("p4", "s3"):
        source = root / f"models/coco_detect/models/{target}/coco_detect_yolo11n_320_s8_v1.espdl"
        graph = reader.load(source)
        feed, meta = inputs.example(source, graph, root)
        # Walk the original PPQ graph including its packed MatMul operands.
        values = reference.run(graph, {graph.inputs[0]: feed}, "tiny_" + target)

        def tensor(index):
            return values[graph.nodes[index].outputs[0]]

        qkv = tensor(94).reshape(100, 256)
        qk = tensor(111)[0, 0]
        a = tensor(114)[0, 0]
        av = tensor(122)[0].transpose(0, 2, 1)
        for kind, data, expected in (
            ("qk", qkv[:, :64], qk),
            ("av", np.concatenate([a, qkv[:, 64:128]], axis=-1), av[0]),
            ("attention", qkv, av.transpose(1, 0, 2).reshape(100, 128)),
        ):
            name = target + "_" + kind
            data = data[None, None]
            g = reader.Graph(inputs=["src"], shapes={"src": data.shape})
            program = Block(g, target).standalone(kind)
            image = program.image(data)
            _, heads, result = package._replay(program, image)
            gold = expected.tobytes()
            if b"".join(heads) != gold:
                raise ValueError("NumPy comparison failed for " + name)
            case = stage(folder, name, program, image, gold, result)
            yield (
                case,
                dict(
                    source=str(source.relative_to(root)),
                    sha256=sha256(source.read_bytes()).hexdigest(),
                    image=meta,
                    qkv_index=94,
                    qkv_sha256=sha256(qkv.tobytes()).hexdigest(),
                    gold_sha256=sha256(gold).hexdigest(),
                ),
            )


def op(
    code,
    ci,
    co=None,
    rows=1,
    *,
    x=abi.A,
    y=abi.B,
    weights=abi.BASE,
    q=abi.BASE,
    marker=0,
    flags=0,
    zy=0,
    height=1,
):
    return abi.DESC_FIELDS.pack(
        abi.npu_header(code, flags=flags),
        x,
        0,
        y,
        weights,
        q,
        height,
        rows,
        ci,
        ci if co is None else co,
        height,
        rows,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        zy,
        -128,
        127,
        0,
        0,
        0,
        0,
        marker,
    )


def fixtures(folder):
    def add(name, commands, image=None, params=None, rhs=None, gold=None, reads=0, writes=0, status=2):
        stream = encode(b"".join(commands))
        item = dict(
            name=name,
            count=len(commands) if status == 2 else 0,
            words=len(stream) // 4,
            heads=[],
            read_words=reads,
            write_words=writes,
        )
        if status != 2:
            item.update(expected_status=status, expected_index=0)
        for k, addr, data in (
            ("cmd", abi.LIST, stream),
            ("params", abi.BASE, params),
            ("image", abi.A, image),
            ("rhs", abi.C, rhs),
        ):
            if data:
                item[k] = suite.packet(folder, name + "." + k, addr - abi.BASE, data)
                suite.check_upload(item[k])
        if gold:
            (folder / (name + ".gold")).write_bytes(gold)
            item["heads"].append(dict(address=abi.B, bytes=len(gold), stride=0))
        return item

    rng = np.random.default_rng(160209)
    for n, k, m, slot in ((4, 4, 1, 0), (12, 28, 5, 3), (256, 256, 1, 9), (64, 128, 132, 2)):
        name = f"p2_matmul_{m}_{k}_{n}"
        w = rng.integers(-128, 128, (k, n), dtype=np.int8)
        a = rng.integers(-128, 128, (m, k), dtype=np.int8)
        # Include signed half ties after accumulation.
        w[:, 0:2] = 0
        w[:2, 0] = [-64, -64]
        w[:2, 1] = [64, 64]
        a[0, :2] = [-128, -128]
        packed = w.reshape(k, n // 4, 4).transpose(1, 0, 2).tobytes()
        matrix = abi.SCRATCH + slot * abi.SCRATCH_BYTES
        # The UART accepts the second operand in C. Place its packed bytes
        # in scratch using a unit-range CLIP before starting the product.
        height = 2 if n == 256 else 1
        copy = op(abi.CLIP, k, rows=n // height, height=height, x=abi.C, y=matrix)
        desc = op(abi.PW, k, n, m, weights=matrix, marker=DYNAMIC)
        shifts = np.arange(n) % 6 + 10
        shifts[:2] = 15
        params = np.zeros((n, 3), dtype="<i4")
        params[:, 1] = 1
        params[:, 2] = shifts
        expected = reference._scale(a.astype(np.int64) @ w, -shifts, "tiny")
        tiles = (m + 4 * (4096 // k) - 1) // (4 * (4096 // k))
        reads = n * k // 4 + m * k // 4 + tiles * (k + 12) * (n // 4)
        yield add(
            name,
            [copy, desc],
            a.tobytes(),
            params.tobytes(),
            packed,
            expected.tobytes(),
            reads,
            n * k // 4 + m * n // 4,
        )

    lut = q20()
    peaked = np.zeros_like(lut)
    peaked[0] = 2**32 - 1
    ties = np.zeros_like(lut)
    ties[0] = 255
    ties[1] = 1
    cases = [
        ("equal", np.zeros((1, 4), np.int8), lut),
        ("saturated", np.array([[-128, 127, -128, -128], [0, 0, -128, -128]], np.int8), peaked),
        ("zero", np.zeros((3, 8), np.int8), np.zeros_like(lut)),
        ("tie", np.array([[2, 1, 0, -1], [1, 2, -1, 0]], np.int8), ties),
        ("max_channels", np.zeros((1, 1280), np.int8), lut),
        ("max_rows", rng.integers(-128, 128, (224, 4), dtype=np.int8), lut),
        ("mixed", rng.integers(-128, 128, (17, 100), dtype=np.int8), lut),
    ]
    for label, x, table in cases:
        h, c = x.shape
        q = table.astype(np.int64).clip(max=1 << 20)
        gold = []
        for row in x.tolist():
            weights = [int(q[max(row) - v]) for v in row]
            total = sum(weights)
            gold.extend(min(127, (256 * w + total) // (2 * total)) if total else 0 for w in weights)
        count = h * c // 4
        yield add(
            "p2_rows_" + label,
            [op(abi.SOFTMAX, c, rows=h, marker=SOFTMAX_ROWS)],
            x.tobytes(),
            table.tobytes(),
            gold=bytes(gold),
            reads=256 + count * 3,
            writes=count,
        )
    # Keep legacy Q0.8, a padded final lane and a single row.
    yield add(
        "p2_legacy_tail",
        [op(abi.SOFTMAX, 3, zy=-128)],
        bytes(4),
        lut.tobytes(),
        gold=bytes((213, 213, 213, 128)),
        reads=259,
        writes=1,
    )
    for title, desc, status in (
        ("alias_x", op(abi.PW, 4, x=abi.SCRATCH, weights=abi.SCRATCH, marker=DYNAMIC), 0x404),
        ("alias_y", op(abi.PW, 4, y=abi.SCRATCH, weights=abi.SCRATCH, marker=DYNAMIC), 0x404),
        ("weight_shift", op(abi.PW, 4, weights=abi.SCRATCH + 4, marker=DYNAMIC), 0x404),
        ("weight_misaligned", op(abi.PW, 4, weights=abi.SCRATCH + 1, marker=DYNAMIC), 0x304),
        ("over_slot", op(abi.PW, 260, 256, weights=abi.SCRATCH, marker=DYNAMIC), 0x404),
        ("bank2_q", op(abi.PW, 4, weights=abi.SCRATCH, q=abi.PARAM2, marker=DYNAMIC), 0x404),
        ("flags", op(abi.PW, 4, weights=abi.SCRATCH, flags=abi.F_RELU, marker=DYNAMIC), 0x404),
        ("missing_tag", op(abi.PW, 4, weights=abi.SCRATCH), 0x404),
        ("table_span", op(abi.SOFTMAX, 4, weights=abi.A - 256, q=abi.A - 256, marker=SOFTMAX_ROWS), 0x404),
        ("row_length", op(abi.SOFTMAX, 7, marker=SOFTMAX_ROWS), 0x404),
        ("row_height", op(abi.SOFTMAX, 4, height=2, marker=SOFTMAX_ROWS), 0x404),
        ("row_zy", op(abi.SOFTMAX, 4, zy=-128, marker=SOFTMAX_ROWS), 0x404),
        ("bad_row_marker", op(abi.SOFTMAX, 4, marker=SOFTMAX_ROWS + 1), 0x404),
    ):
        yield add("p2_invalid_" + title, [desc], status=status)


def build(folder, root):
    cases = []
    metadata = {}
    for case, info in real_inputs(folder, root):
        cases.append(case)
        metadata[case["name"]] = info
    cases.extend(fixtures(folder))
    plan = dict(target="tinynpu_v2", abi="0x544e0200", cases=cases)
    for case in cases:
        for part in suite.KEYS:
            if part in case:
                suite.check_upload(case[part])
        suite.bind(folder, plan, case)
    for key, value in (("plan", plan), ("metadata", metadata)):
        (folder / (key + ".json")).write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=suite.checked_name, nargs="?", default="v2_attention")
    parser.add_argument("--root", type=Path, default=suite.ROOT / "work/espdl/upstream")
    args = parser.parse_args()
    dest = suite.P1 / args.suite
    if dest.exists() or not dest.name.startswith("v2_"):
        raise ValueError("Use a fresh v2_* suite")
    suite.P1.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=suite.P1) as tmp:
        folder = Path(tmp) / dest.name
        folder.mkdir()
        build(folder, args.root)
        folder.rename(dest)


if __name__ == "__main__":
    main()
