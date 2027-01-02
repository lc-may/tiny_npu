"""Isolated C/Python stream checks: python -B -m tools.tinynpu.v2.isa.selftest"""

import ctypes as ct
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

from ...v1.abi import (
    A,
    B,
    BASE,
    C,
    CLIP,
    CONV3,
    DENSE3,
    DESC,
    DESC_FIELDS,
    DW,
    DW5,
    FC,
    F_ADD,
    F_RELU,
    LIST,
    MAXPOOL,
    PW,
    SCRATCH,
    SDRAM_SIZE,
    UP2,
    npu_header,
)
from . import END, LAUNCH, MAX_LAUNCHES, MAX_WORDS, SET24, SET32, decode, disassemble, encode


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


class Model(ct.Structure):
    _fields_ = [("sdram", ct.c_void_p), ("bytes", ct.c_size_t)]


class Result(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in ("status", "index", "read_words", "write_words")]


# CLIP, 1x1x4, zero points 0, clip to [-3,5].
CLIP_DESC = DESC.pack(npu_header(CLIP), A, 0, B, 0, 0, 0x10001, 0x40004, 0x10001, 0, 0, 0x05FD, 0, 0, 0, 0)
CLIP_LAUNCH = LAUNCH | 0x10005


class StreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(__file__).resolve().parents[4]
        library = Path(temp.name) / "tn2.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-iquote",
                "sdk/include",
                "-iquote",
                "tools/tinynpu/v1",
                "tools/tinynpu/v1/tn_model.c",
                "tools/tinynpu/v2/cmodel/tn2_model.c",
                "-o",
                str(library),
            ],
            cwd=root,
            check=True,
        )
        cls.lib = ct.CDLL(str(library))
        cls.lib.tn2_decode.argtypes = [
            ct.c_void_p,
            ct.c_uint32,
            ct.c_void_p,
            ct.c_uint32,
            ct.POINTER(ct.c_uint32),
        ]
        cls.lib.tn2_model_run.argtypes = [
            ct.POINTER(Model),
            ct.c_uint32,
            ct.c_uint32,
            ct.POINTER(Result),
            ct.c_void_p,
            ct.c_void_p,
        ]
        cls.lib.tn_model_step.argtypes = [ct.POINTER(Model), ct.c_void_p, ct.POINTER(Result)]

    def c_decode(self, stream, capacity=MAX_LAUNCHES):
        size = ct.c_uint32(12345)
        output = ct.create_string_buffer(capacity * DESC.size)
        error = self.lib.tn2_decode(stream, len(stream) // 4, output, capacity, ct.byref(size))
        self.assertLessEqual(size.value, capacity)
        return error, output.raw[: size.value * DESC.size]

    def test_wire_encoding(self):
        stream = encode(CLIP_DESC * 2)
        self.assertEqual(
            stream,
            words(
                0x81390000,
                0x834D0000,
                0x86010001,
                0x87040004,
                0x88010001,
                0x8B0005FD,
                CLIP_LAUNCH,
                CLIP_LAUNCH,
                END,
            ),
        )
        self.assertEqual(self.c_decode(stream, 1), (1, CLIP_DESC))
        self.assertIn("LAUNCH 1 CLIP", disassemble(stream))
        # A full-width value may itself look like an instruction.
        stream = words(0x91000000, END, CLIP_LAUNCH, 0x91000000, 0, CLIP_LAUNCH, 0x8FFFFFFF, END)
        data = decode(stream)
        self.assertEqual(DESC.unpack_from(data)[1], END)
        self.assertEqual(DESC.unpack_from(data, DESC.size)[1], 0)
        self.assertEqual(encode(data), stream[:-8] + words(END))
        self.assertEqual(self.c_decode(stream), (0, data))

    def test_all_opcode_fields(self):
        # Fuzz opaque payloads at the codec boundary, without executing them.
        rng = random.Random(2026)
        data = b"".join(
            DESC.pack(npu_header(op), *(rng.getrandbits(32) for _ in range(15))) for op in range(1, 23)
        )
        stream = encode(data)
        self.assertEqual(decode(stream), data)
        self.assertEqual(self.c_decode(stream), (0, data))
        with self.assertRaises(ValueError):
            encode(data * 40)  # Fits the launch count but exceeds the stream window.

    def test_malformed_streams(self):
        for bad in (b"", b"x", CLIP_DESC[:-1], bytes(64), bytes(64) + CLIP_DESC):
            with self.assertRaises(ValueError):
                encode(bad)
        with self.assertRaises(ValueError):
            decode(b"abc")
        for suffix in (
            (),
            (END, END),
            (END, 0),
            (END | 1,),
            (SET24, END),
            (SET32, 0, END),
            (0x91000000,),
            (0x91000001, 0, END),
            (0x01010005, END),
            (LAUNCH, END),
            (LAUNCH | 23, END),
            (CLIP_LAUNCH | 0x2000, END),
        ):
            stream = encode(CLIP_DESC)[:-4] + words(*suffix)
            with self.subTest(suffix=suffix):
                with self.assertRaises(ValueError):
                    decode(stream)
                self.assertEqual(self.c_decode(stream), (2, CLIP_DESC))
        for stream in (b"", words(END), words(0x81FFFFFF, END)):
            with self.assertRaises(ValueError):
                decode(stream)
            self.assertEqual(self.c_decode(stream), (2 if stream else 1, b""))

    def test_limits(self):
        full = CLIP_DESC * MAX_LAUNCHES
        stream = encode(full)
        self.assertEqual(self.c_decode(stream), (0, full))
        self.assertEqual(decode(stream), full)
        extra = stream[:-4] + words(CLIP_LAUNCH, END)
        self.assertEqual(self.c_decode(extra), (2, full))
        with self.assertRaises(ValueError):
            decode(extra)
        with self.assertRaises(ValueError):
            encode(full + CLIP_DESC)
        full_stream = words(0x81390000) * (MAX_WORDS - len(stream) // 4) + stream
        self.assertEqual(self.c_decode(full_stream), (0, full))
        self.assertEqual(decode(full_stream), full)
        self.assertEqual(self.c_decode(full_stream + words(END)), (1, b""))
        with self.assertRaises(ValueError):
            decode(full_stream + words(END))

    def test_execution(self):
        ram = ct.create_string_buffer(SDRAM_SIZE)
        model = Model(ct.addressof(ram), SDRAM_SIZE)
        ram[A - BASE : A - BASE + 4] = bytes([128, 255, 1, 127])
        result = Result()

        def run(stream, status, index, address=LIST):
            ram[LIST - BASE : LIST - BASE + len(stream)] = stream
            rc = self.lib.tn2_model_run(
                ct.byref(model), address, len(stream) // 4, ct.byref(result), None, None
            )
            self.assertEqual((rc, result.status, result.index), (status >> 8, status, index))
            self.assertEqual(ram[LIST - BASE : LIST - BASE + len(stream)], stream)

        stream = encode(CLIP_DESC)
        run(stream[:-4], 0x204, 1)
        self.assertEqual(ram[B - BASE : B - BASE + 4], bytes([253, 255, 1, 5]))
        self.assertEqual((result.read_words, result.write_words), (1, 1))
        run(stream + words(CLIP_LAUNCH, END), 0x204, 1)
        run(encode(CLIP_DESC * 2), 2, 1)
        self.assertEqual((result.read_words, result.write_words), (2, 2))
        run(words(CLIP_LAUNCH, END), 0x304, 0)  # no inherited state
        run(stream[:-4] + words(0x86000000, CLIP_LAUNCH, END), 0x404, 1)
        run(stream, 0x104, 0, LIST + 4)
        run(stream, 0x104, 0, SCRATCH)
        run(b"", 0x104, 0)

    def test_pointwise_groups(self):
        ram = ct.create_string_buffer(SDRAM_SIZE)
        model = Model(ct.addressof(ram), SDRAM_SIZE)
        rng = random.Random(7)
        # First pixel centers to [1, 0, ...]. The first OC4 exercises signed
        # half ties and both directions of bias overflow. zm differs from zy.
        q0 = [(0, 1, 1), (0, 1, 1), (2**31 - 1, 2**31 - 1, 0), (-(2**31), 2**31 - 1, 31)]
        for h, w, ci, co, tile, flags, bad in (
            (1, 1, 4, 4, 4096, 0, None),
            (65, 65, 4, 8, 4096, F_RELU, None),  # loaded counter limit
            (13, 210, 12, 12, 1364, 0, None),  # floor(1024 / 3) pixels per bank
            (3, 11, 1024, 8, 16, 0, None),
            (1, 27, 1280, 12, 12, F_RELU, None),
            (1, 27, 1280, 12, 12, 0, (0, 1, 64)),
            (1, 27, 1280, 12, 12, 0, (0, 2**31, 0)),
        ):
            with self.subTest(h=h, w=w, ci=ci, co=co, bad=bad):
                pixels = h * w
                q = q0 + [(13 * i, i + 1, 10 + i % 5) for i in range(co - 4)]
                if bad:
                    q[7] = bad  # No writes to this or later groups on error.
                params = b"".join(struct.pack("<iII", *record) for record in q)
                ram[: ci * co] = bytes([1, 255, 1, 255]) + rng.randbytes(ci * co - 4)
                ram[ci * co : ci * co + len(params)] = params
                x, y, size = A - BASE, B - BASE, pixels * co
                ram[x : x + ci] = bytes([0]) + bytes([255]) * (ci - 1)
                ram[x + ci : x + pixels * ci] = rng.randbytes((pixels - 1) * ci)
                addresses = A, 0, B, BASE, BASE + ci * co
                shape = h, w, ci, co, h, w
                zeros_and_clip = -1, -3, 0, 17, -21, 39
                desc = DESC_FIELDS.pack(
                    npu_header(PW, flags=flags), *addresses, *shape, *([0] * 4), *zeros_and_clip, *([0] * 5)
                )
                stream = encode(desc)
                ram[LIST - BASE : LIST - BASE + len(stream)] = stream
                reference, actual = Result(), Result()
                sentinel = bytes([0xA5]) * (size + 4)
                ram[y : y + size + 4] = sentinel
                rc = self.lib.tn_model_step(ct.byref(model), desc, ct.byref(reference))
                gold = ram[y : y + size + 4]
                ram[y : y + size + 4] = sentinel
                err = self.lib.tn2_model_run(
                    ct.byref(model), LIST, len(stream) // 4, ct.byref(actual), None, None
                )
                self.assertEqual((rc, err), (4, 4) if bad else (0, 0))
                self.assertEqual((actual.status, actual.index), (reference.status, reference.index))
                # On an invalid second OC4 group, v1 already wrote the first
                # group for 24 pixels. The compact bank holds only 12.
                if bad:
                    self.assertEqual(reference.write_words, 24)
                    gold = gold[: tile * co] + sentinel[tile * co :]
                self.assertEqual(ram[y : y + size + 4], gold)
                self.assertEqual(gold[:4], bytes([254, 252, 235, 39] if flags else [254, 252, 128, 127]))
                tiles = (pixels + tile - 1) // tile
                groups = 2 if bad else tiles * (co // 4)
                reads = (tile if bad else pixels) * ci // 4 + groups * (ci + 12)
                self.assertEqual(actual.read_words, reads)
                self.assertEqual(actual.write_words, tile if bad else size // 4)
                self.assertEqual(ram[LIST - BASE : LIST - BASE + len(stream)], stream)

    def run_descriptor(self, ram, desc, expected=0):
        stream = encode(desc)
        ram[LIST - BASE : LIST - BASE + len(stream)] = stream
        model = Model(ct.addressof(ram), SDRAM_SIZE)
        result = Result()
        error = self.lib.tn2_model_run(ct.byref(model), LIST, len(stream) // 4, ct.byref(result), None, None)
        self.assertEqual((error, result.status, result.index), (expected, 2 if not expected else 0x404, 0))
        return result

    def test_channel_rounding(self):
        ram = ct.create_string_buffer(SDRAM_SIZE)
        ram[A - BASE : A - BASE + 4] = bytes([1, 1, 1, 1])
        model = Model(ct.addressof(ram), SDRAM_SIZE)
        # A one-pixel image with a single nonzero tap in each lane.
        # Signed half ties in the high multiply round toward +infinity,
        # whereas ties after the second division round away from zero.
        for op, kernel, flags in (
            (PW, 1, 0),
            (PW, 1, F_ADD),
            (FC, 1, 0),
            (CONV3, 3, 0),
            (DENSE3, 3, 0),
            (DW, 3, 0),
            (DW5, 5, 0),
        ):
            ci = 3 if op == CONV3 else 4
            depth = 1 if op in (DW, DW5) else ci
            weights = bytearray(kernel * kernel * depth * 4)
            tap = (kernel * kernel // 2) * depth * 4
            weights[tap : tap + 4] = bytes([1, 255, 1, 255])
            off = len(weights)
            ram[:off] = bytes(weights)
            addresses = A, C if flags else 0, B, BASE, BASE + off
            shape = 1, 1, ci, 4, 1, 1
            quant = 0, 0, 0, 0, -128, 127, 0, 1, 0, 1, 0
            d = DESC_FIELDS.pack(
                npu_header(op, flags=flags), *addresses, *shape, *([kernel // 2] * 4), *quant
            )
            # Same +/-1 input, same multiplier, two different rounding modes.
            # Legacy: +/-1/2 -> +/-1. Q31: +/-1/2 -> +1, 0.
            ram[off : off + 48] = b"".join(words(0, 1 << 30, s) for s in (31, 31, 32, 32))
            self.run_descriptor(ram, d)
            self.assertEqual(ram[B - BASE : B - BASE + 4], bytes([1, 255, 1, 0]))
            for shift in range(32):
                with self.subTest(op=op, flags=flags, shift=shift):
                    q = [
                        (0, 1 << 30, 32),
                        (-1, 1 << 30, 32 + shift),
                        ((1 << 31) - 1, (1 << 31) - 1, 32 + shift),
                        (-(1 << 31), (1 << 31) - 1, 32 + shift),
                    ]
                    ram[off : off + 48] = b"".join(struct.pack("<iII", *r) for r in q)
                    expected = []
                    for dot, (bias, mul, s) in zip((1, -1, 1, -1), q):
                        acc = ct.c_int32(dot + bias).value
                        high = (acc * mul + (1 << 30)) // (1 << 31)
                        divisor = 1 << (s & 31)
                        v = (abs(high) + divisor // 2) // divisor
                        expected.append(max(-128, min(127, -v if high < 0 else v)) & 255)
                    if not shift:
                        self.assertEqual(self.lib.tn_model_step(ct.byref(model), d, ct.byref(Result())), 4)
                    self.run_descriptor(ram, d)
                    self.assertEqual(ram[B - BASE : B - BASE + 4], bytes(expected))
            # Bit 6 is reserved even on the general (non-PW) path.
            ram[off + 44 : off + 48] = words(64)
            self.assertEqual(self.run_descriptor(ram, d, 4).write_words, 0)
            if flags:
                # Q31 applies to channel parameters only, never residual scales.
                ram[off + 44 : off + 48] = words(32)
                invalid = d[:52] + words(32) + d[56:]
                self.assertEqual(self.run_descriptor(ram, invalid, 4).read_words, 0)

    def test_compact_dma_boundaries(self):
        ram = ct.create_string_buffer(SDRAM_SIZE)
        # One row, 7 pixels. A 3x3 SAME kernel touches 19 valid input positions.
        for ci, co, reads in (
            (224, 8, 19 * 56 + 2 * (12 + 9 * 224)),
            (224, 4, 19 * 56 + 12 + 9 * 224),
            (228, 8, 2 * (19 * 57 + 12 + 2 * 9 * 228)),
        ):
            shape = 1, 7, ci, co, 1, 7
            fields = *([1] * 4), *([0] * 4), -128, 127, *([0] * 5)
            desc = DESC_FIELDS.pack(npu_header(DENSE3), A, 0, B, BASE, BASE + 9 * ci * co, *shape, *fields)
            self.assertEqual(self.run_descriptor(ram, desc).read_words, reads)
        # A+B uses scalar VALID max pooling on both sides of the previous
        # 1024-word cache boundary. Every window now reads all nine taps.
        for width, reads in ((16, 7 * 9 * 64), (17, 8 * 9 * 64)):
            shape = 3, width, 256, 256, 1, (width - 1) // 2
            fields = *([0] * 8), -128, 127, 0, 0x303, 0, 0, 0
            desc = DESC_FIELDS.pack(npu_header(MAXPOOL, 2), A, 0, B, 0, 0, *shape, *fields)
            self.assertEqual(self.run_descriptor(ram, desc).read_words, reads)
        # Nearest neighbour now reads one source word for every output word.
        fields = *([0] * 8), -128, 127, 0, 0, 0, 0, 0
        desc = DESC_FIELDS.pack(npu_header(UP2), A, 0, B, 0, 0, 3, 5, 8, 8, 6, 10, *fields)
        out = self.run_descriptor(ram, desc)
        self.assertEqual((out.read_words, out.write_words), (120, 120))


if __name__ == "__main__":
    unittest.main()
