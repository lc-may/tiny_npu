"""Cross-check the Python descriptor encoder with the C11 TinyNPU model.

Run with python -B -m tools.tinynpu.isa_selftest. This checks descriptor
legality and physical byte spans. Operator arithmetic is covered separately
by the ONNX and NumPy tests.
"""

import ctypes
import subprocess
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from . import abi
from .backend import compile_ir
from .encoding import constant_record, pack_descriptor
from .memory import place_constants, slot_capacities
from .optimizations.tensor_views import optimize_views
from .validation import validate_step


def _tensor(size, channels, *, scale=1 / 16, zero=0):
    return dict(shape=[1, channels, size, size], scale=scale, zero=zero)


def _case(op, *, flags=0, mode=0, size=4, channels=4):
    """A square, single-command IR fixture. X and Y are Q4.4 unless overridden."""
    h = out = size
    ci = co = channels
    weights = qparams = table = rhs = window = None
    pads = scales = (0, 0, 0, 0)
    if op in (abi.CONV3, abi.DW, abi.DENSE3, abi.IM2COL3):
        pads = (1,) * 4
    elif op in (abi.DW5, abi.MAX5):
        pads = (2,) * 4

    if op == abi.SOFTMAX:
        h = out = 1
        ci = co = 5
        table = np.full(256, 1 << 20, dtype="<u4").tobytes()
    elif op == abi.FC:
        h = out = 1
        co = 5  # Exercise OC4 tail padding.
    elif op == abi.CONV3:
        ci = 3
    elif op in (abi.UP2, abi.BILINEAR2):
        out *= 2
    elif op in (abi.MAXPOOL, abi.AVGPOOL):
        out -= 1
        scales = (0x0202, 0, 0, 0)
    elif op == abi.GAP:
        out = 1
    elif op == abi.IM2COL3:
        co *= 9
    elif op == abi.LUT:
        table = bytes(range(256))
    elif op == abi.SLICE:
        ci += 4
        scales = (4, 0, 0, 0)
    elif op == abi.CONCAT:
        rhs = _tensor(h, 4)
        co += 4
    elif op == abi.MUL:
        rhs = _tensor(1, ci)
        scales = (1, 2, 1, 0)
    elif op == abi.EW:
        pads = (mode, 0, 0, 0)
        rhs = _tensor(h, ci)
        for axis, bit in ((2, 8), (3, 16), (1, 32)):  # D9 mask in H, W, C order.
            if mode & bit:
                rhs["shape"][axis] = 1
        scales = (1, 0, int((mode & 7) in (0, 1)), 0)
    if flags & abi.F_ADD or op == abi.ADD:
        rhs = _tensor(out, co)
        scales = (1, 0, 1, 0)
    if op in abi.WEIGHTED:
        taps = {abi.PW: ci, abi.CONV3: 27, abi.FC: ci, abi.DENSE3: ci * 9, abi.DW: 9, abi.DW5: 25}[op]
        if flags & abi.F_WINDOW:
            window = dict(kh=1, kw=3, sx=1, dy=1, dx=1)
            pads = (0, 0, 1, 1)
            taps = 3 * (ci if op == abi.DENSE3 else 1)
        weights = np.ones((co, taps), dtype=np.int8)
        qparams = np.tile([1, 1, 3], (co, 1))

    y = _tensor(out, co, scale=1 / 256, zero=-128) if op == abi.SOFTMAX else _tensor(out, co)
    tensors = dict(x=_tensor(h, ci), y=y)
    if rhs:
        tensors["rhs"] = rhs
    step = dict(
        code=op,
        flags=flags,
        x="x",
        y="y",
        rhs="rhs" if rhs else None,
        hin=h,
        win=h,
        cin=ci,
        cout=co,
        hout=out,
        wout=out,
        stride=1,
        pads=pads,
        scales=scales,
        clip=(-9, 12),
        zx=0,
        zm=-1 if op == abi.CLIP else 0,  # Unused by standalone CLIP.
        zr=0,
        zy=y["zero"],
        weights=weights,
        qparams=qparams,
        table=table,
    )
    if window:
        step["window"] = window
    return step, tensors


class DescriptorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).with_name("tn_model.c").resolve()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        library = Path(tmp.name) / "model.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-shared",
                "-fPIC",
                "-O2",
                "-iquote",
                source.parents[3] / "sdk/include",
                source,
                "-o",
                library,
            ],
            check=True,
        )
        # tn_model_layout first runs tn_model_check, then fills tn_model_sizes.
        cls.layout = ctypes.CDLL(str(library)).tn_model_layout
        cls.layout.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)]
        cls.layout.restype = ctypes.c_int

    def _sizes(self, command):
        self.assertEqual(len(command), 64)
        sizes = (ctypes.c_uint32 * 5)()
        self.assertEqual(self.layout(command, sizes), 0)
        return tuple(sizes)

    def _check(self, op, **options):
        with self.subTest(op=abi.OP_NAMES[op], **options):
            step, tensors = _case(op, **options)
            validate_step(step, tensors)
            # Give a standalone binary descriptor a second live input in C.
            record = constant_record(step, abi.hwc(tensors["x"])[2])
            _, _, pointers = place_constants([step], [record])
            addresses = (abi.A, abi.C if step["rhs"] else 0, abi.B)
            command = pack_descriptor(step, addresses, pointers[0])
            spans = tuple(abi.tensor_bytes(tensors[t]) if t in tensors else 0 for t in ("x", "rhs", "y"))
            self.assertEqual(self._sizes(command), (*spans, *map(len, record)))

    def test_all_opcodes(self):
        for op in range(1, len(abi.OP_NAMES)):
            self._check(op)

    def test_convolution_fusions(self):
        for op in abi.CONVOLUTIONS:
            for add, clip, silu in product((0, abi.F_ADD), (0, abi.F_RELU), (0, abi.F_SILU)):
                flags = add | clip | silu
                self._check(op, flags=flags)
                if op in (abi.DENSE3, abi.DW):
                    self._check(op, flags=flags | abi.F_WINDOW)

    def test_ew_modes_and_broadcast(self):
        for mask, mode in product(range(8), abi.EW_MODES.values()):
            self._check(abi.EW, flags=abi.F_RELU | abi.F_SILU, mode=(mask << 3) | mode, channels=36)

    def test_resize_and_hybrid_limits(self):
        for op in (abi.UP2, abi.BILINEAR2):
            self._check(op, size=224)
            with self.assertRaisesRegex(ValueError, "65535"):
                validate_step(*_case(op, size=224), hybrid=True)
        for op, flags in ((abi.DW, abi.F_WINDOW), (abi.EW, 0)):
            with self.assertRaisesRegex(ValueError, "TNHY"):
                validate_step(*_case(op, flags=flags), hybrid=True)

    def test_slice_view(self):
        cut, tensors = _case(abi.SLICE)
        pw, _ = _case(abi.PW)
        tensors["mid"] = tensors["y"]
        steps = [dict(cut, y="mid"), dict(pw, x="mid")]
        _, package = optimize_views(steps, compile_ir(steps, tensors, "x", ["y"]))
        cmd, src, *_ = abi.DESC.unpack(package["commands"])
        self.assertTrue(cmd & abi.F_VIEW)
        self.assertEqual(src, abi.A + 4)
        self.assertEqual(self._sizes(package["commands"])[:3], (4 * 4 * 8, 0, 4 * 4 * 4))

    def test_second_parameter_bank(self):
        # Four 900x900 PW layers fit below A. The fifth must move as a whole.
        pw, tensors = _case(abi.PW, size=1, channels=900)
        steps = [dict(pw, x=str(i), y=str(i + 1)) for i in range(5)]
        package = compile_ir(steps, {str(i): tensors["x"] for i in range(6)}, "0", ["5"])
        self.assertEqual(len(package["params2"]), 900 * (900 + 12))
        self.assertEqual(slot_capacities(True)[abi.C], 128 * 1024)
        for i in range(5):
            self._sizes(package["commands"][i * 64 : (i + 1) * 64])


if __name__ == "__main__":
    unittest.main(verbosity=2)
