"""Compile and replay v2 command streams in the host C model."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

from ...v1 import abi


class _Model(ct.Structure):
    _fields_ = [("sdram", ct.c_void_p), ("bytes", ct.c_size_t)]


class _Result(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in ("status", "index", "reads", "writes")]


_TRACE = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_void_p, ct.c_size_t)


@lru_cache(maxsize=1)
def _runner():
    """Compile once per process. Keep generated host code out of model packages."""
    root = Path(__file__).resolve().parents[4]
    with tempfile.TemporaryDirectory(prefix="tn2-reference-") as build:
        library = Path(build) / "tn2.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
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
        run = ct.CDLL(str(library)).tn2_model_run
        run.argtypes = [
            ct.POINTER(_Model),
            ct.c_uint32,
            ct.c_uint32,
            ct.POINTER(_Result),
            _TRACE,
            ct.c_void_p,
        ]
        run.restype = ct.c_int
        return run


def replay(program, image, *, ram=None):
    if ram is None:
        ram = ct.create_string_buffer(abi.SDRAM_SIZE)
    for start, end, data in (
        (abi.BASE, abi.A, program.params),
        (abi.PARAM2, abi.LIST, program.params2),
        (abi.A, abi.B, image),
        (abi.LIST, abi.SCRATCH, program.cmd),
    ):
        if len(data) % 4 or len(data) > end - start:
            raise ValueError(f"Invalid packet size {len(data)} at {start:#x}")
        offset = start - abi.BASE
        ram[offset : offset + len(data)] = data
    model = _Model(ct.addressof(ram), len(ram))
    result = _Result()
    trace = []

    @_TRACE
    def capture(_, index, desc, output, size):
        if index != len(trace):
            return -1
        trace.append(ct.string_at(output, size))
        return 0

    rc = _runner()(ct.byref(model), abi.LIST, len(program.cmd) // 4, ct.byref(result), capture, None)
    if rc or result.status != 2 or result.index + 1 != len(trace) or len(trace) != len(program.steps):
        raise ValueError(f"v2 C model failed at launch {result.index}, status={result.status:#x}, rc={rc}")
    heads = []
    for head in program.heads:
        offset = head["address"] - abi.BASE
        size = head["bytes"]
        if size <= 0 or not 0 <= offset <= len(ram) - size:
            raise ValueError(f"Invalid output location for {head['name']}")
        # Read final SDRAM again so a later command overwriting a live head fails.
        heads.append(ram[offset : offset + size])
    return trace, heads, result
