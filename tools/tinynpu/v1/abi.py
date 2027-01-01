"""TinyNPU v1 wire constants and shared NHWC4 layout calculations.

The addresses and opcode numbers follow sdk/include/tiny_npu_ops.h.
Hybrid CPU stages use the same 64-byte record with a separate opcode space.
"""

from struct import Struct

# Two views of one little-endian descriptor: words for rewrites and fields for emission.
DESC = Struct("<16I")
DESC_FIELDS = Struct("<6I6H4B6bH4I")
TARGET = "tinynpu_v1"
ABI_ID = "0x544e0101"
ABI_V1 = 1 << 24
COMMAND_FLAGS_MASK = 0xFF00
I32_MAX = (1 << 31) - 1

# SDRAM holds two constant banks, tensor slots and one command list.
# The optional second constant bank overlaps the tail of tensor slot C.
BASE = 0x30000000
SDRAM_SIZE = 0x00800000
A = 0x30390000
B = 0x304D0000
C = 0x30610000
PARAM2 = 0x30630000
LIST = 0x30750000
SCRATCH = 0x30760000
SLOT_BYTES = B - A
SCRATCH_BYTES = 0x10000
MAX_COMMANDS = (SCRATCH - LIST) // DESC.size

F_RELU = 1 << 8
F_ADD = 1 << 9
F_SILU = 1 << 10
F_VIEW = 1 << 11
F_WINDOW = 1 << 12
VIEW_OFFSET_MASK = 0x7FF

CONV3, PW, DW, ADD, CLIP, GAP, FC = range(1, 8)
UP2, CONCAT, SLICE, MAX5, IM2COL3, SILU, DENSE3 = range(8, 15)
MAXPOOL, AVGPOOL, DW5, LUT, MUL, SOFTMAX, BILINEAR2, EW = range(15, 23)
OP_NAMES = (
    "",
    "CONV3",
    "PW",
    "DW",
    "ADD",
    "CLIP",
    "GAP",
    "FC",
    "UP2",
    "CONCAT",
    "SLICE",
    "MAX5",
    "IM2COL3",
    "SILU",
    "DENSE3",
    "MAXPOOL",
    "AVGPOOL",
    "DW5",
    "LUT",
    "MUL",
    "SOFTMAX",
    "BILINEAR2",
    "EW",
)
CONVOLUTIONS = (CONV3, PW, DW, DENSE3, DW5)
WEIGHTED = {*CONVOLUTIONS, FC}
EW_MODES = {"Add": 0, "Sub": 1, "Mul": 2, "Min": 3, "Max": 4}

HYBRID_MAGIC = 0x59484E54
HYBRID_VERSION = 1
CPU_RESIZE_LINEAR, CPU_RESIZE_NEAREST, CPU_PAD, CPU_SUB = range(1, 5)
CPU_TRANSPOSE, CPU_MAXPOOL, CPU_AVGPOOL, CPU_IM2COL = range(5, 9)
CPU_NAMES = (
    "",
    "RESIZE_LINEAR",
    "RESIZE_NEAREST",
    "PAD_CONSTANT",
    "SUB",
    "TRANSPOSE",
    "MAXPOOL",
    "AVGPOOL",
    "IM2COL",
)


def npu_header(opcode: int, stride: int = 1, flags: int = 0) -> int:
    """Encode D0 for a validated NPU command. CPU records store only their opcode."""
    return ABI_V1 | (stride << 16) | flags | opcode


def align4(channels: int) -> int:
    """Round up to a full four-channel word."""
    return (channels + 3) & ~3


def hwc(tensor: dict) -> tuple[int, int, int]:
    """Convert a batch-one NC or NCHW tensor to logical height, width and channels."""
    shape = tuple(map(int, tensor["shape"]))
    if len(shape) not in (2, 4) or shape[0] != 1 or min(shape) <= 0:
        raise ValueError(f"Expected a static batch-1 NC or NCHW tensor, got {shape}")
    if len(shape) == 2:
        return 1, 1, shape[1]
    return shape[2], shape[3], shape[1]


def tensor_bytes(tensor: dict) -> int:
    """Return the physical byte length of an INT8 tensor, including NHWC4 tails."""
    h, w, c = hwc(tensor)
    return h * w * align4(c)
