"""TinyNPU v2.0 little-endian command stream codec.

Each stream starts with D1..D15 zeroed. LAUNCH snapshots the retained
configuration for the v1 execution core. The codec checks stream syntax
and opcode encoding. Operand and geometry checks belong to that core.
"""

from struct import Struct
from typing import Iterator

from ...v1.abi import ABI_V1, BASE, DESC, EW, LIST, MAX_COMMANDS, OP_NAMES, SCRATCH

WORD = Struct("<I")
MAX_WORDS = (SCRATCH - LIST) // WORD.size
MAX_LAUNCHES = MAX_COMMANDS
SET24 = 0x80000000
SET32 = 0x90000000
LAUNCH = 0x02000000
END = 0xF0000000
_LOW24 = 0x00FFFFFF


def _check_header(word: int, version: int, where: str) -> None:
    if word & 0xFFFCE000 != version or not 1 <= (word & 255) <= EW:
        raise ValueError(f"{where}: invalid command header 0x{word:08x}")


def encode(descriptors: bytes) -> bytes:
    """Emit only changed register values, preserving unused descriptor fields."""
    if not descriptors or len(descriptors) % DESC.size:
        raise ValueError("Expected one or more whole 64-byte v1 descriptors")
    if len(descriptors) // DESC.size > MAX_LAUNCHES:
        raise ValueError(f"Too many descriptors (maximum {MAX_LAUNCHES})")
    previous = (0,) * 16
    result = bytearray()
    for index, current in enumerate(DESC.iter_unpack(descriptors)):
        _check_header(current[0], ABI_V1, f"Descriptor {index}")
        for reg in range(1, 16):
            value = current[reg]
            if value == previous[reg]:
                continue
            # A literal zero for an address needs SET32, even after a nonzero SET24.
            prefix = BASE if reg <= 5 else 0
            if value & 0xFF000000 == prefix:
                result.extend(WORD.pack(SET24 | (reg << 24) | (value & _LOW24)))
            else:
                result.extend(WORD.pack(SET32 | (reg << 24)))
                result.extend(WORD.pack(value))
        result.extend(WORD.pack(LAUNCH | (current[0] & _LOW24)))
        previous = current
    result.extend(WORD.pack(END))
    if len(result) > MAX_WORDS * WORD.size:
        raise ValueError(f"Encoded stream exceeds {MAX_WORDS} words")
    return bytes(result)


def _instructions(stream: bytes) -> Iterator[tuple[int, int, int]]:
    """Yield (word offset, instruction, expanded value) for each instruction."""
    size, remainder = divmod(len(stream), WORD.size)
    if remainder or not 1 <= size <= MAX_WORDS:
        raise ValueError(f"Expected 1..{MAX_WORDS} whole 32-bit words")
    pc = launches = 0
    while pc < size:
        start = pc
        (word,) = WORD.unpack_from(stream, pc * WORD.size)
        pc += 1
        kind, reg = word & 0xF0000000, (word >> 24) & 15
        if kind in (SET24, SET32):
            if not reg:
                raise ValueError(f"Word {start}: cannot SET D0")
            if kind == SET24:
                value = (BASE if reg <= 5 else 0) | (word & _LOW24)
            else:
                if word & _LOW24 or pc == size:
                    raise ValueError(f"Word {start}: invalid or truncated SET32")
                (value,) = WORD.unpack_from(stream, pc * WORD.size)
                pc += 1
            yield start, word, value
        elif word & 0xFF000000 == LAUNCH:
            _check_header(word, LAUNCH, f"Word {start}")
            launches += 1
            if launches > MAX_LAUNCHES:
                raise ValueError(f"Word {start}: too many LAUNCH commands")
            yield start, word, ABI_V1 | (word & _LOW24)
        elif word == END:
            if pc != size or not launches:
                raise ValueError(f"Word {start}: END must follow a LAUNCH and terminate the stream")
            yield start, word, 0
            return
        else:
            raise ValueError(f"Word {start}: unknown instruction 0x{word:08x}")
    raise ValueError("Missing END")


def decode(stream: bytes) -> bytes:
    """Recover all launched v1 descriptors, including unchanged registers."""
    state = [0] * 16
    result = bytearray()
    for _, word, value in _instructions(stream):
        if word == END:
            break
        if word & 0xFF000000 == LAUNCH:
            state[0] = value
            result.extend(DESC.pack(*state))
        else:
            state[(word >> 24) & 15] = value
    return bytes(result)


def disassemble(stream: bytes) -> str:
    """List word offsets, wire opcodes, expanded register values and launch IDs."""
    lines = []
    launches = 0
    for pc, word, value in _instructions(stream):
        if word == END:
            text = "END"
        elif word & 0xFF000000 == LAUNCH:
            name = OP_NAMES[word & 255]
            text = f"LAUNCH {launches} {name} stride={(word >> 16) & 3} flags=0x{(word >> 8) & 31:02x}"
            launches += 1
        else:
            kind = "SET24" if word & 0xF0000000 == SET24 else "SET32"
            text = f"{kind} D{(word >> 24) & 15} 0x{value:08x}"
        lines.append(f"{pc:04x}  {word:08x}  {text}")
    return "\n".join(lines)
