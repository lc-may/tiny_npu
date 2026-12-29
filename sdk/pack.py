"""Create the raw U2 image for flash offset 0x400000. Does not program hardware."""
import struct
import sys
import zlib
from pathlib import Path

data = Path(sys.argv[1]).read_bytes()
if not 0 < len(data) <= 0x400000 - 256:
    sys.exit("XIP application does not fit")
header = struct.pack("<4sII", b"XIP1", len(data), zlib.crc32(data))
Path(sys.argv[2]).write_bytes(header.ljust(256, b"\xff") + data)
