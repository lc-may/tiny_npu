"""Synchronous host inference using the Tang Nano 20K TNV2 test firmware."""

import argparse
import struct
import subprocess
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ...v1 import abi
from . import staged


class Board:
    """Device callback for segments.execute and staged.infer. No precomputed activations."""

    def __init__(self, port):
        self.port = port
        self.cycles = 0
        self.calls = 0

    def read(self, size):
        data = self.port.read(size)
        if len(data) != size:
            raise TimeoutError(f"TNV2 short read ({len(data)}/{size})")
        return data

    def expect(self, reply):
        if self.read(len(reply)) != reply:
            raise ValueError(f"Expected TNV2 reply {reply!r}")

    def write_block(self, address, data):
        for _ in range(3):
            self.port.write(struct.pack("<cII", b"W", address - abi.BASE, len(data)))
            self.expect(b"A")
            for i in range(0, len(data), 8192):
                self.port.write(data[i : i + 8192])
            if self.read(4) == struct.pack("<I", zlib.crc32(data)):
                return
        raise ValueError("SDRAM upload CRC mismatch")

    def __call__(self, program, image):
        (head,) = program.heads
        for address, limit, data in (
            (abi.BASE, abi.A, program.params),
            (abi.PARAM2, abi.LIST, program.params2),
            (abi.A, abi.B, image),
            (abi.LIST, abi.SCRATCH, program.cmd),
        ):
            if len(data) % 4 or len(data) > limit - address:
                raise ValueError("Invalid SDRAM packet")
            if data:
                self.write_block(address, data)
        self.port.write(struct.pack("<cI", b"V", len(program.cmd) // 4))
        rc, status, last, cycles, fetch, execute, _, _, hz, _ = struct.unpack("<10I", self.read(40))
        if (rc, status, last, hz) != (
            0,
            2,
            len(program.steps) - 1,
            54000000,
        ) or cycles != fetch + execute + last + 1:
            raise ValueError(f"TNV2 run failed rc={rc} status={status} index={last} hz={hz}")
        output = bytearray()
        for pos in range(0, head["bytes"], 2048):
            count = min(2048, head["bytes"] - pos)
            self.port.write(struct.pack("<cII", b"D", head["address"] - abi.BASE + pos, count))
            block = self.read(count)
            self.expect(struct.pack("<I", zlib.crc32(block)))
            output.extend(block)
        self.cycles += cycles
        self.calls += 1
        return bytes(output)


@contextmanager
def connect(port, programmer, bitstream, firmware):
    """Load SRAM only. Mirror sdk/yolo-board.ps1's boot and baud handshake."""
    import serial

    frame = firmware.read_bytes()
    scan = subprocess.check_output([str(programmer), "--scan"], timeout=30)
    if b"0x0000081B" not in scan or b"1 device(s) found" not in scan:
        raise RuntimeError("Check JTAG chain")
    with serial.Serial(port, 115200, timeout=30, write_timeout=20) as uart:
        subprocess.run(
            [str(programmer), "-d", "GW2AR-18C", "-r", "17", "--freq", "2.5MHz", "--fsFile", str(bitstream)],
            check=True,
            timeout=90,
            stdout=subprocess.DEVNULL,
        )
        time.sleep(0.4)
        uart.reset_input_buffer()
        link = Board(uart)
        uart.write(frame[:16])
        link.expect(b"A")
        uart.write(frame[16:])
        link.expect(b"K")
        if uart.readline().strip() != b"TNV2":
            raise ValueError("Wrong firmware")
        uart.write(b"F")
        time.sleep(0.035)
        uart.baudrate = 500000
        link.expect(b"Y")
        yield link
        uart.write(b"Q")
        time.sleep(0.035)
        uart.baudrate = 115200
        if b"FreeRTOS" not in uart.readline() or uart.readline().strip() != b"tick":
            raise ValueError("Missing FreeRTOS heartbeat")


def main():
    root = Path(__file__).resolve().parents[4]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("--port", required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--programmer",
        type=Path,
        default=root.parent / "Gowin_V1.9.11.03_Education_x64/Programmer/bin/programmer_cli.exe",
    )
    p.add_argument("--bitstream", type=Path, default=root / "fpga/npu_v2/impl/pnr/tangnano20k_npu_v2.fs")
    p.add_argument("--firmware", type=Path, default=root / "sdk/out/tn2test.frame")
    p.add_argument("--check", action="store_true", help="compare each device cut with a host computation")
    a = p.parse_args()
    info = staged.inspect_staged(a.package)
    if a.out.exists() or a.out.suffix != ".npz":
        p.error("select a new .npz output file")
    x = np.load(a.input, allow_pickle=False) if a.input else None
    print(f"Loading volatile SRAM, {info['count']} program groups via {a.port}", flush=True)
    with connect(a.port, a.programmer, a.bitstream, a.firmware) as board:
        outputs = staged.infer(a.package, x, board, check=a.check)
    np.savez(a.out, **outputs)
    print(f"PASS {board.calls} programs, {board.cycles} NPU cycles at 54 MHz", staged.digest(outputs))


if __name__ == "__main__":
    main()
