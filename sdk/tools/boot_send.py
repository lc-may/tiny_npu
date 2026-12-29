#!/usr/bin/env python3
"""Sends an SRAM application to the Tang Nano 20K bootloader over the USB UART.

Protocol: docs/boot_protocol.md. Put the board in bootloader mode first: hold S2,
press and release S1, then release S2. The serial terminal shows "BOOT".

    python sdk/tools/boot_send.py COM6 sdk/out/sram.bin
    python sdk/tools/boot_send.py COM6 sdk/out/sram.bin --monitor 5
    python sdk/tools/boot_send.py --dry-run sdk/out/sram.frame sdk/out/sram.bin

Close PuTTY first: only one program can hold the COM port. --monitor prints what the
application sends for a few seconds after it starts.
"""

import argparse
import struct
import sys
import time
import zlib

MAGIC = 0x544F4F42          # "BOOT", little-endian
LOAD_LOW = 0x20000000
LOAD_HIGH = 0x20007000      # The top 4 KB of SRAM belong to the bootloader

HEADER_ERRORS = {b"2": "load address or length out of range", b"3": "entry outside the image"}


def build_frame(image, addr, entry):
    """Header, payload, and CRC-32, all little-endian, as the bootloader expects."""
    if len(image) % 4:
        image += b"\x00" * (4 - len(image) % 4)
    if not image:
        raise ValueError("empty image")
    if addr % 4 or addr < LOAD_LOW or addr + len(image) > LOAD_HIGH:
        raise ValueError(f"image of {len(image)} bytes at 0x{addr:08X} does not fit "
                         f"0x{LOAD_LOW:08X}-0x{LOAD_HIGH:08X}")
    if entry % 2 or not addr <= entry < addr + len(image):
        raise ValueError(f"entry 0x{entry:08X} is outside the image")
    header = struct.pack("<4I", MAGIC, addr, len(image), entry)
    crc = struct.pack("<I", zlib.crc32(image) & 0xFFFFFFFF)
    return header, image, crc


def read_reply(port, timeout):
    port.timeout = timeout
    reply = port.read(1)
    if not reply:
        raise RuntimeError("no reply from the board: is it in bootloader mode (BOOT shown)?")
    return reply


def send(port_name, baud, header, payload, crc, monitor):
    import serial  # pyserial; imported here so --dry-run works without it

    with serial.Serial(port_name, baud, timeout=2) as port:
        port.reset_input_buffer()
        port.write(header)
        reply = read_reply(port, 2)
        if reply == b"E":
            code = read_reply(port, 1)
            raise RuntimeError(f"header refused: {HEADER_ERRORS.get(code, code)}")
        if reply != b"A":
            raise RuntimeError(f"unexpected reply to the header: {reply!r}")

        start = time.time()
        port.write(payload + crc)
        port.flush()
        # 10 bits per byte, plus margin for the USB bridge.
        reply = read_reply(port, 2 + (len(payload) + 4) * 10 / baud * 2)
        elapsed = time.time() - start
        if reply == b"C":
            raise RuntimeError("CRC refused: bytes were lost or corrupted, send again")
        if reply == b"T":
            raise RuntimeError("bootloader timed out between bytes, send again")
        if reply != b"K":
            raise RuntimeError(f"unexpected reply to the payload: {reply!r}")
        print(f"loaded {len(payload)} bytes in {elapsed:.2f} s "
              f"({len(payload) / elapsed / 1024:.1f} KB/s), application started")

        if monitor > 0:
            port.timeout = 0.1
            end = time.time() + monitor
            while time.time() < end:
                data = port.read(256)
                if data:
                    sys.stdout.write(data.decode("ascii", errors="replace"))
                    sys.stdout.flush()
            print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("port", nargs="?", help="serial port, for example COM6 or /dev/ttyUSB1")
    parser.add_argument("image", help="raw application image, for example sdk/out/sram.bin")
    parser.add_argument("--addr", type=lambda v: int(v, 0), default=LOAD_LOW,
                        help="load address (default 0x20000000)")
    parser.add_argument("--entry", type=lambda v: int(v, 0), default=None,
                        help="entry address (default: the load address)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--monitor", type=float, default=3.0,
                        help="seconds to print the application's output (0 to skip)")
    parser.add_argument("--dry-run", metavar="FILE",
                        help="write the frame to FILE instead of sending it")
    args = parser.parse_args()

    with open(args.image, "rb") as f:
        image = f.read()
    entry = args.addr if args.entry is None else args.entry
    try:
        header, payload, crc = build_frame(image, args.addr, entry)
    except ValueError as err:
        sys.exit(f"error: {err}")

    if args.dry_run:
        with open(args.dry_run, "wb") as f:
            f.write(header + payload + crc)
        print(f"frame written to {args.dry_run}: {len(payload)} bytes, "
              f"CRC 0x{struct.unpack('<I', crc)[0]:08X}")
        return
    if not args.port:
        sys.exit("error: give the serial port, or --dry-run FILE")
    try:
        send(args.port, args.baud, header, payload, crc, args.monitor)
    except RuntimeError as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    main()
