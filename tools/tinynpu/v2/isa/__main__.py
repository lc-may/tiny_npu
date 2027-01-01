"""Convert and inspect TinyNPU v2.0 streams without the ONNX dependencies."""

from argparse import ArgumentParser
from pathlib import Path

from . import decode, disassemble, encode


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("encode", "convert v1 descriptors to a v2 command stream"),
        ("decode", "recover v1 descriptors from a v2 command stream"),
        ("disasm", "print v2 instructions with word offsets"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("input", type=Path)
        if name != "disasm":
            command.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        data = args.input.read_bytes()
        if args.action == "disasm":
            print(disassemble(data))
        else:
            output = encode(data) if args.action == "encode" else decode(data)
            with args.output.open("xb") as stream:
                stream.write(output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
