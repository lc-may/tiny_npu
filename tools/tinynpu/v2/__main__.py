"""Compile, convert and inspect TinyNPU v2.0 packages."""

import argparse
import subprocess
from pathlib import Path

from .codegen import VERSION, compile_model, convert_package, inspect_package


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=VERSION)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("compile", help="quantize and optimize a static FP32 ONNX graph")
    build.add_argument("model", type=Path)
    build.add_argument("--calibration", required=True, type=Path)
    build.add_argument("--validation", type=Path)
    build.add_argument("--labels", type=Path)
    build.add_argument("--samples", type=int, default=3)
    build.add_argument("--max-weight-expansion", type=float)
    build.add_argument("--no-fuse-residual", action="store_true")
    build.add_argument("--max-error", type=float)
    build.add_argument("--cc", default="cc")
    convert = commands.add_parser("convert", help="convert a pure v1 compiler package")
    convert.add_argument("package", type=Path)
    espdl = commands.add_parser("espdl", help="lower a quantized ESP32-P4 or ESP32-S3 .espdl graph")
    espdl.add_argument("model", type=Path)
    espdl.add_argument(
        "--staged",
        choices=("compute", "uart", "wide", "native", "native-uart"),
        help="allow host-assisted execution. native and native-uart require the A+B FPGA image",
    )
    espdl.add_argument(
        "--target",
        choices=("p4", "s3"),
        help="ESP target for lowering and comparison (default from folder or p4)",
    )
    inputs = espdl.add_mutually_exclusive_group()
    inputs.add_argument(
        "--input", type=Path, help="quantized NumPy .npy input in model layout (default zeros)"
    )
    inputs.add_argument("--example-root", type=Path, help="ESP-DL checkout containing the examples directory")
    for command in (build, convert, espdl):
        command.add_argument("--out", required=True, type=Path, help="new output directory")
    inspect = commands.add_parser("inspect", help="check v2 package integrity and display stream sizes")
    inspect.add_argument("package", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "compile":
            info = compile_model(
                args.model,
                args.calibration,
                args.out,
                validation_path=args.validation,
                labels_path=args.labels,
                samples=args.samples,
                max_weight_expansion=args.max_weight_expansion,
                fuse_residuals=not args.no_fuse_residual,
                max_error=args.max_error,
                compiler=args.cc,
            )
        elif args.action == "convert":
            info = convert_package(args.package, args.out)
        elif args.action == "espdl":
            from .espdl import package

            if args.staged:
                from .espdl import staged

                info = staged.compile_file(
                    args.model, args.out, args.target, args.input, args.example_root, args.staged.replace("-", "_")
                )
            else:
                info = package.compile_file(args.model, args.out, args.target, args.input, args.example_root)
        else:
            if (args.package / "model.espdl").is_file():
                from .espdl.staged import inspect_staged

                info = inspect_staged(args.package)
            else:
                info = inspect_package(args.package)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        ImportError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))
    if info.get("format") == "tinynpu_v2_staged":
        host = sum(n["kind"] == "host" for n in info["nodes"])
        print(
            f"Host-assisted v2 ({info['policy']}), {info['count']} packets, "
            f"{host}/{len(info['nodes'])} nodes on host, {len(info['outputs'])} outputs."
        )
        return
    print(
        f"{info['target']} ABI {info['abi']}: {info['command_count']} launches, "
        f"{info['command_words']} words ({info['command_bytes']} bytes), {len(info['samples'])} samples"
    )
    print(f"Board plan: {info['board_plan'] or 'unavailable'}")
    if "espdl" in info:
        ref = info["espdl"]
        outputs = list(ref["outputs"].values())
        print(f"v2 C model matched the NumPy graph at {ref['compared_steps']} launches and all outputs.")
        print(
            f"ESP-DL {ref['target']} rounding comparison: "
            f"{sum(h['different'] for h in outputs)} of {sum(h['elements'] for h in outputs)} output codes differ, "
            f"maximum absolute difference {max(h['max_abs'] for h in outputs)}."
        )
    else:
        print("Gold outputs come from the v1 C model. Run v2 C, DV and FPGA checks separately.")


if __name__ == "__main__":
    main()
