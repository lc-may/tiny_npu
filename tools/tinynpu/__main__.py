"""Command-line frontend for the TinyNPU model toolchain."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__


def command_line() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compile static CNNs to the TinyNPU v1 ABI")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="Validate and inspect a static ONNX graph")
    inspect.add_argument("model", type=Path)

    convert = sub.add_parser("compile", help="Calibrate, optimize, quantize and package an ONNX model")
    convert.add_argument("model", type=Path)
    convert.add_argument("--calibration", required=True, type=Path, help="preprocessed float32 .npy representative samples")
    convert.add_argument("--validation", type=Path, help="separate preprocessed float32 .npy validation samples")
    convert.add_argument("--labels", type=Path, help="optional integer .npy classifier labels for validation samples")
    convert.add_argument("--samples", type=int, default=3, help="number of validation samples to package and compare")
    convert.add_argument("--out", required=True, type=Path, help="new output directory")
    convert.add_argument("--target", choices=["p2_full_pipe", "p2_p2", "p2_p3", "p2_p4", "p2_p6", "p2_p7"], help="software profile (default p2_p7, or p2_p4 with --hybrid)")
    convert.add_argument("--max-weight-expansion", type=float, help="P7 window rewrite size limit before OC4 packing (default 6x)")
    convert.add_argument("--cc", default="cc", help="host C compiler for integer reference")
    convert.add_argument("--max-error", type=float, help="optional maximum absolute dequantized output error")
    convert.add_argument("--no-fuse-residual", action="store_true", help="keep convolution and residual ADD as separate commands for comparison")
    convert.add_argument("--hybrid", action="store_true", help="partition supported CPU fallbacks and NPU segments into a hybrid runtime plan")

    verify = sub.add_parser("verify", help="Run NPU RTL (and CPU kernels for hybrid packages) against the C reference")
    verify.add_argument("package", type=Path)
    verify.add_argument("--existing", action="store_true", help="compare already generated RTL dumps")

    export = sub.add_parser("export-torch", help="Export a trusted TorchScript model to static ONNX")
    export.add_argument("model", type=Path, help="TorchScript file produced by torch.jit.save")
    export.add_argument("--example", required=True, type=Path, help="float32 .npy example with batch dimension 1")
    export.add_argument("--out", required=True, type=Path)
    return parser


def main(argv=None) -> int:
    args = command_line().parse_args(argv)
    try:
        if args.command == "inspect":
            from .frontend import load_model, shapes
            model = load_model(args.model)
            tensor_shapes = shapes(model)
            for node in model.graph.node:
                print(f"{node.name or node.output[0]}: {node.op_type} "
                      f"{list(node.input)} -> {[(value, tensor_shapes.get(value)) for value in node.output]}")
        elif args.command == "compile":
            from .pipeline import compile_model
            result = compile_model(args.model, args.calibration, args.out, args.validation,
                                   args.labels, args.samples, args.cc, args.max_error,
                                   fuse_residuals=not args.no_fuse_residual, hybrid=args.hybrid, target=args.target,
                                   max_weight_expansion=args.max_weight_expansion)
            print(f"Compiled {result['command_count']} commands, {result['parameter_bytes']} parameter bytes, "
                  f"{result['parameter2_bytes']} secondary parameter bytes")
            if args.hybrid:
                print(f"Partition: {result['stage_count']} stages, {result['npu_count']} NPU commands, {result['cpu_count']} CPU operators")
            print(f"Package: {args.out.resolve()}")
            print(f"Board plan: {result['board_plan'] or 'input exceeds board test loader range'}")
        elif args.command == "verify":
            from .pipeline import verify_package
            rows = verify_package(args.package, existing=args.existing)
            print(json.dumps({"result": "PASS", "cases": rows}, indent=2))
        else:
            import numpy as np
            import torch
            from .frontend import export_torch
            sample = np.load(args.example, allow_pickle=False)
            if not isinstance(sample, np.ndarray) or sample.dtype != np.float32 or sample.ndim not in (2, 4) or sample.shape[0] != 1:
                raise ValueError("example must be a float32 .npy tensor with batch 1")
            if not np.isfinite(sample).all():
                raise ValueError("example contains NaN or infinity")
            if args.out.exists():
                raise ValueError(f"output already exists: {args.out}")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            model = torch.jit.load(str(args.model), map_location="cpu")
            export_torch(model, torch.from_numpy(sample), args.out)
            print(f"Exported {args.out.resolve()}")
        return 0
    except Exception as exc:
        print(f"tinynpu: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
