"""Replay U55-32 operator and KWS fixtures on TinyNPU and optionally prepare a board suite."""
import argparse
import csv
import json
import os
from pathlib import Path
from struct import unpack_from
import subprocess
import sys
from tempfile import TemporaryDirectory
from zlib import crc32

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from p1_cases import A, BASE, descriptor, full_tests, probe
import p2_cases
import p2_softmax
from sdk.app.u55_models.tools import kws_board
from sdk.app.u55_models.tools.common import P1_ROOT, REPO_ROOT, packet, write_vectors


def operators(folder, build, windows_only):
    # Same packers, seeds and RHS placement as the original FPGA suites.
    paths = []
    for name, cmd, params, image, _ in full_tests():
        if windows_only and name not in ("max3_s2", "avg2_s2", "bilinear2"):
            continue
        if build in ("p2", "p3", "p4") and name == "bilinear2":
            cmd = descriptor(21, 16, 16, 16, 16, out=(32, 32))
        paths.append(folder / (name + ".cmd"))
        write_vectors(folder, name, cmd, params, image)
        if name in ("add", "concat", "mul_channel"):
            (folder / (name + ".cmd.rhs")).write_bytes(probe(name)[1][1].tobytes())
    if windows_only:
        if len(paths) != 3:
            raise ValueError("Expected all three P2 window probes")
        return sorted(paths)
    dense = next(case for case in p2_cases.cases() if case.name == "dense3_c256")
    write_vectors(folder, dense.name, *dense.encode())
    p2_softmax.FOLDER = folder / "softmax_cases"
    p2_softmax.run(False)
    for extension in (".cmd", ".cmd.params", ".cmd.rgbx"):
        name = "softmax" + extension
        (folder / name).write_bytes((p2_softmax.FOLDER / name).read_bytes())
    paths = sorted(paths + [folder / (dense.name + ".cmd"), folder / "softmax.cmd"])
    if len(paths) != 20:
        raise ValueError("Expected all 20 probes")
    return paths


def kws(folder):
    data, commands, params, _, address, _, zero = kws_board.compile_graph()
    litert = Interpreter(model_content=data, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    litert.allocate_tensors()
    plan, output_address = kws_board.hybrid_graph(commands, zero, address)
    runner = folder / "reference_runner"
    kws_board.reference_binary(runner)
    paths = []
    for name, image, _ in kws_board.public_features():
        rgbx = np.full((49, 10, 4), zero, dtype=np.int8)
        rgbx[:, :, 0] = image[0, :, :, 0]
        litert.set_tensor(litert.get_input_details()[0]["index"], image)
        litert.invoke()
        ref = litert.get_tensor(litert.get_output_details()[0]["index"])
        (folder / (name + ".litert")).write_bytes(ref.tobytes())
        path = folder / (name + ".hybrid")
        path.write_bytes(plan)
        path.with_suffix(".hybrid.params").write_bytes(params)
        path.with_suffix(".hybrid.rgbx").write_bytes(rgbx.tobytes())
        trace = path.with_suffix(".reference")
        subprocess.run([runner, path, str(path) + ".params", "-", str(path) + ".rgbx", trace],
                       check=True, stdout=subprocess.DEVNULL)
        if not trace.read_bytes().startswith(kws_board.expand_input(image, zero).tobytes()):
            raise ValueError(f"Unexpected KWS input expansion: {name}")
        paths.append(path)
    return paths, output_address


def replay(paths, hybrid, build):
    env = dict(os.environ, TN_STREAM="1", TN_MAC32="1", TN_YOLO="1", TN_FUSE_SILU="1",
               TN_ROUTE_REG="1", TN_EARLY_WRITE="1", TN_POST_OVERLAP="1", TN_SAME_CHECKS="1",
               TN_P1="full", TN_P2=build, TN_PACKED="1", TN_DUMP_TENSORS="1",
               TN_DUMP_SDRAM="0", TN_HYBRID=str(int(hybrid)), TN_DWPW_TRACE="0")
    env.pop("TN_P0", None)
    subprocess.run(["bash", "dv/run_npu.sh", *paths], cwd=REPO_ROOT,
                   env=env, stdout=sys.stderr, check=True)
    for path in paths:
        name = path.stem
        trace = Path(str(path) + ".tensors").read_bytes()
        stats = list(map(int, Path(str(path) + ".stats").read_text().split()))
        if hybrid:
            stages, n, cpu, size, cycles, fetch, execute, reads, writes, hz = stats
            if ((stages, n, cpu, hz) != (2, 12, 1, 54000000) or cycles != fetch + execute + n
                    or trace != path.with_suffix(".reference").read_bytes()):
                raise ValueError(f"Unexpected KWS result for {name}")
            reference = np.fromfile(path.with_suffix(".litert"), dtype=np.int8)
        else:
            n, size, cycles, reads, writes = stats
            reference = probe(name)[2].ravel()
        # The fixed probes have aligned spatial channels. FC and Softmax pad only the vector tail.
        final_bytes = (reference.size + 3) // 4 * 4
        output = np.frombuffer(trace[-final_bytes:], dtype=np.int8)[:reference.size]
        diff = np.abs(output.astype(int) - reference)
        if len(trace) != size or size != 4 * writes + (5000 if hybrid else 0) or diff.max() > 1:
            raise ValueError(f"Tensor mismatch for {name}")
        yield dict(kind="kws_hybrid" if hybrid else "probe", case=name, build=build,
                   commands=n, rtl_cycles=cycles, reads=reads, writes=writes,
                   trace_bytes=size, output_bytes=final_bytes,
                   litert_unequal=int(np.count_nonzero(diff)), litert_max_lsb=int(diff.max()),
                   top1_equal=int(reference.argmax() == output.argmax()) if hybrid else "",
                   crc32=f"{crc32(trace[-final_bytes:]):08X}")


def prepare_board(folder, paths, rows, kws_address, build):
    cases = []
    for path, row in zip(paths, rows, strict=True):
        hybrid = row["kind"] == "kws_hybrid"
        n = row["commands"]
        size = row["output_bytes"]
        # TNHY swaps the two activation slots for the CPU input expansion.
        command = path.read_bytes()
        address = kws_address if hybrid else unpack_from("<I", command, len(command) - 64 + 12)[0]
        case = dict(name=path.stem, count=n, cmd=packet(folder, path.name, 0x750000),
                    image=packet(folder, path.name + ".rgbx", A - BASE),
                    heads=[dict(address=address, bytes=size, stride=1)],
                    read_words=row["reads"], write_words=row["writes"])
        if hybrid:
            case.update(hybrid=True, stage_count=2, npu_count=n, cpu_count=1)
        if (folder / (path.name + ".params")).stat().st_size:
            case["params"] = packet(folder, path.name + ".params", 0)
        if (folder / (path.name + ".rhs")).exists():
            rhs = unpack_from("<I", command, 8)[0]
            case["rhs"] = packet(folder, path.name + ".rhs", rhs - BASE)
        (folder / (path.stem + ".gold")).write_bytes(Path(str(path) + ".tensors").read_bytes()[-size:])
        cases.append(case)
    (folder / "plan.json").write_text(json.dumps(dict(target="p2_" + build, cases=cases), indent=2) + "\n")


def main(build="p1"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-board", action="store_true", help="Keep vectors in work/p1/u55_32_<build>")
    if build == "p1":
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--windows", action="store_true", help="Run only the P2 window probes")
        mode.add_argument("--p2", action="store_true", help="Run all 20 probes and five KWS samples on P2")
        mode.add_argument("--p3", action="store_true", help="Run all 20 probes and five KWS samples on P3")
        mode.add_argument("--p4", action="store_true", help="Run all 20 probes and five KWS samples on P4")
    args = parser.parse_args()
    windows_only = build == "p1" and args.windows
    if build == "p1" and (windows_only or args.p2):
        build = "p2"
    elif build == "p1" and args.p3:
        build = "p3"
    elif build == "p1" and args.p4:
        build = "p4"
    if args.prepare_board and build == "p0":
        parser.error("Board suites require -P2 p1, p2, p3 or p4")
    with TemporaryDirectory(prefix=f"u55-{build}-") as temp:
        # Keep the smaller P2 window regression and its UART evidence separate.
        suite = "u55_32_p2_all" if build == "p2" and not windows_only else "u55_32_" + build
        folder = P1_ROOT / suite if args.prepare_board else Path(temp)
        folder.mkdir(parents=True, exist_ok=True)
        probes = operators(folder, build, windows_only)
        rows = list(replay(probes, False, build))
        samples, output_address = [], None
        if not windows_only:
            samples, output_address = kws(folder)
            rows.extend(replay(samples, True, build))
        if args.prepare_board:
            prepare_board(folder, probes + samples, rows, output_address, build)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
