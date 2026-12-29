"""Replay fixed operator and KWS fixtures on P0 streaming RTL, without a board."""
import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zlib import crc32

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from p1_cases import full_tests, probe
import p2_cases
import p2_softmax
from sdk.app.u55_models.tools import kws_board
from sdk.app.u55_models.tools.common import REPO_ROOT, write_vectors


def operators(folder):
    # Same packers, seeds and RHS placement as the original FPGA suites.
    for name, cmd, params, image, _ in full_tests():
        write_vectors(folder, name, cmd, params, image)
        if name in ("add", "concat", "mul_channel"):
            (folder / (name + ".cmd.rhs")).write_bytes(probe(name)[1][1].tobytes())
    dense = next(case for case in p2_cases.cases() if case.name == "dense3_c256")
    write_vectors(folder, dense.name, *dense.encode())
    p2_softmax.FOLDER = folder / "softmax_cases"
    p2_softmax.run(False)
    for extension in (".cmd", ".cmd.params", ".cmd.rgbx"):
        name = "softmax" + extension
        (folder / name).write_bytes((p2_softmax.FOLDER / name).read_bytes())
    paths = sorted(folder.glob("*.cmd"))
    if len(paths) != 20:
        raise ValueError("Expected all 20 probes")
    return paths


def kws(folder):
    data, commands, params, _, address, _, zero = kws_board.compile_graph()
    litert = Interpreter(model_content=data, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    litert.allocate_tensors()
    plan, _ = kws_board.hybrid_graph(commands, zero, address)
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
    return paths


def replay(paths, hybrid):
    env = dict(os.environ, TN_STREAM="1", TN_MAC32="1", TN_YOLO="1", TN_FUSE_SILU="1",
               TN_ROUTE_REG="1", TN_EARLY_WRITE="1", TN_POST_OVERLAP="1", TN_SAME_CHECKS="1",
               TN_P1="full", TN_P2="p0", TN_PACKED="1", TN_DUMP_TENSORS="1",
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
        yield dict(kind="kws_hybrid" if hybrid else "probe", case=name, build="p0",
                   commands=n, rtl_cycles=cycles, reads=reads, writes=writes,
                   trace_bytes=size, output_bytes=final_bytes,
                   litert_unequal=int(np.count_nonzero(diff)), litert_max_lsb=int(diff.max()),
                   top1_equal=int(reference.argmax() == output.argmax()) if hybrid else "",
                   crc32=f"{crc32(trace[-final_bytes:]):08X}")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="u55-p0-") as temp:
        folder = Path(temp)
        rows = list(replay(operators(folder), False))
        rows.extend(replay(kws(folder), True))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
