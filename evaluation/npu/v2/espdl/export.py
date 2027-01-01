"""Export a local ESP-DL converter, model packages, or full verification evidence."""

import argparse
import hashlib
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from tools.tinynpu.v2.codegen import inspect_package
from .public import ROOT, require
from . import compare


def converter(archive):
    """Include the standalone ESP-DL frontend, command codec and both C source dependencies."""
    for pattern in (
        "LICENSE",
        "sdk/include/tiny_npu_ops.h",
        "tools/tinynpu/__init__.py",
        "tools/tinynpu/v1/__init__.py",
        "tools/tinynpu/v1/abi.py",
        "tools/tinynpu/v1/quantization.py",
        "tools/tinynpu/v1/tn_model.[ch]",
        "tools/tinynpu/v2/__*.py",
        "tools/tinynpu/v2/codegen/__init__.py",
        "tools/tinynpu/v2/isa/__init__.py",
        "tools/tinynpu/v2/graph/activations.py",
        "tools/tinynpu/v2/graph/algebra.py",
        "tools/tinynpu/v2/graph/w8a16.py",
        "tools/tinynpu/v2/cmodel/tn2_model.[ch]",
        "tools/tinynpu/v2/espdl/*.py",
        "tools/tinynpu/v2/espdl/requirements.txt",
    ):
        for path in sorted(ROOT.glob(pattern)):
            archive.write(path, path.relative_to(ROOT))
    # Repository links outside the standalone archive are omitted.
    doc = (ROOT / "tools/tinynpu/v2/espdl/README.md").read_text(encoding="utf-8")
    doc = "\n".join(line for line in doc.splitlines() if not line.startswith("[全库复现")) + "\n"
    doc = re.sub(r"\[([^\]]+)\]\(\.\./[^)]+/docs/npu/v2/[^)]+\)", r"\1", doc)
    doc = doc.replace("(../graph/w8a16.py)", "(tools/tinynpu/v2/graph/w8a16.py)")
    archive.writestr("README.md", doc.replace("在仓库根目录", "在解压后的根目录"))


def checked_semantics(p2):
    """Ensure the sample report belongs to the selected input/output set."""
    path = compare.report("semantics", p2)
    rows = compare.read(path)
    samples = {r["package"]: r for r in rows}
    models = {
        r["name"]: r
        for r in compare.read(compare.report("results", p2))
        if r["status"] in ("C_PASS", "DV_PASS", "PASS")
    }
    require(
        len(rows) == len(samples) == (33 if p2 else 31) and samples.keys() == models.keys(),
        "Incomplete semantic comparison",
    )
    for name, row in samples.items():
        require(
            all(
                row[k] == models[name][k]
                for k in (
                    "source_sha256",
                    "input_sha256",
                    "gold_sha256",
                    "elements",
                    "different",
                    "max_abs",
                    "mae",
                )
            ),
            "Stale semantic comparison for " + name,
        )
    return path, models


def packages(archive, *, p2=False):
    semantics, rows = checked_semantics(p2)
    models = compare.folders(p2)
    for folder in models:
        info = inspect_package(folder)
        row = rows[folder.name]
        require(
            info["reference"]["descriptor_sha256"] == row["descriptor_sha256"]
            and info["espdl"]["input_sha256"] == row["input_sha256"]
            and info["espdl"]["source_sha256"] == row["source_sha256"]
            and info["artifact_sha256"]["sample_0.gold"] == row["gold_sha256"],
            "Wrong package revision for " + folder.name,
        )
        for name in ["manifest.json", *sorted(info["artifact_sha256"])]:
            archive.write(folder / name, Path("packages") / folder.name / name)
    for report in ("espdl_inventory.csv", "espdl_public.csv", semantics.name):
        archive.write(compare.REPORTS / report, "reports/" + report)


def verification(archive, *, p2=False, archived=False):
    # Fail closed if there is no matching local physical capture for a case.
    jobs = compare.results(complete=True, p2=p2, archived=archived)
    timings = compare.compare(jobs)
    from . import board

    board.publish(jobs, timings, True, p2=p2)
    compare.save(compare.report("results", p2), list(jobs.values()), True)
    compare.save(compare.report("compare", p2), timings, True)
    compare.save(compare.report("dv_profile", p2), list(compare.profiles(jobs)), True)
    checked_semantics(p2)
    files = set((ROOT / "docs/npu/v2").glob("espdl*_zh.md"))
    files.update(compare.REPORTS.glob("espdl_*.csv"))
    if p2:
        files.update(compare.report(k, True) for k in ("results", "compare", "dv_profile", "semantics"))
        files.update(compare.REPORTS.glob("v2_opt_*_resources.csv"))
        if not archived:
            files.update((ROOT / "tools/tinynpu/v2/espdl").glob("*.py"))
        for group in {r["suite"] for r in jobs.values()}:
            record = compare.suite.P1 / group / "conversion.json"
            if record.is_file():
                files.add(record)
            if group in compare.OPTIMIZED:
                log = compare.REPORTS / (group + "_c.csv")
                if log.is_file():
                    files.add(log)
    else:
        files.discard(board.P2_OUTPUT)
        for phase in ("p0", "p1", "p2"):
            files.discard(board.OUTPUT.with_name("espdl_" + phase + "_zh.md"))
    if not archived:
        files.add(ROOT / "tools/tinynpu/v2/espdl/README.md")
        files.add(ROOT / "tools/tinynpu/v2/espdl/compiler.py")
        files.add(ROOT / "tools/tinynpu/v2/espdl/weights.py")
    for row in jobs.values():
        if row["status"] != "PASS":
            continue
        group = row["suite"]
        for suffix in (".csv", "_uart.txt", "_simulated.json", "_profile.csv"):
            files.add(compare.REPORTS / (group + suffix))
        raw = compare.capture_folder(group) / (row["name"] + "-npu.raw")
        require(hashlib.sha256(raw.read_bytes()).hexdigest() == row["gold_sha256"], raw.name)
        files.add(raw)
    for path in sorted(files):
        archive.write(path, path.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = {"converter": converter, "packages": packages, "verification": verification}
    parser.add_argument("kind", choices=choices)
    parser.add_argument("--p2", action="store_true", help="export a separate P2 archive")
    parser.add_argument(
        "--archived",
        action="store_true",
        help="package recorded evidence only, without attaching current source files",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "work/espdl/release")
    args = parser.parse_args()
    if args.archived and args.kind != "verification":
        parser.error("--archived is only valid for verification")
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = "tinynpu-v2-espdl-p2" if args.p2 else "tinynpu-v2-espdl"
    if args.archived:
        prefix += "-archived"
    dest = args.out / f"{prefix}-{args.kind}.zip"
    require(
        not dest.exists() and not dest.with_suffix(".zip.sha256").exists(),
        "archive already exists: " + str(dest),
    )
    with tempfile.TemporaryDirectory(dir=args.out) as directory:
        stage = Path(directory) / dest.name
        with ZipFile(stage, "x", compression=ZIP_DEFLATED, compresslevel=4) as archive:
            if args.kind == "converter":
                converter(archive)
            elif args.kind == "verification":
                verification(archive, p2=args.p2, archived=args.archived)
            else:
                packages(archive, p2=args.p2)
        with ZipFile(stage) as archive:
            require(archive.testzip() is None, "failed archive checksum")
        stage.rename(dest)
    with dest.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    dest.with_suffix(".zip.sha256").write_text(h.hexdigest() + "  " + dest.name + "\n", encoding="ascii")
    print(dest.name, dest.stat().st_size, h.hexdigest())


if __name__ == "__main__":
    main()
