"""Export a local ESP-DL converter, model packages, or full verification evidence."""

import argparse
import hashlib
from pathlib import Path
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
        "tools/tinynpu/v1/tn_model.[ch]",
        "tools/tinynpu/v2/__*.py",
        "tools/tinynpu/v2/codegen/__init__.py",
        "tools/tinynpu/v2/isa/__init__.py",
        "tools/tinynpu/v2/cmodel/tn2_model.[ch]",
        "tools/tinynpu/v2/espdl/*.py",
        "tools/tinynpu/v2/espdl/requirements.txt",
    ):
        for path in sorted(ROOT.glob(pattern)):
            archive.write(path, path.relative_to(ROOT))
    # Repository links outside the standalone archive are omitted.
    doc = (ROOT / "tools/tinynpu/v2/espdl/README.md").read_text(encoding="utf-8")
    doc = "\n".join(line for line in doc.splitlines() if not line.startswith("[全库复现")) + "\n"
    archive.writestr("README.md", doc.replace("在仓库根目录", "在解压后的根目录"))


def packages(archive):
    models = sorted(p.parent for p in compare.PACKAGES.glob("*/manifest.json"))
    require(len(models) == 31, "Expected all 31 converted packages")
    for folder in models:
        info = inspect_package(folder)
        for name in ["manifest.json", *sorted(info["artifact_sha256"])]:
            archive.write(folder / name, Path("packages") / folder.name / name)
    for report in ("espdl_inventory.csv", "espdl_public.csv", "espdl_semantics.csv"):
        archive.write(compare.REPORTS / report, "reports/" + report)


def verification(archive):
    # Fail closed if there is no matching local physical capture for a case.
    jobs = compare.results(complete=True)
    timings = compare.compare(jobs)
    from . import board

    board.publish(jobs, timings, True)
    compare.save(compare.RESULTS, list(jobs.values()), True)
    compare.save(compare.COMPARISONS, timings, True)
    compare.save(compare.PROFILE, list(compare.profiles(jobs)), True)
    files = set((ROOT / "docs/npu/v2").glob("espdl*_zh.md"))
    files.update(compare.REPORTS.glob("espdl_*.csv"))
    files.add(ROOT / "tools/tinynpu/v2/espdl/README.md")
    files.add(ROOT / "tools/tinynpu/v2/espdl/compiler.py")
    files.add(ROOT / "tools/tinynpu/v2/espdl/weights.py")
    for row in jobs.values():
        if row["status"] != "PASS":
            continue
        group = row["suite"]
        for suffix in (".csv", "_uart.txt", "_simulated.json", "_profile.csv"):
            files.add(compare.REPORTS / (group + suffix))
        parent = ROOT / "work/p1" / group
        uart = (compare.REPORTS / (group + "_uart.txt")).read_text()
        log = next(p for p in parent.glob("board-npu_v2-*/uart.log") if p.read_text() == uart)
        raw = log.parent / (row["name"] + "-npu.raw")
        require(hashlib.sha256(raw.read_bytes()).hexdigest() == row["gold_sha256"], raw.name)
        files.add(raw)
    for path in sorted(files):
        archive.write(path, path.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = {"converter": converter, "packages": packages, "verification": verification}
    parser.add_argument("kind", choices=choices)
    parser.add_argument("--out", type=Path, default=ROOT / "work/espdl/release")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"tinynpu-v2-espdl-{args.kind}.zip"
    require(not dest.exists(), "archive already exists: " + str(dest))
    with tempfile.TemporaryDirectory(dir=args.out) as directory:
        stage = Path(directory) / dest.name
        with ZipFile(stage, "x", compression=ZIP_DEFLATED, compresslevel=4) as archive:
            choices[args.kind](archive)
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
