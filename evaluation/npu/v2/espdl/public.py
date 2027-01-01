"""Rebuild the pinned ESP-DL benchmark table without checkout, downloads or model execution.

From the repository root run python3 -B -m evaluation.npu.v2.espdl.public [--check].
Read the pinned Git tree from the upstream repository in the work directory.
"""

import argparse
import csv
from decimal import Decimal
import hashlib
import io
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[4]
COMMIT = "11edaa0007937e5a5173cc5d16f1caf828111c52"
REPORT = ROOT / "evaluation/npu/v2/reports/espdl_public.csv"
CHIPS = {"p4": "ESP32-P4", "s3": "ESP32-S3", "s31": "ESP32-S31"}
NO_PACKAGE = {"color_detect", "feat_database", "motion_detect"}
DOA = "examples/doanet/RESULTS.md"
YOLO = "examples/yolo26_detect/main/CMakeLists.txt"
# These two example blobs need not be materialised by a sparse clone.
EXAMPLES = {
    DOA: "79c5409946b9ca68755bf92abd7fff1f4d8f4686",
    YOLO: "9ec715ccd0626ed9fe6adf4092326bf48a77faee",
}


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def sources(work):
    root = work / "upstream"

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), *args], stderr=subprocess.PIPE
        ).decode()

    def blob(data):
        return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

    paths = git("ls-tree", "-r", "--name-only", "HEAD").splitlines()
    tree = {}
    for entry in git("ls-tree", "-r", COMMIT).splitlines():
        meta, path = entry.split("\t", 1)
        tree[path] = meta.split()[-1]
    packages = {p for p in paths if p.startswith("models/") and p.endswith(".espdl")}
    require(
        len(packages) == 55
        and packages == {p for p in tree if p.startswith("models/") and p.endswith(".espdl")},
        "Expected the 55 model packages at the pinned revision",
    )
    components = {p.split("/")[1] for p in paths if re.fullmatch(r"models/[^/]+/CMakeLists.txt", p)}
    require(
        len(components) == 20 and components - {p.split("/")[1] for p in packages} == NO_PACKAGE,
        "Component list changed",
    )
    for path, sha in EXAMPLES.items():
        require(path in paths and tree[path] == sha, f"{path}: unexpected example revision")
    for path in packages:
        if (root / path).is_file():
            require(blob((root / path).read_bytes()) == tree[path], f"{path}: not the published binary")

    # Scan available objects first. A direct git show of a missing object may
    # write into a partial clone by fetching a promisor pack.
    available = set(git("cat-file", "--batch-all-objects", "--batch-check=%(objectname)").splitlines())
    texts = {}
    for name in sorted(components - NO_PACKAGE):
        for kind in ("README.md", "CMakeLists.txt"):
            key = f"models/{name}/{kind}"
            if (root / key).is_file():
                data = (root / key).read_bytes().replace(b"\r\n", b"\n")
            else:
                require(tree[key] in available, f"Missing local file or blob: {key}")
                data = git("cat-file", "blob", tree[key]).encode()
            require(blob(data) == tree[key], f"Not the pinned source: {key}")
            texts[key] = data.decode().splitlines()
    return packages, texts


def table(lines, column):
    (start,) = [i for i, line in enumerate(lines) if column in line and line.startswith("|")]

    def cells(line):
        return [s.strip().strip(chr(96)).replace(r"\*", "*") for s in line.strip().strip("|").split("|")]

    headings = cells(lines[start])
    for i in range(start + 2, len(lines)):
        if not lines[i].startswith("|"):
            break
        yield i + 1, dict(zip(headings, cells(lines[i]), strict=True))


def model_file(component, model, chip, cmake):
    folder = "s3" if chip == "s3" else "p4"
    if component == "yolo26":
        # The example selects p4 for S31 (lines 26-30 and 44-52).
        return f"models/yolo26/models/{folder}/{model}_{folder}.espdl", YOLO + "#L26-L52"
    stem = model
    if model.startswith("espdet_pico_"):
        stem = model.removesuffix("_s8")
    elif component == "hand_gesture_recognition":
        require(model == "mobilenetv2_0_5_s8_v1", model)
        stem = "mobilenetv2_0_5_128_128_gesture"
    elif component == "human_face_recognition":
        stem = "human_face_feat_" + model
    elif component == "person_reid":
        stem = "person_reid_feat_" + model
    elif component in (
        "coco_detect",
        "coco_pose",
        "coco_seg",
        "human_face_detect",
        "imagenet_cls",
        "pedestrian_detect",
    ):
        stem = component + "_" + model
    (pos,) = [i for i, line in enumerate(cmake) if "/models/" + folder + ")" in line]
    begin = max(i for i in range(max(0, pos - 5), pos) if f'"esp32{chip}"' in cmake[i])
    filename = stem + ".espdl"
    require(any("/" + filename in line for line in cmake), filename)
    return (
        f"models/{component}/models/{folder}/{filename}",
        f"models/{component}/CMakeLists.txt#L{begin + 1}-L{pos + 1}",
    )


def microseconds(ms):
    if ms == "":
        return ""
    us = Decimal(ms) * 1000
    require(us >= 0 and us == int(us), f"Invalid time {ms}")
    return int(us)


def timing(pre, model, post):
    require(Decimal(model) > 0, "Expected positive model time")
    return dict(
        unit="ms",
        preprocess=pre,
        inference=model,
        postprocess=post,
        preprocess_us=microseconds(pre),
        inference_us=microseconds(model),
        postprocess_us=microseconds(post),
    )


def standard(component, texts):
    source = f"models/{component}/README.md"
    lines = texts[source]
    cmake = texts[f"models/{component}/CMakeLists.txt"]
    (config_line,) = [i for i, line in enumerate(lines, 1) if line.startswith(">") and "MHz" in line]
    config = lines[config_line - 1]
    metrics = {}
    if component in ("human_face_recognition", "speaker_verification"):
        column = "TAR@FAR" if component == "human_face_recognition" else "EER"
        metrics = {next(iter(r.values())): (i, r) for i, r in table(lines, column)}
    for line, raw in table(lines, "model(ms)"):
        tag, _, mode = raw["name"].partition(" ")
        model, chip = tag.rsplit("_", 1)
        target = CHIPS[chip]
        path, mapping = model_file(component, model, chip, cmake)
        hw = config.split(target + ": ")[1].split(".")[0]
        l2 = re.search(r"L2 cache (\d+ KB)", hw)
        size = re.search(r"PSRAM (\d+) MB", hw)
        setting = mode.strip("()") or raw.get("L2 cache", "")
        row = dict(
            path=path,
            target=target,
            model=model,
            setting=setting,
            component=component,
            **timing(raw["preprocess(ms)"], raw["model(ms)"], raw["postprocess(ms)"]),
            input=next((v for k, v in raw.items() if k.startswith("input")), ""),
            cpu_mhz=re.search(r"CPU (\d+) MHz", hw)[1],
            psram_mhz=re.search(r"PSRAM .*?(\d+) MHz", hw)[1],
            flash_mb=raw.get("Flash(MB)", ""),
            psram_mb=raw.get("PSRAM(MB)", size[1] if size else ""),
            l2=raw.get("L2 cache", l2[1] if l2 else ""),
            config=hw,
            precision_note="int8" if "int8" in config else "",
            optimizer="CONFIG_COMPILER_OPTIMIZATION_PERF"
            if "CONFIG_COMPILER_OPTIMIZATION_PERF" in config
            else "",
            metric="",
            accuracy="",
            metric2="",
            accuracy2="",
            metric_scope="",
            source=f"{source}#L{line}",
            config_source=f"{source}#L{config_line}",
            mapping_source=mapping,
            metric_source="",
            notes="",
        )
        for key, value in raw.items():
            if ("mAP" in key or "Prec@" in key) and value != "/":
                suffix = "2" if row["metric"] else ""
                row["metric" + suffix] = key
                row["accuracy" + suffix] = value.split("(")[0]
                row["metric_scope"] = "MSR+MNP" if model.startswith("mnp_") else "model_target"
                row["metric_source"] = row["source"]
        if metrics:
            j, metric = metrics[model]
            key, value = list(metric.items())[-1]
            row.update(
                metric=key,
                accuracy=value,
                metric_source=f"{source}#L{j}",
                metric_scope="model",
                dataset=metric.get("dataset", ""),
                params_m=metric.get("Params(M)", ""),
                gflops=metric.get("GFLOPs", ""),
            )
        if component == "pp_ocr_v6":
            row["notes"] = (
                "one detection per image"
                if "_det_" in model
                else ("single crop, widest line (415 px)" if "640" in model else "one short text line")
            )
        elif component == "coco_pose":
            row["notes"] = "QAT" if model.endswith("v2") else "default 8-bit quantization"
        elif component == "human_face_detect" and model.startswith(("msr_", "mnp_")):
            row["notes"] = "MSR first stage" if model.startswith("msr") else "one MNP per MSR candidate"
        elif component == "hand_gesture_recognition":
            row["notes"] = "preprocessing measured on full gesture.jpg"
        elif component == "imagenet_cls" and chip == "s31":
            row["notes"] = "SIMD on one core only"
        yield row


def doanet():
    # Reviewed records from the pinned RESULTS.md blob. These are measured
    # model times, not first-output wall times or estimates from CPU duty.
    for chip, line, delay, frontend, wall, mae, duty, config in (
        ("p4", 268, "111.141", "4.344", "127.805", "2.431", "18.139%", "400 MHz, PSRAM 250 MHz"),
        ("s3", 278, "343.542", "", "386.069", "2.306", "54.697%", "240 MHz, octal PSRAM 8 MiB 80 MHz"),
        ("s31", 298, "241.042", "", "273.723", "2.431", "38.944%", "320 MHz, octal PSRAM 16 MiB 200 MHz"),
        ("p4", 392, "111.372", "3.927", "120.748", "2.431", "18.112%", ""),
    ):
        model = "doanet_int16_no_stft_streaming_mf1536"
        final = line == 392
        yield dict(
            path=f"models/doanet/models/esp32{chip}/{model}.espdl",
            target=CHIPS[chip],
            model=model,
            setting="interval 6, " + ("MR382 final" if final else "production comparison"),
            component="doanet",
            **timing(frontend, delay, ""),
            input="1*4*514*9 + 1*4*128 INT16",
            cpu_mhz=config.split(" ")[0],
            psram_mhz=config.split(" ")[-2] if config else "",
            config=config,
            precision_note="INT16",
            metric="MAE (degrees)",
            accuracy=mae,
            metric2="hit rate within 10 / 20 degrees",
            accuracy2="100% / 100%",
            metric_scope="72 sparse outputs",
            first_output_ms=wall,
            audio_duty=duty,
            source=f"{DOA}#L{line}",
            config_source=f"{DOA}#L{388 if final else line - 6}",
            mapping_source="models/doanet/README.md#L9-L17",
            metric_source=f"{DOA}#L{388 if final else line - 2}",
            notes="6 x 96 ms, streaming, model only. P4 frontend and first output in lines 393 to 394"
            if chip == "p4"
            else "6 x 96 ms, streaming, model only",
        )


def generate(work):
    packages, texts = sources(work)
    rows = list(doanet())
    for component in sorted({p.split("/")[1] for p in packages} - {"doanet"}):
        rows.extend(standard(component, texts))
    require({r["path"] for r in rows} == packages, "Model mapping incomplete")

    def key(r):
        return r["path"], r["target"], r["setting"]

    require(len({key(r) for r in rows}) == len(rows), "Duplicate timing key")
    for r in rows:
        r["commit"] = COMMIT
    return sorted(rows, key=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work/espdl")
    parser.add_argument("--check", action="store_true", help="Compare with the archived CSV without writing.")
    args = parser.parse_args()
    rows = generate(args.work)
    out = io.StringIO()
    columns = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.check:
        require(REPORT.read_text(encoding="utf-8") == out.getvalue(), "espdl_public.csv differs")
    else:
        REPORT.write_bytes(out.getvalue().encode())
    print(f"{len(rows)} published timings covering {len({r['path'] for r in rows})} files")


if __name__ == "__main__":
    main()
