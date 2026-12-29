"""End-to-end external weight test. Biases select just one P5 box, class 1."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from compile_yolo import Detector, WORK
from pack_weights import pack


def fixture(version, folder, fused=False):
    suffix = "_silu" if fused else ""
    cmd = folder/f"v{version}{suffix}.cmd"
    blob, meta = Detector(version, 32, .35, 2, fused3=fused, fuse_silu=fused).pack()
    cmd.write_bytes(blob)
    cmd.with_suffix(".json").write_text(json.dumps(meta))
    for n in meta["nodes"]:
        if not n["w"]:
            continue
        k = (n["q"]-n["w"])//n["co"]
        name = n["name"]
        bias = [0]*n["co"]
        # One 32x32 input gives one cell at stride 32. Suppress P3 and P4.
        high = name.startswith("detect.p5.")
        if name.endswith(".anchor"):
            bias = [0, 0, 0, 0, -128, -128, -128]*3
            if high:
                bias[4] = bias[6] = 96
        if name.endswith(".cls"):
            bias = [-128, 96 if high else -128]
        (folder/(name+".i8")).write_bytes(bytes(k*len(bias)))
        (folder/(name+".q")).write_bytes(b"".join(struct.pack("<iII", b, 1, 0) for b in bias))
    pack(cmd, folder, bytes(32*32*4))
    return cmd


def main():
    out = WORK/"packed"
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        cmds = [fixture(v, Path(tmp)) for v in (5, 8, 11)]
        if os.environ.get("TN_FUSE_SILU") == "1":
            cmds.extend(fixture(v, Path(tmp), fused=True) for v in (5, 8, 11))
        subprocess.run(["bash", "dv/run_npu.sh", *cmds], check=True,
                       cwd=WORK.parents[1], env=dict(os.environ, TN_YOLO="1", TN_PACKED="1",
                                                     TN_STREAM="1", TN_MAC32="1"))
        from decode import decode
        for cmd in cmds:
            result = decode(cmd)
            assert result["candidates"] == result["kept"] == 1
            d, = result["detections"]
            assert d["cls"] == 1 and d["score"] > .99 and d["stride"] == 32
            expected = [13.1, 13.75, 18.9, 18.25] if result["version"] == 5 else [0, 0, 32, 32]
            assert all(abs(x-y)<1e-5 for x, y in zip(d["xyxy"], expected))
            (out/f"{cmd.stem}.json").write_text(json.dumps(result, indent=2)+"\n")
            print(f"PASS packed {cmd.stem}: {d}")


if __name__ == "__main__":
    main()
