"""Check staged package replay, dynamic inputs, corrupt packets and pure fallback."""

import tempfile
from pathlib import Path

import numpy as np

from tools.tinynpu.v2.espdl import compiler, segments, staged

from .staged import ROOT, models


def rejects(action):
    try:
        action()
    except (ValueError, compiler.Unsupported):
        return
    raise AssertionError("Expected validation failure")


def main():
    root = ROOT / "work/espdl/upstream"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        src = root / models("tdnn")[0][1]["path"]
        folder = out / "tdnn"
        info = staged.compile_file(src, folder, example_root=root, policy="uart")
        assert info["count"] == 5
        x = np.load(folder / "input.npy", allow_pickle=False)
        ref = staged.infer(folder)
        changed = staged.infer(folder, np.zeros_like(x), check=True)
        assert staged.digest(ref) != staged.digest(changed)
        rejects(lambda: staged.infer(folder, x.astype(np.float32)))
        rejects(lambda: staged.infer(folder, x[:, :1]))

        def corrupt(program, image):
            raw = segments.c_run(program, image)
            return bytes([raw[0] ^ 1]) + raw[1:]

        rejects(lambda: staged.infer(folder, run=corrupt, check=True))
        cmd = next(folder.glob("*.cmd"))
        cmd.write_bytes(cmd.read_bytes()[:-4])
        rejects(lambda: staged.inspect_staged(folder))
        single = next((root / "models/human_face_detect/models/p4").glob("*mnp*.espdl"))
        pure = staged.compile_file(single, out / "pure", example_root=root)
        assert pure["format"] == "npu_v2"
        for path in (root / "models/doanet/models").glob("*/*.espdl"):
            rejects(lambda path=path: staged.compile_file(path, out / "doanet"))
            assert not (out / "doanet").exists()
    print("PASS staged package, changed input, corrupt return, invalid packet, pure and streaming branches")


if __name__ == "__main__":
    main()
