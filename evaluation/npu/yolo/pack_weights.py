"""Pack a matching custom INT8 detector, with BN folded, in OC4 SDRAM order."""
import argparse
import json
from pathlib import Path
import struct

from compile_yolo import BASE, Detector


def interleave(ohwi, co, depth):
    """[out, kernel_y, kernel_x, in] -> [out//4, K, 4]. DW uses in=1."""
    if len(ohwi) != co*depth or co%4:
        raise ValueError("bad OC4 tensor size")
    out = bytearray(len(ohwi))
    for i in range(co):
        a = (i//4)*depth*4 + i%4
        out[a:a+4*depth:4] = ohwi[i*depth:(i+1)*depth]
    return out


def pack(cmd, folder, rgbx):
    meta = json.loads(cmd.with_suffix(".json").read_text())
    blob, expected = Detector(meta["version"], meta["size"], meta["alpha"], meta["classes"],
                              meta.get("fused3", False), meta.get("pin_input", False),
                              meta.get("fuse_silu", False)).pack()
    if cmd.read_bytes() != blob or meta["nodes"] != expected["nodes"]:
        raise ValueError("regenerate cmd and metadata with compile_yolo.py")
    if len(rgbx) != meta["size"]**2*4:
        raise ValueError("expected signed INT8 RGBx with four bytes per pixel")
    params = bytearray()
    for n in meta["nodes"]:
        if not n["w"]:
            continue
        name, co = n["name"], n["co"]
        k = (n["q"]-n["w"])//co
        weights = (folder/(name+".i8")).read_bytes()
        q = (folder/(name+".q")).read_bytes()
        logical = co
        if name.endswith(".anchor"):
            logical = 3*(5+meta["classes"])
        elif name.endswith(".cls"):
            logical = meta["classes"]
        if len(q) != logical*12 or len(weights) != logical*k:
            raise ValueError(f"{name}: need {logical} x {k} INT8 and {logical} qparam records")
        # Keep all accumulations and scaled results representable in the C reference.
        for bias, mul, shift in struct.iter_unpack("<iII", q):
            bound = abs(bias)+16384*k
            if (shift > 31 or max(bound, mul) >= 2**31 or
                    bound*mul > (2**31-1)<<shift):
                raise ValueError(f"{name}: invalid or overflowing quantization record")
        assert BASE+len(params) == n["w"]
        params.extend(interleave(weights+bytes((co-logical)*k), co, k))
        params.extend(q+bytes((co-logical)*12))
    assert len(params) == meta["params"]
    Path(str(cmd)+".params").write_bytes(params)
    Path(str(cmd)+".rgbx").write_bytes(rgbx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", type=Path)
    ap.add_argument("folder", type=Path, help="one <name>.i8 and <name>.q per weighted node")
    ap.add_argument("rgbx", type=Path)
    args = ap.parse_args()
    pack(args.cmd, args.folder, args.rgbx.read_bytes())
