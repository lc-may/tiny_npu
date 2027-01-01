"""Extract the geometry and addresses of the *measured* P7 programs.

No imports from the v1 compiler, model or SDK. Only the opcodes seen in the
five benchmark streams are implemented here. Fail closed on all other shapes
or flags that would require different traffic accounting.
"""

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import struct
import zlib


ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = ROOT / "evaluation/npu/v2/perf"
MODELS = ("vww", "resnet8", "mbv2", "lite0", "kws")
OPCODES = {1: "RGB", 2: "PW", 3: "DW", 4: "ADD", 6: "GAP", 7: "FC",
           14: "DENSE", 17: "DW5", 20: "SOFTMAX"}
DESC = struct.Struct("<6I6H4B6bH4I")


def ceildiv(n, d):
    return (n + d - 1) // d


def align(n, d=4):
    return ceildiv(n, d) * d


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@dataclass(frozen=True)
class Layer:
    model: str
    index: int
    cmd_sha256: str
    v20_cmd_B: int
    op: str
    ih: int
    iw: int
    ci: int
    co: int
    oh: int
    ow: int
    kh: int
    kw: int
    sy: int
    sx: int
    dy: int
    dx: int
    top: int
    bottom: int
    left: int
    right: int
    explicit: int
    residual: int
    clip: int
    x: int
    rhs: int
    y: int
    weight: int
    quant: int

    @property
    def dw(self):
        return self.op in ("DW", "DW5")

    @property
    def vector(self):
        return self.op in ("ADD", "GAP", "SOFTMAX")

    @property
    def k(self):
        return self.kw * self.kh * (1 if self.dw else self.ci)

    @property
    def positions(self):
        return self.oh * self.ow

    @property
    def x_bytes(self):
        return self.ih * self.iw * align(self.ci)

    @property
    def y_bytes(self):
        return self.positions * align(self.co)

    @property
    def macs(self):
        return 0 if self.vector else self.positions * self.co * self.k

    def validate(self):
        if self.op not in OPCODES.values() or min(self.ih, self.iw, self.ci,
                self.oh, self.ow, self.co, self.kh, self.kw, self.sx, self.sy, self.dx, self.dy) < 1:
            raise ValueError(f"Invalid geometry {self}")
        if self.dw and self.ci != self.co:
            raise ValueError(f"Depth multiplier must equal one {self}")
        if self.op == "DENSE" and not self.explicit and self.ci > 140:
            raise ValueError("P7 wide DENSE traffic is outside this benchmark")
        if not self.vector:
            oh = (self.ih + self.top + self.bottom - 1 - self.dy*(self.kh-1)) // self.sy + 1
            ow = (self.iw + self.left + self.right - 1 - self.dx*(self.kw-1)) // self.sx + 1
            if (oh, ow) != (self.oh, self.ow):
                raise ValueError(f"Invalid window {self}")


def decode(model, data):
    sha = hashlib.sha256(data).hexdigest()
    previous = (0,) * 16
    for index, row in enumerate(DESC.iter_unpack(data)):
        # Independent count of v2.0 SET24/SET32, LAUNCH and terminal END.
        regs = struct.unpack_from("<16I", data, index * DESC.size)
        words = 1 + ((index+1) * DESC.size == len(data))
        for i in range(1, 16):
            if regs[i] != previous[i]:
                words += 1 + (regs[i] >> 24 != (0x30 if i <= 5 else 0))
        previous = regs
        cmd, x, rhs, y, weight, quant, ih, iw, ci, co, oh, ow, top, bottom, left, right = row[:16]
        if cmd >> 24 != 1 or cmd & 0x00FCEC00 or cmd & 255 not in OPCODES:
            raise ValueError(f"Unsupported v1 header {cmd:#x} at {model}/{index}")
        op = OPCODES[cmd & 255]
        sy = sx = (cmd >> 16) & 3
        kh = kw = {"RGB": 3, "DENSE": 3, "DW": 3, "DW5": 5}.get(op, 1)
        dx = dy = 1
        explicit = (cmd >> 12) & 1
        param = row[22]
        if explicit:
            if op not in ("DENSE", "DW") or param >> 11:
                raise ValueError(f"Unsupported window in {model}/{index}")
            kw, kh = 1 + (param & 15), 1 + ((param >> 4) & 15)
            sx, dx, dy = (1 + ((param >> bit) & 1) for bit in (8, 9, 10))
        elif param:
            raise ValueError(f"Unexpected window in {model}/{index}")
        layer = Layer(model, index, sha, words*4, op, ih, iw, ci, co, oh, ow, kh, kw, sy, sx, dy, dx,
                      top, bottom, left, right, explicit, (cmd >> 9) & 1, (cmd >> 8) & 1,
                      x, rhs, y, weight, quant)
        layer.validate()
        yield layer


def extract(work, model, board):
    """Select every plan case ending in __p7, checked against actual board runs."""
    base = work / f"p7_{model}"
    plan = json.loads((base / "plan.json").read_bytes())
    # Vision plans upload the shared constants only on the first base run.
    # Every KWS case instead supplies its own packed parameter image.
    cases = []
    params = {}
    for case in plan["cases"]:
        params.update({k: case[k] for k in ("params", "params2") if k in case})
        if case["name"].endswith("__p7"):
            cases.append({**case, **params})
    measured = {row["case"] for row in board}
    if not cases or len(cases) != len(measured) or {c["name"] for c in cases} != measured:
        raise ValueError(f"{model} P7 plan/board case mismatch")
    stream = None
    checked = set()
    for case in cases:
        for key in ("image", "params", "params2"):
            if key == "params2" and key not in case:
                continue
            blob = case.get(key)
            if not blob or Path(blob["file"]).name != blob["file"]:
                raise ValueError(f"Missing or invalid {key} for {case['name']}")
            identity = (blob["file"], blob["length"], blob["crc"])
            if identity not in checked:
                raw = (base / blob["file"]).read_bytes()
                if len(raw) != blob["length"] or zlib.crc32(raw) != blob["crc"]:
                    raise ValueError(f"{blob['file']} length or CRC mismatch")
                checked.add(identity)
        desc = case["cmd"]
        if desc["file"] != case["name"] + ".cmd" or Path(desc["file"]).name != desc["file"]:
            raise ValueError(f"Unexpected command filename {desc['file']}")
        data = (base / desc["file"]).read_bytes()
        if (zlib.crc32(data) != desc["crc"] or len(data) != desc["length"]
                or len(data) != case["count"] * DESC.size):
            raise ValueError(f"{desc['file']} length or CRC mismatch")
        for row in board:
            if row["case"] != case["name"]:
                continue
            if (row["cmd_sha256"] != hashlib.sha256(data).hexdigest()
                    or int(row["input_crc32"], 16) != case["image"]["crc"]
                    or int(row["input_bytes"]) != case["image"]["length"]
                    or int(row["reads"]) != case["read_words"]
                    or int(row["writes"]) != case["write_words"]):
                raise ValueError(f"{desc['file']} does not match board run")
        if stream is not None and data != stream:
            raise ValueError(f"Different programs across samples in {model}")
        stream = data
    layers = list(decode(model, stream))
    for case in cases:
        if case["image"]["length"] != layers[0].x_bytes:
            raise ValueError(f"{case['name']} unexpected first-layer input layout")
        regions = []
        for key in ("params", "params2"):
            if key in case:
                start = 0x30000000 + case[key]["offset"]
                regions.append((start, start + case[key]["length"]))
        for a in layers:
            if a.op == "SOFTMAX":
                spans = [(a.weight, 1024)]
            elif a.vector:
                spans = []
            else:
                spans = [(a.weight, align(a.co)*a.k), (a.quant, align(a.co)*12)]
            if not any(all(lo <= addr and addr+size <= hi for addr, size in spans)
                       for lo, hi in regions):
                raise ValueError(f"{case['name']}/{a.index} uses out-of-package parameters")
    from ..isa import encode
    if sum(a.v20_cmd_B for a in layers) != len(encode(stream)):
        raise ValueError(f"{model} mismatched v2.0 command size")
    return layers


def replay(path):
    layers = {model: [] for model in MODELS}
    for row in read_csv(path):
        layer = Layer(**{k: v if k in ("model", "cmd_sha256", "op") else int(v)
                         for k, v in row.items()})
        layer.validate()
        if layer.index != len(layers[layer.model]):
            raise ValueError(f"Out-of-order layer {layer}")
        layers[layer.model].append(layer)
    return layers


def as_rows(networks):
    return [asdict(layer) for model in MODELS for layer in networks[model]]
