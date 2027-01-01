"""Validate the observed 32-lane run against the software model and counters."""
import argparse
import csv
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work/rtl_trace/npu"
DWPW = ROOT / "work/dw_pw/npu"
MODEL = ROOT / "evaluation/npu/yolo/ped035"
GROUPS = {
    "input": "XREQ XWAIT PAD PATCH PATCH_WAIT PATCH_STEP",
    "weights": "WREQ WWAIT QREQ QWAIT",
    "dot": "DOT",
    "post": "POST DRAIN",
    "skip": "RREQ RWAIT JOIN JOIN_WAIT",
    "output": "YREQ YWAIT",
    "route": "ROUTE_WAIT",
}


def table(name, directory=OUT):
    with (directory/name).open() as f:
        return list(csv.DictReader(f))


def rows(dw_pw=False):
    sv = (ROOT/"rtl/npu/v1/tn_engine.sv").read_text()
    ids = {name: int(index) for block in re.findall(r"localparam \[5:0\] ([^;]+);", sv)
           for name, index in re.findall(r"([A-Z0-9_]+)=(\d+)", block)}
    groups = {k: [ids[s] for s in g.split()] for k, g in GROUPS.items()}
    if dw_pw:
        sys.path.insert(0, str(ROOT / "evaluation/npu/operators"))
        from program import graph, lower
        directory = DWPW
        tests = [("ped", json.loads((DWPW/"v5_224_a0.35_c1_f3_pin_silu.json").read_text())["nodes"]),
                 ("full", lower(graph((224, 1., 1000)), "fused"))]
    else:
        directory = OUT
        tests = [("ped", json.loads((MODEL/"ped.json").read_text())["nodes"]),
                 ("base", json.loads((OUT/"v5_224_a0.35_c1_pin.json").read_text())["nodes"])]
        data = table("states.csv")
        assert len(data) == sum(len(nodes) for _, nodes in tests)
    heads = []
    for variant, nodes in tests:
        count = len(nodes)
        stats = list(map(int, (directory/(variant+".cmd.stats")).read_text().split()))
        selected = table(variant+".csv", directory) if dw_pw else [r for r in data if int(r["count"]) == count]
        assert len(selected) == count and all(int(r["count"]) == count for r in selected)
        elapsed = read = written = 0
        for i, (r, n) in enumerate(zip(selected, nodes)):
            assert int(r["index"]) == i and int(r["checks"]) == 1
            bins = list(map(int, r["state_histogram"].split()))
            assert len(bins) == 64 and bins[ids["DONE"]] >= 1 and not bins[ids["ERROR"]]
            group = {key: sum(bins[j] for j in indexes) for key, indexes in groups.items()}
            group["other"] = sum(bins)-sum(group.values())
            front = int(r["fetch"])+1
            clocks = front+sum(bins)
            elapsed += clocks
            read += int(r["reads"])
            written += int(r["writes"])
            assert int(r["writes"]) == n["ho"]**2 * ((n["co"]+3)//4)
            if n["op"] == "DENSE3":
                # All ped035 input rows fit the 128-word line cache. Only
                # weights and qparams are fetched again for a second tile.
                assert n["h"]*n["ci"]//4 <= 128
                assert int(r["reads"]) == (n["h"]**2*n["ci"]//4 +
                    int(r["tiles"])*(9*n["ci"]+12)*(n["co"]//4))
            elif n["op"] == "DW":
                assert group["dot"] == n["ho"]*((n["ho"]+3)//4)*(n["co"]//4)*9
            elif n["op"] == "PW":
                assert group["dot"] == ((n["ho"]**2+3)//4)*(n["co"]//4)*(n["ci"]//2)
            yield dict(variant=variant, index=i, name=n["name"], op=n["op"], fusion=n["post"],
                       clocks=clocks, front=front, **group, read_words=r["reads"],
                       write_words=r["writes"], tiles=r["tiles"], pad_words=r["pad_words"])
        assert stats == [count, 4*written, elapsed, read, written]
        print(variant, "PASS counters", stats)
        if dw_pw:
            continue
        image = (OUT/(variant+".cmd.sdram")).read_bytes()
        assert image[0x390000:0x390000+224*224*4] == (OUT/(variant+".cmd.rgbx")).read_bytes()
        heads.append([image[n["ya"]-0x30000000:n["ya"]-0x30000000+n["bytes"]] for n in nodes[-3:]])
    if not dw_pw:
        assert heads[0] == heads[1]


def signed(word):
    return struct.unpack("<4b", int(word, 16).to_bytes(4, "little"))


def first_pixel():
    nodes = json.loads((MODEL/"ped.json").read_text())["nodes"]
    params = (MODEL/"ped.cmd.params").read_bytes()
    events, samples = table("events.csv"), table("first_group.csv")
    for idx in (3, 8, 77, 97):
        n = nodes[idx]
        mac = [r for r in samples if int(r["index"]) == idx and int(r["mac_valid"])]
        ev = [r for r in events if int(r["index"]) == idx]
        x, w = [], []
        for r in mac:
            ch = int(r["channel"])
            x.extend(signed(r["xrow0"])[ch:ch+2])
            w.extend((signed(r["w_even"]), signed(r["w_odd"])))
        assert len(x) == (9 if n["op"] == "DENSE3" else 1)*n["ci"]
        out = []
        for j in range(4):
            acc = sum(a*b[j] for a, b in zip(x, w))
            assert acc == int(ev[j]["acc"])
            bias, mul, shift = struct.unpack_from("<iII", params, n["q"]-0x30000000+12*j)
            p = (acc+bias)*mul
            scaled = (1 if p >= 0 else -1)*(((abs(p)<<1)+(1<<shift)) >> (shift+1))
            assert int(ev[j+5]["scaled"]) == scaled and int(ev[j+5]["tag"]) == j
            lo, hi = (0, 96) if n["post"] == "RELU6" else (-128, 127)
            mid = max(lo, min(hi, scaled))
            assert int(ev[j+7]["packed_byte"]) == mid and int(ev[j+7]["packed_tag"]) == j
            if n["post"] == "ADD":
                rhs = signed(next(r for r in ev if int(r["state"]) == 33)["rhs"])
                mid = max(-128, min(127, mid+rhs[j]))
            out.append(mid)
        first = next(r for r in ev if int(r["write"]))
        assert tuple(out) == signed(first["data"])
        assert int(first["addr"], 16)*4+0x30000000 == n["ya"]
        print(f"#{idx} PASS first four outputs", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dw-pw", action="store_true", help="Check the fused detector and synthetic classifier")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions for trace validation")
    profile = list(rows(args.dw_pw))
    if not args.dw_pw:
        first_pixel()
    directory = DWPW if args.dw_pw else OUT
    with (directory/"profile.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, profile[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(profile)
