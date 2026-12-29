"""Lower the five analytical MobileNetV2 graphs to the v1 operator ABI.
Use synthetic scales for functional tests. This is not a trained model exporter.
"""
import json
import struct
import sys
from collections import Counter
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model import layers, MODELS, BW, F, EFF, save

WORK = HERE.parents[2] / "work/npu_ops/vectors"
OP = {"CONV3": 1, "PW": 2, "DW": 3, "ADD": 4, "RELU6": 5, "GAP": 6, "FC": 7}
BASE, LIST = 0x30000000, 0x30750000
SLOTS = [0x30390000, 0x304d0000, 0x30610000]
MODES = ("explicit", "clip", "fused")


def graph(args):
    """Return an SSA graph. Each logical output gets a unique tensor ID."""
    nodes = []
    tensor = 0
    block = None
    weights = BASE

    def add(name, op, h, ci, ho, co, step=1, rhs=None, params=0, mac=0, traffic=0, order="-"):
        nonlocal tensor, weights
        xz = nodes[-1]["zy"] if nodes else -5
        yz = xz if op in ("GAP", "RELU6") else (5 if name.endswith("project")
                                              else -7 if op == "ADD" else -3)
        w = weights if params else 0
        q = w + params - 12 * ((co + 3) // 4 * 4) if w else 0
        weights += params
        nodes.append(dict(name=name, op=op, x=tensor, rhs=rhs, y=tensor+1,
                          h=h, ci=ci, ho=ho, co=co, step=step, w=w, q=q,
                          zx=xz, zm=xz if op=="ADD" else yz, zy=yz,
                          zr=nodes[rhs-1]["zy"] if rhs else 0,
                          params=params, mac=mac, traffic=traffic, order=order,
                          post="none"))
        tensor += 1

    for r in layers(*args):
        name = r["layer"]
        scope = name.rsplit(".", 1)[0]
        if scope != block:
            block, residual = scope, tensor
        op = "CONV3" if r["op"] == "STEM" else r["op"]
        ho, co = r["hout"], r["cout"]
        step = 1 if op == "GAP" else r["stride"]
        add(name, op, r["hin"], r["cin"], ho, co, step=step, params=r["params_B"],
            mac=r["mac"], traffic=r["traffic_B"]-r["skip_B"], order=r["order"])
        if op in ("CONV3", "DW") or name.endswith("expand") or name=="head":
            add(name+".relu6", "RELU6", ho, co, ho, co, traffic=2*r["y_B"])
        if r["skip_B"]:
            assert residual > 0 and r["skip_B"] == r["y_B"]
            add(scope+".add", "ADD", ho, co, ho, co, rhs=residual, traffic=3*r["y_B"])
    assert weights <= SLOTS[0]
    return nodes


def lower(nodes, mode):
    """Fuse only a single-consumer intermediate. Preserve its INT8 rounding."""
    uses = Counter(t for n in nodes for t in (n["x"], n["rhs"]) if t is not None)
    result = []
    i = 0
    while i < len(nodes):
        n = nodes[i].copy()
        if mode != "explicit" and i+1 < len(nodes) and uses[n["y"]] == 1:
            tail = nodes[i+1]
            clip = n["op"] in ("PW","DW","CONV3") and tail["op"] == "RELU6"
            add = mode == "fused" and n["op"] == "PW" and tail["op"] == "ADD"
            if (clip or add) and tail["x"] == n["y"]:
                n.update(post=tail["op"], y=tail["y"], zy=tail["zy"],
                         rhs=tail["rhs"], zr=tail["zr"])
                if add:
                    n["traffic"] += tail["traffic"] // 3
                i += 1
        result.append(n)
        i += 1
    return result


def pack8(*v):
    return sum((b & 255) << (8*i) for i,b in enumerate(v))


def emit(nodes):
    shapes = {0:(nodes[0]["h"],nodes[0]["ci"])}
    live = {0:SLOTS[0]}
    uses = Counter(t for n in nodes for t in (n["x"],n["rhs"]) if t is not None)
    for n in nodes:
        x, rhs, y = n["x"], n["rhs"], n["y"]
        h, ci, ho, co = n["h"], n["ci"], n["ho"], n["co"]
        op, post, s = n["op"], n["post"], n["step"]
        assert shapes[x] == (h,ci) and max(h*h*((ci+3)//4),ho*ho*((co+3)//4))*4 <= 0x140000
        if rhs is not None:
            assert shapes[rhs] == (ho,co)
        shapes[y] = (ho,co)
        live[y] = next(slot for slot in SLOTS if slot not in live.values())
        xa, ra, ya = live[x], live.get(rhs,0), live[y]
        for t in (x,rhs):
            if t is not None:
                uses[t] -= 1
                if not uses[t]:
                    del live[t]
        pad = 0x01010101 if op in ("CONV3","DW") else 0
        flags = {"none":0, "RELU6":1, "ADD":2}[post]
        lo,hi = (-3,93) if post=="RELU6" or op=="RELU6" else (-128,127)
        # Test ADD scales are 3/4 and 5/8. GAP encodes a reduction, no stride.
        scales = [3,2,5,3] if ra else [0]*4
        words = [0x01000000 | s<<16 | flags<<8 | OP[op], xa, ra, ya, n["w"], n["q"],
                 h | h<<16, ci | co<<16, ho | ho<<16, pad,
                 pack8(n["zx"],n["zm"],n["zr"],n["zy"]), pack8(lo,hi), *scales]
        p, c4 = ho*ho, ceil(co/4)
        if op in ("PW","CONV3","FC"):
            k = 27 if op=="CONV3" else ci
            cycles = max(ceil(p/4)*c4*k, p*c4*4*(3 if post=="ADD" else 1))
        elif op=="DW":
            cycles = p*c4*9
        elif op=="ADD":
            cycles = p*c4*8
        elif op=="RELU6":
            cycles = p*c4
        else:
            cycles = h*h*c4 + co
        yield words, dict(layer=n["name"],op=op,post=post,x=x,rhs=rhs,y=y,
                          input=f"{h}x{h}x{ci}",output=f"{ho}x{ho}x{co}",stride=s,
                          x_addr=hex(xa),rhs_addr=hex(ra),y_addr=hex(ya),
                          weights=hex(n["w"]),qtable=hex(n["q"]),order=n["order"],
                          mac=n["mac"],data_B=n["traffic"],cycles=cycles)
    assert len(live)==1


def build():
    WORK.mkdir(parents=True, exist_ok=True)
    listing, summary, ui = [], [], []
    for args in MODELS:
        model = "%d_a%.2f_c%d" % args
        logical = graph(args)
        for mode in MODES:
            ops = lower(logical,mode)
            program, rows = zip(*emit(ops))
            assert len(program) == {"explicit":99,"clip":64,"fused":54}[mode]
            assert LIST + 64*len(program) <= 0x30800000
            # The descriptor reader serializes list reads before starting each op.
            setup = len(rows)*(64/BW + 1/F)
            t = [(r["cycles"]/(F*EFF), r["data_B"]/BW) for r in rows]
            traffic = sum(r["data_B"] for r in rows)
            if mode=="fused":
                baseline = layers(*args)
                assert [(r["cycles"],r["data_B"]) for r in rows] == [
                    (r["cycles16"],r["traffic_B"]) for r in baseline]
            summary.append(dict(model=model, mode=mode, commands=len(rows),
                                list_B=64*len(rows), data_B=traffic,
                                total_B=traffic+64*len(rows),
                                cycles=sum(r["cycles"] for r in rows),
                                overlap_ms=round(1000*(setup+sum(map(max,t))),3),
                                serial_ms=round(1000*(setup+sum(map(sum,t))),3)))
            listing.extend(dict(model=model,mode=mode,seq=i,**r) for i,r in enumerate(rows))
            ui.append(dict(summary[-1], rows=[
                [r["layer"],r["op"],r["post"],r["x"],r["rhs"],r["y"],r["input"],
                 r["output"],r["order"],r["mac"],r["data_B"],r["cycles"],d]
                for r,d in zip(rows,program)]))
            path = WORK/(model+"_"+mode)
            Path(str(path)+".cmd").write_bytes(b"".join(struct.pack("<16I",*d) for d in program))
            Path(str(path)+".hex").write_text("".join(f"{word:08x}\n" for d in program for word in d))
    save("operators/commands.csv", listing)
    save("operators/cost.csv", summary)
    template = (HERE / "explorer.html.in").read_text(encoding="utf-8")
    page = template.replace("__PROGRAMS__",json.dumps(ui,separators=(",",":")))
    reports = HERE.parent / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "npu_explorer.html").write_text(page,encoding="utf-8")
    print(f"Built {len(summary)} lists, {len(listing)} operators in {WORK}")


if __name__ == "__main__":
    build()
