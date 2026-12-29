"""Host decoder for three NHWC4 heads dumped by the TinyNPU RTL testbench."""
import argparse
import hashlib
import json
from math import exp, isfinite
from pathlib import Path

BASE = 0x30000000


def sigmoid(x):
    z = exp(-abs(x))
    return 1/(1+z) if x >= 0 else z/(1+z)


def dfl(logits):
    """Expectation over one 16-bin distance distribution."""
    peak = max(logits)
    weights = [exp(x-peak) for x in logits]
    return sum(i*w for i, w in enumerate(weights))/sum(weights)


def proposals(v, nc, head, raw, threshold):
    s, h, ch, q = (head[k] for k in ("stride", "h", "channels", "scale"))
    expected = (5+nc)*3 if v == 5 else 64+nc
    if (len(raw) != h*h*ch or ch != (expected+3)//4*4 or
            not isfinite(q) or q <= 0):
        raise ValueError("invalid head layout or scale")
    data = memoryview(raw).cast("b")
    size = h*s
    for p in range(h*h):
        gy, gx = divmod(p, h)
        for a in range(3 if v == 5 else 1):
            start = p*ch+a*(nc+5)
            offset = start+(5 if v == 5 else 64)
            cls = max(range(nc), key=lambda j: data[offset+j])
            score = sigmoid(data[offset+cls]*q)
            if v == 5:
                score *= sigmoid(data[start+4]*q)
            if score < threshold:
                continue
            if v == 5:
                tx, ty, tw, th = [sigmoid(data[start+i]*q) for i in range(4)]
                x = (gx+tx*2-.5)*s
                y = (gy+ty*2-.5)*s
                aw, ah = head["anchors"][a]
                w, bh = (2*tw)**2*aw, (2*th)**2*ah
                box = (x-w/2, y-bh/2, x+w/2, y+bh/2)
            else:
                x, y = gx+.5, gy+.5
                l, t, r, b = [dfl([data[start+i*16+j]*q for j in range(16)]) for i in range(4)]
                box = ((x-l)*s, (y-t)*s, (x+r)*s, (y+b)*s)
            box = [min(size, max(0, v)) for v in box]
            if box[0] < box[2] and box[1] < box[3]:
                yield dict(cls=cls, score=score, xyxy=box, stride=s)


def iou(a, b):
    w = max(0, min(a[2], b[2])-max(a[0], b[0]))
    h = max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h
    return w*h/union if union > 0 else 0


def nms(candidates, threshold, limit):
    keep = []
    for cur in sorted(candidates, key=lambda d: -d["score"]):
        if any(d["cls"] == cur["cls"] and iou(d["xyxy"], cur["xyxy"]) > threshold
               for d in keep):
            continue
        keep.append(cur)
        if len(keep) == limit:
            break
    return keep


def decode(path, conf=.25, overlap=.45, limit=100):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    v, nc = meta["version"], meta["classes"]
    if v not in (5, 8, 11) or nc < 1 or [h["stride"] for h in meta["heads"]] != [8, 16, 32]:
        raise ValueError("invalid detector metadata")
    if not (0 <= conf <= 1 and 0 <= overlap <= 1 and limit > 0):
        raise ValueError("invalid postprocessing thresholds")
    sdram = Path(str(path)+".sdram").read_bytes()
    if len(sdram) != 8 << 20 or sdram[0x750000:0x750000+path.stat().st_size] != path.read_bytes():
        raise ValueError("SDRAM dump does not match the descriptor list")
    candidates = []
    digest = hashlib.sha256()
    for head in meta["heads"]:
        p = head["address"]-BASE
        if p < 0 or head["h"]*head["stride"] != meta["size"]:
            raise ValueError("invalid feature map")
        raw = sdram[p:p+head["h"]**2*head["channels"]]
        digest.update(raw)
        candidates.extend(proposals(v, nc, head, raw, conf))
    keep = nms(candidates, overlap, limit)
    count, total, clocks, reads, writes = map(int, Path(str(path)+".stats").read_text().split())
    if count != len(meta["nodes"]) or total != sum(n["bytes"] for n in meta["nodes"]):
        raise ValueError("simulation statistics do not match graph")
    result = dict(model=path.stem, version=v, classes=nc, size=meta["size"], alpha=meta["alpha"],
                  ops=count, compared_bytes=total, mac=meta["mac"], params=meta["params"],
                  peak_live=meta["peak_live"], clocks=clocks, ms_at_54MHz=round(clocks/54000, 3),
                  read_words=reads, write_words=writes, heads_sha256=digest.hexdigest(),
                  conf=conf, iou=overlap, candidates=len(candidates), kept=len(keep), detections=keep)
    path.with_suffix(".detections.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("commands", type=Path, nargs="+")
    ap.add_argument("--conf", type=float, default=.25)
    ap.add_argument("--iou", type=float, default=.45)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    rows = []
    for path in args.commands:
        r = decode(path, args.conf, args.iou, args.limit)
        print(f"{path.stem} {r['ms_at_54MHz']} ms (54MHz sim) "
              f"{r['candidates']} candidates -> {r['kept']} after NMS")
        del r["detections"]
        rows.append(r)
    if args.csv:
        import csv
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
