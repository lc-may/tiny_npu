"""Prepare held-out inputs and compare all instruction streams on CPU."""
from pathlib import Path
import json
import subprocess
import zlib
import zipfile

import numpy as np

from train_ped import ROOT, images, letterbox
from compile_yolo import Detector
from decode import iou, proposals, nms

CASES = [0, 1, 15]  # first two held-out Fudan images and first held-out Penn image
CONF = .35
NMS = .45


def boxes(data, heads):
    candidates = []
    for h in heads:
        raw, data = data[:h["bytes"]], data[h["bytes"]:]
        candidates.extend(proposals(5, 1, h, raw, CONF))
    assert not data
    return nms(candidates, NMS, 100)


def match(detections, targets):
    used = set()
    for d in detections:
        score, idx = max(((iou(d["xyxy"], b), i) for i, b in enumerate(targets)
                          if i not in used), default=(0, -1))
        d["iou"] = score
        if score >= .5:
            used.add(idx)
    return len(used)


def packet(name, offset):
    data = (ROOT/name).read_bytes()
    assert len(data)%4 == 0
    return dict(file=name, offset=offset, length=len(data), crc=zlib.crc32(data))


def prepare():
    src = Path(__file__).resolve().parent
    meta = json.loads((ROOT/"ped.json").read_text())
    forms = {}
    for key in ["base", "ped", "silu"]:
        blob, m = Detector(5, 224, .35, 1, key != "base", True, key == "silu").pack()
        assert [(n["name"], n["w"], n["q"]) for n in m["nodes"] if n["w"]] == [
            (n["name"], n["w"], n["q"]) for n in meta["nodes"] if n["w"]]
        if key == "ped":
            assert blob == (ROOT/"ped.cmd").read_bytes()
        else:
            (ROOT/(key+".cmd")).write_bytes(blob)
        for h, trained in zip(m["heads"], meta["heads"]):
            h.update(anchors=trained["anchors"], bytes=h["h"]**2*h["channels"])
        forms[key] = dict(cmd=packet(key+".cmd", 0x750000), heads=m["heads"], count=len(blob)//64)
        if key == "silu":
            (ROOT/"silu.json").write_text(json.dumps(m, indent=2))
            (ROOT/"silu.cmd.params").write_bytes((ROOT/"ped.cmd.params").read_bytes())
    cases = []
    archive = 0x100000
    with zipfile.ZipFile(ROOT/"PennFudanPed.zip") as z:
        for key, pic, b, val in images():
            if not val:
                continue
            x, truth, resize = letterbox(pic, b)
            rgbx = np.zeros((224, 224, 4), dtype=np.int8)
            rgbx[:, :, :3] = x.permute(1, 2, 0).numpy()
            (ROOT/(key+".rgbx")).write_bytes(rgbx.tobytes())
            rec = dict(name=key, truth=truth.tolist(), resize=resize, size=pic.size)
            if len(cases) in CASES:
                png = z.read(f"PennFudanPed/PNGImages/{key}.png")
                (ROOT/(key+".png")).write_bytes(png)
                (ROOT/(key+".png4")).write_bytes(png+bytes(-len(png)%4))
                rec.update(png=packet(key+".png4", archive), png_bytes=len(png),
                           image=packet(key+".rgbx", 0x390000))
                archive += rec["png"]["length"]
                assert archive <= 0x390000
            cases.append(rec)
    assert len(cases) == 34
    subprocess.run(["gcc", "-O3", "-Wall", "-Werror", "-iquote", src.parents[2]/"sdk/include", src/"ped_ref.c",
                    "-o", ROOT/"ref", "-lm"], check=True)
    for name, spec in forms.items():
        paths = [c["name"]+".rgbx" for c in cases]
        heads = spec["heads"]
        args = [str(v) for h in heads for v in (h["address"], h["bytes"])]
        outputs = subprocess.check_output(["./ref", name+".cmd", "ped.cmd.params", *args, *paths], cwd=ROOT)
        total = sum(h["bytes"] for h in heads)
        assert len(outputs) == total*len(cases)
        if name == "base":
            ref = outputs
        else:
            assert ref == outputs
    tp = preds = labels = 0
    for i, c in enumerate(cases):
        raw = ref[i*total:(i+1)*total]
        (ROOT/(c["name"]+".gold")).write_bytes(raw)
        det = boxes(raw, heads)
        c["tp"] = match(det, c["truth"])
        c["detections"] = det
        preds += len(det)
        labels += len(c["truth"])
        tp += c["tp"]
        print(i, c["name"], len(c["truth"]), len(det), c["tp"],
              [(round(d["score"], 2), round(d["iou"], 2)) for d in det[:4]])
    metrics = dict(tp=tp, predictions=preds, targets=labels, precision=tp/preds if preds else 0,
                   recall=tp/labels)
    print(metrics)
    (ROOT/"validation.json").write_text(json.dumps(dict(metrics=metrics, cases=cases), indent=2))
    plan = dict(params=packet("ped.cmd.params", 0), models=forms, conf=CONF, iou=NMS,
                cases=[cases[i] for i in CASES])
    (ROOT/"plan.json").write_text(json.dumps(plan, indent=2))
    for key in ("ped", "silu"):
        (ROOT/(key+".cmd.rgbx")).write_bytes((ROOT/plan["cases"][0]["image"]["file"]).read_bytes())


if __name__ == "__main__":
    prepare()
