"""Train the project's smallest YOLOv5 + MBV2 on Penn-Fudan pedestrians.
Frozen Keras ImageNet backbone, integer feature cache, trainable neck and heads.
"""
import argparse
import io
import json
import random
import re
import struct
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from compile_yolo import Detector, WORK
from pack_weights import interleave

ROOT = WORK.parent / "ped"
SIZE = 224
ANCHORS = torch.tensor([[[11, 32], [16, 48], [22, 54]],
                        [[20, 68], [28, 84], [38, 96]],
                        [[34, 112], [48, 132], [68, 166]]], dtype=torch.float)
STRIDES = (8, 16, 32)


def images():
    with zipfile.ZipFile(ROOT/"PennFudanPed.zip") as z:
        names = sorted(k for k in z.namelist() if k.endswith(".png") and "/PNGImages/" in k)
        assert len(names) == 170
        for i, name in enumerate(names):
            key = Path(name).stem
            txt = z.read("PennFudanPed/Annotation/"+key+".txt").decode("latin1")
            boxes = re.findall(r"\((\d+), (\d+)\) - \((\d+), (\d+)\)", txt)
            assert boxes, key
            b = torch.tensor([[int(v) for v in row] for row in boxes], dtype=torch.float)
            b[:, :2] -= 1
            yield key, Image.open(io.BytesIO(z.read(name))).convert("RGB"), b, i % 5 == 0


def letterbox(image, boxes, augment=False):
    w, h = image.size
    ratio = SIZE/max(w, h)*(random.uniform(.67, 1.) if augment else 1.)
    nw, nh = round(w*ratio), round(h*ratio)
    dx = random.randint(0, SIZE-nw) if augment else (SIZE-nw)//2
    dy = random.randint(0, SIZE-nh) if augment else (SIZE-nh)//2
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (dx, dy))
    b = boxes*torch.tensor([nw/w, nh/h]*2)+torch.tensor([dx, dy]*2)
    if augment and random.random() < .5:
        canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        b[:, [0, 2]] = SIZE-b[:, [2, 0]]
    x = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float()-128
    return x, b, (nw, nh, dx, dy)


def fold(w, bn, eps):
    gamma, beta, mean, var = bn
    scale = gamma/torch.sqrt(var+eps)
    return w*scale[:, None, None, None], beta-mean*scale


def backbone(nodes):
    import h5py
    # Ordered conv/BN pairs, no Keras runtime or executable checkpoint.
    with h5py.File(ROOT/"mb35.h5") as f:
        layers = []
        for key in f.attrs["layer_names"]:
            g = f[key]
            weights = [torch.from_numpy(g[k][...]) for k in g.attrs["weight_names"]]
            if weights:
                layers.append(weights)
        for i, n in enumerate(nodes[:51]):
            w = layers[2*i][0]
            w = w.permute(2, 3, 0, 1) if n["op"] == "DW" else w.permute(3, 2, 0, 1)
            assert w.size(0) == n["co"] and w.numel() == n["q"]-n["w"], n["name"]
            yield fold(w, layers[2*i+1], .001)


def quantize(w, b, sx, sy):
    # sx, sy are integer units per real unit. One multiplier per output.
    sw = 127/w.abs().flatten(1).amax(1).clamp(min=1e-4)
    sw = torch.minimum(sw, (1e8/sx)/(b.abs()+1e-6))
    iw = (w*sw[:, None, None, None]).round().clamp(-127, 127)
    ib = (b*sx*sw).round().long()
    gain = sy/(sx*sw.double())
    shift = torch.floor(torch.log2((2**29)/gain)).clamp(0, 31).long()
    mul = (gain*(2.**shift.double())).round().long()
    assert mul.min() > 0 and mul.max() < 2**31
    return iw, ib, mul, shift


def convert(net, float_params, stop=None):
    scales = {0: 128}
    out = {}
    for n in net.nodes[:stop]:
        if n["name"].startswith("mb."):
            sy = 16 if n["post"] == "RELU6" else 4
        else:
            sy = 16
        if n["w"]:
            w, b = float_params[n["y"]]
            out[n["y"]] = quantize(w, b, scales[n["x"]], sy)
        scales[n["y"]] = sy
    return out


@torch.no_grad()
def integer(net, q, x, end=51):
    values = {0: x}
    for n in net.nodes[:end]:
        a, op = values[n["x"]], n["op"]
        if n["w"]:
            w, bias, mul, shift = q[n["y"]]
            acc = F.conv2d(a, w, stride=n["step"], padding=w.size(2)//2,
                           groups=n["ci"] if op == "DW" else 1)
            prod = (acc.long()+bias[None, :, None, None])*mul[None, :, None, None]
            sh = shift[None, :, None, None]
            out = (((prod.abs()<<1)+(1<<sh)) >> (sh+1))*prod.sign()
            out = out.float().clamp(-128, 127)
            if n["post"] == "RELU6":
                out = out.clamp(0, 96)
            elif n["post"] == "ADD":
                out = (out+values[n["rhs"]]).clamp(-128, 127)
        elif op == "SILU":
            out = (a*torch.sigmoid(a/16)).round()
        elif op == "CONCAT":
            out = torch.cat([a, values[n["rhs"]]], 1)
        elif op == "UP2":
            out = F.interpolate(a, scale_factor=2)
        elif op == "MAX5":
            out = F.max_pool2d(a, 5, 1, 2)
        else:
            raise ValueError(op)
        values[n["y"]] = out
    return [values[t] for t in (net.features if end == 51 else net.outputs)]


class Neck(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.layers = nn.ModuleDict()
        self.fake = False
        for n in net.nodes[51:]:
            if n["w"]:
                final = n["name"].endswith(".anchor")
                k = 3 if n["op"] == "DENSE3" else 1
                m = nn.Conv2d(n["ci"], n["co"], k, n["step"], k//2, bias=final)
                if final:
                    with torch.no_grad():
                        m.bias.zero_()
                        m.bias[4:18:6] = -4
                        m.bias[5:18:6] = 1
                self.layers[str(n["y"])] = m if final else nn.Sequential(m, nn.BatchNorm2d(n["co"]))

    def forward(self, xs):
        v = dict(zip(self.net.features, xs))
        for n in self.net.nodes[51:]:
            x = v[n["x"]]
            if n["w"]:
                a = self.layers[str(n["y"])](x)
            elif n["op"] == "CONCAT":
                a = torch.cat([x, v[n["rhs"]]], 1)
            elif n["op"] == "MAX5":
                a = F.max_pool2d(x, 5, 1, 2)
            elif n["op"] == "UP2":
                a = F.interpolate(x, scale_factor=2)
            else:
                assert n["op"] == "SILU"
                a = F.silu(x)
            if self.fake and (n["w"] or n["op"] == "SILU"):
                a = a+((a*16).round().clamp(-128, 127)/16-a).detach()
            v[n["y"]] = a
        return [v[t] for t in self.net.outputs]

    @torch.no_grad()
    def params(self):
        for key, m in self.layers.items():
            if isinstance(m, nn.Sequential):
                conv, bn = m
                p = fold(conv.weight, (bn.weight, bn.bias, bn.running_mean, bn.running_var), bn.eps)
            else:
                p = m.weight, m.bias
            yield int(key), p


def targets(boxes):
    # Top matched anchor shapes plus offsets to the adjacent grid cells.
    ys = [torch.zeros(3, SIZE//s, SIZE//s, 5) for s in STRIDES]
    for box in boxes:
        xy, wh = (box[:2]+box[2:])/2, box[2:]-box[:2]
        inter = torch.minimum(wh, ANCHORS).prod(2)
        match = inter/(wh.prod()+ANCHORS.prod(2)-inter)
        for best in match.flatten().topk(3).indices.tolist():
            i, a = divmod(best, 3)
            s = STRIDES[i]
            gx, gy = (xy/s).tolist()
            ix, iy = int(gx), int(gy)
            for u, v in [(ix, iy), (ix+(1 if gx-ix>.5 else -1), iy),
                         (ix, iy+(1 if gy-iy>.5 else -1))]:
                if 0 <= u < SIZE//s and 0 <= v < SIZE//s:
                    ys[i][a, v, u] = torch.tensor([gx-u, gy-v, wh[0]/s, wh[1]/s, 1])
    return ys


def loss(outputs, labels):
    loss = 0
    for i, (raw, t) in enumerate(zip(outputs, labels)):
        y = raw[:, :18].reshape(len(raw), 3, 6, *raw.shape[-2:]).permute(0, 1, 3, 4, 2)
        mask = t[..., 4].bool()
        scores = y[..., 4]
        goal = torch.zeros_like(scores)
        if mask.any():
            p, truth = y[mask], t[mask]
            d = p[:, :4].sigmoid()*2
            xy = d[:, :2]-.5
            wh = d[:, 2:].square()*ANCHORS[i][mask.nonzero()[:, 1]]/STRIDES[i]
            a, b = truth[:, :2], truth[:, 2:4]
            tl = torch.maximum(xy-wh/2, a-b/2)
            br = torch.minimum(xy+wh/2, a+b/2)
            inter = (br-tl).clamp(min=0).prod(1)
            iou = inter/(wh.prod(1)+b.prod(1)-inter+1e-6)
            goal[mask] = .3+.7*iou.detach()
            loss = loss+(1-iou).mean()+.4*F.smooth_l1_loss(xy, a)+.25*F.softplus(-p[:, 5]).mean()
        bce = F.binary_cross_entropy_with_logits(scores, goal, reduction="none")
        loss = loss+(bce*(scores.sigmoid()-goal).abs()).sum()/(mask.sum()+len(raw))
    return loss


def export(net, q, path):
    blob, meta = net.pack()
    buf = bytearray()
    for n in net.nodes:
        if not n["w"]:
            continue
        w, bias, mul, shift = q[n["y"]]
        ohwi = w.permute(0, 2, 3, 1).contiguous().to(torch.int8).numpy().tobytes()
        assert len(buf) == n["w"]-0x30000000
        buf.extend(interleave(ohwi, n["co"], len(ohwi)//n["co"]))
        for b, m, s in zip(bias.tolist(), mul.tolist(), shift.tolist()):
            buf.extend(struct.pack("<iII", b, m, s))
    assert len(buf) == meta["params"]
    for i, h in enumerate(meta["heads"]):
        h["anchors"] = ANCHORS[i].tolist()
    meta.update(labels=["pedestrian"], input_zero=128, project_units=4)
    path.with_suffix(".cmd").write_bytes(blob)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n")
    path.with_suffix(".cmd.params").write_bytes(buf)


def train(epochs, copies):
    random.seed(721)
    torch.manual_seed(721)
    torch.set_num_threads(2)
    net = Detector(5, SIZE, .35, 1, True, True)
    base = dict(zip(range(1, 52), backbone(net.nodes)))
    q = convert(net, base, 51)
    model = Neck(net).to(memory_format=torch.channels_last)
    data = [(pic, b) for _, pic, b, val in images() if not val]
    print("training", len(data), "images, caching", copies, "views", flush=True)
    cache = []
    start = time.time()
    for copy in range(copies):
        for j in range(0, len(data), 8):
            batch = [letterbox(pic, b, copy>0) for pic, b in data[j:j+8]]
            x = torch.stack([r[0] for r in batch]).contiguous(memory_format=torch.channels_last)
            feats = integer(net, q, x)
            ys = list(zip(*(targets(r[1]) for r in batch)))
            cache.append([f/4 for f in feats]+[torch.stack(y) for y in ys])
        print("cached", copy+1, round(time.time()-start, 1), flush=True)
    tensors = [torch.cat(t) for t in zip(*cache)]
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0003)
    for epoch in range(epochs):
        model.fake = epoch >= epochs*2//3
        losses = []
        for idx in torch.randperm(len(tensors[0])).split(16):
            batch = [t[idx] for t in tensors]
            opt.zero_grad(set_to_none=True)
            l = loss(model(batch[:3]), batch[3:])
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 8)
            opt.step()
            losses.append(l.item())
        sched.step()
        print("epoch", epoch+1, "loss", round(np.mean(losses), 4), "elapsed", round(time.time()-start, 1), flush=True)
        if (epoch+1)%5 == 0 or epoch+1 == epochs:
            params = {**base, **dict(model.params())}
            export(net, convert(net, params), ROOT/"ped")
            torch.save(model.state_dict(), ROOT/"neck.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--copies", type=int, default=3)
    a = p.parse_args()
    train(a.epochs, a.copies)
