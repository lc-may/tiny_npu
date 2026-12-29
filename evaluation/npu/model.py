"""Batch-one INT8 MobileNetV2. No model/accuracy or measured NPU runtime implied.
Run from any directory with Python 3.8+. CSV units are bytes, cycles and ms.
"""
import csv
from math import ceil
from pathlib import Path

OUT = Path(__file__).resolve().parent
TILE = 8192
F = 27_000_000
EFF = 0.65
BW = 17.8e6
STAGES = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2),
          (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]
MODELS = [(224, 1.0, 1000), (160, .5, 1000), (128, .5, 1000),
          (96, .35, 1000), (96, .35, 10)]


def channels(v):
    c = max(8, int(v + 4) // 8 * 8)
    return c + 8 if c < .9 * v else c


def layers(size, alpha, classes):
    h, ci = size, 3
    rows = []

    def append(name, op, co, stride=1, skip=0):
        nonlocal ci, h
        ho = ceil(h / stride)
        p = ho * ho
        out_ch = 4 * ceil(co / 4)
        # RGB input in a four-byte pixel. The stem ignores lane 3.
        x = h * h * 4 * ceil(ci / 4)
        y = p * out_ch
        k = {"STEM": 27, "DW": 9, "PW": ci, "FC": ci, "GAP": 0}[op]
        w = k * co
        params = (k + 12) * out_ch if k else 0
        macs = p * w
        traffic = x + y + params + skip
        order = "stream"
        if op in ("PW", "FC"):
            # A 4-pixel group and a 4-output weight group are indivisible.
            pt = TILE // (4 * k) * 4
            ct = TILE // (4 * (k + 12)) * 4
            assert pt and ct
            # Hold either activations or weights, reread the smaller alternative.
            other_x = (ceil(out_ch / ct) - 1) * x
            other_w = (ceil(p / pt) - 1) * params
            order = "hold_W" if other_x < other_w else "hold_A"
            traffic += min(other_x, other_w)
        # One pipelined requantizer result/cycle. Residual ADD budgeted two
        # extra scale operations. DW and GAP operate on four channels at once.
        if op == "GAP":
            c16 = c8 = h * h * ceil(co / 4) + co
        elif op == "DW":
            c16 = c8 = p * ceil(co / 4) * 9
        else:
            post = y * (3 if skip else 1)
            c16 = max(ceil(p / 4) * ceil(co / 4) * k, post)
            c8 = max(ceil(p / 2) * ceil(co / 4) * k, post)
        rows.append(dict(layer=name, op=op, hin=h, cin=ci, hout=ho, cout=co,
                         stride=stride, skip_B=skip, mac=macs, weights_B=w,
                         params_B=params, x_B=x, y_B=y, order=order,
                         traffic_B=traffic, cycles16=c16, cycles8=c8))
        h, ci = ho, co

    append("stem", "STEM", channels(32 * alpha), 2)
    for stage, (t, c, repeat, first_stride) in enumerate(STAGES, 1):
        for b in range(repeat):
            name = f"s{stage}.{b+1}."
            s = 1 if b else first_stride
            out = channels(c * alpha)
            skip = ci * h * h if s == 1 and ci == out else 0
            if t != 1:
                append(name + "expand", "PW", ci * t)
            append(name + "depthwise", "DW", ci, s)
            append(name + "project", "PW", out, 1, skip)
    append("head", "PW", channels(1280 * max(1, alpha)))
    append("mean", "GAP", ci, h)
    append("logits", "FC", classes)
    return rows


def summarize(rows):
    def total(field, op=None):
        return sum(r[field] for r in rows if op is None or op == r["op"])

    def time_ms(bw=BW, engine="cycles16", overlap=True):
        op = max if overlap else lambda a, b: a + b
        return round(1000 * sum(op(r[engine] / (F * EFF), r["traffic_B"] / bw)
                                for r in rows), 2)

    slot = max(max(r["x_B"], r["y_B"]) for r in rows)
    res = dict(mac=total("mac"), pw=total("mac", "PW"), dw=total("mac", "DW"),
               weights_B=total("weights_B"), params_B=total("params_B"),
               largest_B=slot, three_slots_plus_params_B=3*slot+total("params_B"),
               traffic_B=total("traffic_B"), cycles16=total("cycles16"),
               compute_ms=round(total("cycles16") * 1000 / (F * EFF), 2),
               memory_ms=round(total("traffic_B") * 1000 / BW, 2),
               overlap_ms=time_ms(), serial_ms=time_ms(overlap=False),
               shared9_ms=time_ms(9e6), hypothetical54_ms=time_ms(54e6),
               eight_mac_ms=time_ms(engine="cycles8"))
    assert len(rows) == 54 and sum(r["op"] == "DW" for r in rows) == 17
    assert res["three_slots_plus_params_B"] <= 8 * 1024**2
    return res


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    detail, summaries = [], []
    for args in MODELS:
        key = "%d_a%.2f_c%d" % args
        rows = layers(*args)
        summary = summarize(rows)
        summaries.append(dict(model=key, **summary))
        detail.extend(dict(model=key, **r) for r in rows)
        print(key, summary["mac"], summary["overlap_ms"], summary["serial_ms"])
    assert summaries[0]["mac"] == 300774272
    save("layers.csv", detail)
    save("summary.csv", summaries)
