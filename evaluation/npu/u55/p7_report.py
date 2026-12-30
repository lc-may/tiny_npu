"""Derive P7 pair, history and Vela tables from verified P6-bitstream captures."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

REPORT = Path("evaluation/npu/reports")
OUT = Path("work/p7/board")
PHOTO = "FudanPed00001"
MODELS = ("vww", "resnet8", "mbv2", "lite0", "kws")


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def historical(name):
    return rows(REPORT / ("npu_" + name + ".csv"))


def save(name, data):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def avg(records, key="cycles"):
    return mean(int(r[key]) for r in records)


def constant(records, key):
    result, = {r[key] for r in records}
    return result


def change(before, after):
    return round(100 * (after / before - 1), 6)


def paired(samples):
    by_case = defaultdict(list)
    for row in samples:
        by_case[row["suite"], row["case"]].append(row)
    result = []
    for (suite, name), new in by_case.items():
        if not name.endswith("__p7"):
            continue
        prefix = name[:-4]
        for tag in ("base", "p6", "p5", "all"):
            old = by_case.get((suite, prefix + "__" + tag))
            if not old:
                continue
            if suite != "p7_kws" and len({r["input_crc32"] for r in old+new}) != 1:
                raise ValueError(f"{name}: different inputs")
            c0, c1 = avg(old), avg(new)
            result.append(dict(case=prefix, baseline=tag, trials=len(new),
                               crc32=constant(old+new, "crc32"), before_ops=constant(old, "commands"),
                               p7_ops=constant(new, "commands"), before_cycles=round(c0, 3),
                               p7_cycles=round(c1, 3), cycles_pct=change(c0, c1),
                               before_dma_B=constant(old, "dma_bytes"), p7_dma_B=constant(new, "dma_bytes"),
                               dma_saved_B=avg(old, "dma_bytes") - avg(new, "dma_bytes"),
                               before_ms=round(c0/54000, 6), p7_ms=round(c1/54000, 6)))
    if len(result) != 35:
        raise ValueError(f"Unexpected number of matched pairs: {len(result)}")
    save("pairs", result)


def summary(samples):
    history, combined = [], []
    p5 = historical("p5_ew_board")
    p6 = historical("p6_board")
    estimates = historical("u55_32_efficiency")
    for model in MODELS:
        group = [r for r in samples if r["suite"] == "p7_" + model]
        old = [r for r in group if r["case"].endswith("__base")]
        new = [r for r in group if r["case"].endswith("__p7")]
        c0, c1 = avg(old), avg(new)
        if model != "kws":
            fixed = [r for r in group if PHOTO in r["case"]]
            legacy = [r for r in p5 if r["case"] == model + "__" + PHOTO and r["build"] == "p5"]
            crc = constant(fixed + legacy, "crc32")
            hist = dict(model=model, sample=PHOTO, crc32=crc)
            for idx, stem in enumerate(("p0", "p1_memory", "p2_window", "p3_stream", "p4_dense")):
                ref, = [r for r in historical(stem + "_public_board")
                        if r["model"] == model and r["sample"] == PHOTO]
                if ref["crc32"] != crc:
                    raise ValueError(f"{stem}: different reference output")
                if idx == 0:
                    hist["full_pipe"] = ref["full_pipe_mean_cycles"]
                hist["p"+str(idx)] = ref["p"+str(idx)+"_mean_cycles"]
            fast = avg([r for r in fixed if r["case"].endswith("__p7")])
            replay = avg([r for r in fixed if r["case"].endswith("__base")])
            old_p6 = [r for r in p6 if r["case"] == "resnet_p6"] if model == "resnet8" else []
            hist.update(p5=avg(legacy), p6_archived=avg(old_p6) if old_p6 else "",
                        p6_same_board_base=replay, p7=fast, p7_vs_p0_pct=change(float(hist["p0"]), fast),
                        p7_vs_base_pct=change(replay, fast))
            history.append(hist)
        else:
            prior = {r["case"]: r["crc32"] for r in p6 if r["suite"] == "p6_kws"}
            if len(prior) != 5 or any(prior[r["case"].split("__")[0]] != r["crc32"] for r in group):
                raise ValueError("P6 KWS reference mismatch")
        deep, high = sorted((r for r in estimates if r["model"] == model),
                            key=lambda r: int(r["vela_clock_hz"]))
        if (deep["vela_clock_hz"], high["vela_clock_hz"]) != ("200000000", "500000000"):
            raise ValueError("Unexpected Vela settings")
        mac = int(constant([deep, high], "original_conv_dw_fc_macs"))
        rec = dict(model=model, samples=len({r["case"] for r in new}), trials=len(new),
                   base_ops=constant(old, "commands"), p7_ops=constant(new, "commands"),
                   base_cycles=round(c0, 4), p7_cycles=round(c1, 4),
                   min_cycles=min(int(r["cycles"]) for r in new),
                   max_cycles=max(int(r["cycles"]) for r in new),
                   cycles_pct=change(c0, c1), base_ms=round(c0/54000, 6), p7_ms=round(c1/54000, 6),
                   base_submit_ms=round(avg(old, "cpu_ticks")/27000, 6),
                   p7_submit_ms=round(avg(new, "cpu_ticks")/27000, 6),
                   base_dma_B=constant(old, "dma_bytes"), p7_dma_B=constant(new, "dma_bytes"),
                   useful_macs=mac, macs_per_cycle=round(mac/c1, 4), peak_pct=round(mac/c1/32*100, 3))
        for label, ref in (("deep", deep), ("high", high)):
            n = int(ref["vela_est_cycles"])
            rec.update({label+"_vela_est_cycles": n, label+"_vela_est_ms": ref["vela_est_ms"],
                        label+"_cycle_ratio": round(c1/n, 5)})
        combined.append(rec)
    save("history", history)
    save("summary", combined)


def windows(samples):
    reference = historical("p6_windows")
    archive = {r["case"]: r for r in historical("p6_board") if r["suite"] == "p6_onnx"}
    grid = {r["case"]: r for r in samples if r["case"].startswith("grid_")}
    results = []
    for i, ref in enumerate(reference):
        before = archive[ref["case"]]
        after = grid[f"grid_{i:02d}"]
        for key in ("crc32", "output_bytes", "commands", "reads", "writes"):
            constant([before, after], key)
        vela = int(ref["vela_high_end_est_cycles"])
        results.append(dict(case=ref["case"], kind=ref["kind"], crc32=after["crc32"],
                            p6_archived_cycles=before["cycles"], p7_cycles=after["cycles"],
                            vela_high_end_est_cycles=vela, p7_over_vela=round(int(after["cycles"])/vela, 5)))
    if len(grid) != 48 or len(results) != 48:
        raise ValueError("Expected 48 windows")
    save("windows", results)


if __name__ == "__main__":
    data = rows(OUT / "runs.csv")
    if (len(data) != 241 or any(r["result"] != "PASS" or int(r["hz"]) != 54000000 for r in data)
            or len({(r["suite"], r["case"], r["trial"]) for r in data}) != len(data)):
        raise ValueError("Incomplete or invalid board records")
    paired(data)
    summary(data)
    windows(data)
    print("PASS paired board, P0-P7 history, U55-32 estimates and window comparisons")
