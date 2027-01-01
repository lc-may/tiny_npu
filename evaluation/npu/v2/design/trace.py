"""Summarize v2.0 BL4 branch occupancy, preserving every measured clock."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from tools.tinynpu.v2.perf_model.workload import ARCHIVE, OPCODES, ROOT, read_csv, replay

HERE = Path(__file__).resolve().parent
REPORTS = ARCHIVE.parent / "reports"
BINS = dict(window=(26, 27, 28, 45), x=(9, 10), wq=(12, 13, 14, 15), dot=(17,),
            turn=(16, 43, 18, 19, 47, 25), post=(20, 21), y=(23, 24),
            rhs_join=(31, 32, 33, 34), vector_route=(29, 30, 35, 36, 37, 38, 39, 40, 44, 48, 49))


def save(name, rows):
    with (HERE/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    nets = replay(ARCHIVE / "workload.csv")
    measured = [r for r in read_csv(REPORTS / "v2_benchmark.csv") if r["trial"] == "1"]
    assert len(measured) == 17 and all(r["result"] == "PASS" for r in measured)
    by_hash = {layers[0].cmd_sha256: m for m, layers in nets.items()}
    raw = defaultdict(list)
    for line in (ROOT/"work/npu_v2/design/profile.log").read_text().splitlines():
        if line.startswith("L,"):
            sample, idx, op, ticks, rd, wr, *bins = map(int, line[2:].split(","))
            assert len(bins) == 64 and idx == len(raw[sample])
            hist = {name: sum(bins[i] for i in states) for name, states in BINS.items()}
            hist["other"] = sum(bins) - sum(hist.values())
            raw[sample].append(dict(index=idx, op=OPCODES[op], ticks=ticks, reads=rd, writes=wr,
                                    front=ticks-sum(bins), **hist))
    assert set(raw) == set(range(len(measured)))
    grouped = defaultdict(list)
    for sample, ref in enumerate(measured):
        model = by_hash[ref["descriptor_sha256"]]
        rows = raw[sample]
        assert len(rows) == len(nets[model])
        tail = int(ref["dv_cycles"]) - sum(r["ticks"] for r in rows)
        assert 0 < tail < 128
        rows[-1]["front"] += tail
        rows[-1]["ticks"] += tail
        for key, field in [("ticks", "dv_cycles"), ("reads", "read_words"), ("writes", "write_words")]:
            assert sum(r[key] for r in rows) == int(ref[field])
        assert sum(r["front"] for r in rows) == int(ref["dv_fetch"])+len(rows)
        for a, r in zip(nets[model], rows):
            assert a.op == r["op"] and r["front"] >= 1
            assert sum(r[b] for b in (*BINS, "front", "other")) == r["ticks"]
            grouped[model, a.index].append(r)
    summary = []
    for m, layers in nets.items():
        for a in layers:
            rows = grouped[m, a.index]
            assert len(rows) == (5 if m == "kws" else 3)
            row = dict(model=m, index=a.index, op=a.op, samples=len(rows))
            for k in list(rows[0])[2:]:
                row[k] = round(fmean(r[k] for r in rows), 5)
            summary.append(row)
    save("measured.csv", summary)
    print(f"{sum(map(len,raw.values()))} launches from 17 audited v2.0 DV replays, {len(summary)} layers.")


if __name__ == "__main__":
    main()
