"""Validate the archived experiment or rebuild the reports from replay.sh outputs."""

import argparse
import csv
import hashlib
import io
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parent
CONFIGS = ("base", "64-1024", "64-2048")
if not __debug__:
    raise RuntimeError("Report verification requires Python assertions")


def collect(baseline):
    """Read C+DV output and ensure each run used the original inputs."""
    result = []
    for config in CONFIGS:
        runs = Path(config) / "runs"
        summary = {}
        if config != "base":
            for line in (runs.parent / "summary").read_text().splitlines():
                status, mode, name, *values = line.split()
                assert (status, mode) == ("PASS", "C+DV") and name not in summary, line
                summary[name] = dict(pair.split("=") for pair in values)
            assert summary.keys() == baseline.keys(), config
        for name, row in baseline.items():
            for f in Path("base/runs").glob(name + ".*"):
                if f.suffix not in [".dv", ".profile", ".case"]:
                    assert f.read_bytes() == (runs / f.name).read_bytes(), f
            assert hashlib.sha256((runs / (name + ".gold")).read_bytes()).hexdigest() == row["gold_sha256"]
            dv = list(map(int, (runs / (name + ".dv")).read_text().split()))
            profile = [
                list(map(int, line.split()))
                for line in (runs / (name + ".profile")).read_text().splitlines()
            ]
            result.append(dict(config=config, model=name, dv=dv, profile=profile, passed=summary.get(name)))
    return result


def write_csv(path, arr, live):
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(arr[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(arr)
    content = stream.getvalue().encode("utf-8-sig")
    if live:
        Path(path).write_bytes(content)
    else:
        assert (KIT / path).read_bytes() == content, path


def main(live):
    reports = Path("base/evaluation/npu/v2/reports") if live else KIT.parent / "reports"

    def rows(name):
        with (reports / (name + ".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    baseline = {
        r["name"]: r for r in rows("v2_opt_results") if r["status"] == "PASS" and r["target"] == "p4"
    }
    profile = defaultdict(list)
    for r in rows("v2_opt_dv_profile"):
        profile[r["case"]].append(r)
    assert len(baseline) == 17
    if live:
        records = collect(baseline)
        Path("raw.jsonl").write_text(
            "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records)
        )
    else:
        records = [json.loads(line) for line in (KIT / "raw.jsonl").read_text().splitlines()]
    captures = {(row["config"], row["model"]): row for row in records}
    assert len(captures) == len(records) == len(CONFIGS) * len(baseline)
    data = []
    op_totals = defaultdict(Counter)
    layers = []
    for k, r in baseline.items():
        cases = [captures[d, k] for d in CONFIGS]
        states = [item["dv"] for item in cases]
        pf = [item["profile"] for item in cases]
        assert all(len(p) == len(profile[k]) == int(r["launches"]) + 1 for p in pf)
        for i, (s, p) in enumerate(zip(states, pf)):
            status, idx, reads, writes, nb, tt, fetch, exe = s
            assert status == 2 and idx + 1 == int(r["launches"]) and tt == fetch + exe + idx + 1
            assert writes == int(r["write_words"]) and nb == int(r["dv_tensor_bytes"])
            if i != 2:
                assert reads == int(r["read_words"])
            assert sum(q[0] for q in p) == tt
            if not i:
                assert tt == int(r["dv_cycles"])
            else:
                assert int(cases[i]["passed"]["cycles"]) == tt and int(cases[i]["passed"]["bytes"]) == nb
                assert int(cases[i]["passed"]["launches"]) == idx + 1
        for j, layer in enumerate(profile[k]):
            op = layer["op"]
            q0, q1, q2 = [p[j] for p in pf]
            assert q0 == [int(layer[t]) for t in ("cycles", "dot_cycles", "ahead_cycles", "captures")], (
                k,
                layer,
            )
            assert q0[3] == q1[3] == q2[3]
            assert q1[1] == q2[1] and q0[1] == q1[1] * (2 if op in ("PW", "DENSE3", "FC") else 1), (
                op,
                q0,
                q1,
                q2,
            )
            op_totals[op].update(
                dict(total=q0[0], small=q1[0], big=q2[0], dot=q0[1], dot64=q1[1], ad=q0[2], ad64=q2[2])
            )
            layers.append(
                dict(
                    model=k,
                    index=layer["index"],
                    opcode=op,
                    tensor=layer["tensor"],
                    hwc=layer["hwc"],
                    cycles32_x16=q0[0],
                    cycles64_x16=q1[0],
                    cycles64_x32=q2[0],
                    dot32=q0[1],
                    dot64=q2[1],
                    ahead32=q0[2],
                    ahead64_x32=q2[2],
                    captures=q0[3],
                )
            )
        s, b, t = states
        row = dict(
            name=k,
            launches=int(r["launches"]),
            checked_bytes=t[4],
            cycles32_x16=s[5],
            cycles64_x16=b[5],
            cycles64_x32=t[5],
            mac_gain=s[5] / b[5],
            ram_gain=b[5] / t[5],
            combined_gain=s[5] / t[5],
            latency_drop_pct=100 * (1 - t[5] / s[5]),
            ms32_x16=s[5] / 320000,
            ms64_x16=b[5] / 320000,
            ms64_x32=t[5] / 320000,
            tie_mhz=t[5] / s[5] * 320,
            reads32_x16=s[2],
            reads64_x16=b[2],
            reads64_x32=t[2],
            writes=t[3],
            dma_MB_s_at_320=(t[2] + t[3]) * 4 / t[5] * 320,
            gold_sha256=r["gold_sha256"],
        )
        data.append(row)

    def total(col):
        return sum(row[col] for row in data)

    co = total("cycles32_x16")
    cs = total("cycles64_x16")
    cb = total("cycles64_x32")
    print(f"{len(data)} models, cycles {co:,} / {cs:,} / {cb:,}")
    print(
        f"MAC {co / cs:.4f}x, SRAM {cs / cb:.4f}x, combined {co / cb:.4f}x, median {statistics.median(x['combined_gain'] for x in data):.4f}x"
    )
    print(f"Latency reduction {1 - cb / co:.2%}, break-even {cb / co * 320:.1f} MHz")
    print(f"DMA read reduction {1 - total('reads64_x32') / total('reads32_x16'):.2%}")
    write_csv("models.csv", data, live)
    write_csv("layers.csv", layers, live)
    write_csv("ops.csv", [dict(op=op, **v) for op, v in op_totals.items()], live)
    if not live:
        print("PASS archived captures and CSVs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Read replay working directory and generate reports there"
    )
    main(parser.parse_args().live)
