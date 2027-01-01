"""Run with python3 -B -m tools.tinynpu.v2.perf_model from the repository root."""

import argparse
import csv
import io
import math
from pathlib import Path
from statistics import mean

from .baseline import reference, verify
from .resources import Config, bank_examples
from .schedule import schedule
from .workload import ARCHIVE, MODELS, ROOT, as_rows, extract, read_csv, replay


SWEEPS = {
    "candidate": Config(),
    "no_overlap": Config(overlap=False),
    "no_prefetch": Config(prefetch=False),
    "no_retain": Config(retain=False),
    "no_rgb_pair": Config(pair_rgb=False),
    "linear_banks": Config(swizzle=False),
    "act_first": Config(order="act"),
    "weight_first": Config(order="weight"),
    "12k_act_12k_weight": Config(act=12288, weights=12288),
    "post_2_lanes": Config(post_lanes=2),
    "plus_4_per_grant": Config(gap=4),
    "half_overlap": Config(overlap_divisor=2),
    "half_overlap_plus_4": Config(overlap_divisor=2, gap=4),
    "serial_linear": Config(overlap=False, prefetch=False, retain=False,
                            swizzle=False, pair_rgb=False),
}


def metrics(plans):
    def total(key):
        return sum(p[key] for p in plans)
    peak = max(sum(p[key] for key in ("reserved_act_B", "reserved_weight_B",
                                      "reserved_out_B", "reserved_aux_B")) for p in plans)
    return dict(est_cycles=total("est_cycles"), floor_cycles=total("floor_cycles"),
                read_B=total("x_B")+total("wq_B")+total("rhs_B"), write_B=total("y_B"),
                cmd_B=total("cmd_B"), peak_reserved_B=peak, kept_pairs=total("local_in"),
                weight_first_layers=sum(p["order"] == "weight" for p in plans),
                dma_cycles=total("dma_cycles"), dot_cycles=total("dot_cycles"),
                post_cycles=total("post_cycles"), bank_stalls=total("bank_stalls"),
                hidden_dma=total("hidden_dma"), hidden_post=total("hidden_post"))


def arena(layers):
    """Capacity of the fixed P7 tensor slots, excluding constant data and code."""
    sizes = {}
    for a in layers:
        for addr, size in ((a.x, a.x_bytes), (a.rhs, a.y_bytes), (a.y, a.y_bytes)):
            if addr:
                sizes[addr] = max(sizes.get(addr, 0), size)
    return sum(sizes.values())


def run(work=None, reports=ROOT / "evaluation/npu/reports"):
    if not reports.is_dir():
        reports = ROOT / "evaluation/npu/v1/reports"
    board = read_csv(reports / "npu_p7_board.csv")
    summary = {r["model"]: r for r in read_csv(reports / "npu_p7_summary.csv")}
    kws_pack = mean(int(r["p7_ticks"])*2 for r in read_csv(reports / "npu_p7_pack.csv"))
    networks = {} if work is not None else replay(ARCHIVE / "workload.csv")
    details, totals, sweeps = [], [], []
    for model in MODELS:
        trials = [b for b in board if b["suite"] == f"p7_{model}" and b["case"].endswith("__p7")]
        if work is not None:
            networks[model] = extract(work, model, trials)
        layers = networks[model]
        p7 = summary[model]
        v1 = [reference(a) for a in layers]
        observed = verify(model, layers, v1, trials, p7)
        useful = int(p7["useful_macs"])
        deep, high = int(p7["deep_vela_est_cycles"]), int(p7["high_vela_est_cycles"])
        plans = schedule(layers)
        for a, old, plan in zip(layers, v1, plans):
            details.append(dict(model=model, index=a.index, op=a.op, mapped_macs=a.macs,
                                est_macs_per_cycle=round(a.macs/plan["est_cycles"], 5), **old, **plan))
        stats = metrics(plans)
        predicted = stats["est_cycles"]
        pack = kws_pack if model == "kws" else 0
        totals.append(dict(model=model, layers=len(layers), **observed,
                           useful_macs=useful, mapped_macs=sum(a.macs for a in layers),
                           v1_slot_capacity_B=arena(layers), v1_cmd_B=len(layers)*64,
                           v20_cmd_B=sum(a.v20_cmd_B for a in layers), **stats,
                           est_macs_per_cycle=round(useful/predicted, 5),
                           est_peak_pct=round(100*useful/(32*predicted), 3),
                           deep_est_cycles=deep, high_est_cycles=high,
                           est_over_deep=round(predicted/deep, 5),
                           est_over_high=round(predicted/high, 5),
                           cpu_pack_cycles_54MHz=pack, est_plus_pack=predicted+pack))
        for variant, cfg in SWEEPS.items():
            row = metrics(schedule(layers, cfg))
            sweeps.append(dict(model=model, scenario=variant, **row,
                               delta_cycles=row["est_cycles"]-predicted,
                               est_over_high=round(row["est_cycles"]/high, 5)))
    return {"workload.csv": as_rows(networks), "layers.csv": details,
            "summary.csv": totals, "sweep.csv": sweeps, "banks.csv": list(bank_examples())}


def serialize(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-p7", type=Path, metavar="PATH",
                        help="extract measurements from PATH/p7_*/plan.json and P7 streams")
    parser.add_argument("--out", type=Path, help="save CSVs here instead of checking archived CSVs")
    args = parser.parse_args()
    output = run(args.from_p7)
    for name, rows in output.items():
        text = serialize(rows)
        if args.out:
            args.out.mkdir(exist_ok=True, parents=True)
            (args.out/name).write_text(text, encoding="utf-8", newline="")
        elif (ARCHIVE/name).read_text(encoding="utf-8") != text:
            raise SystemExit(f"Archive mismatch in {name}")
    ratios = []
    for row in output["summary.csv"]:
        print(f"{row['model']:8}  estimated cycles {row['est_cycles']:>10,}  "
              f"Deep {row['est_over_deep']:.3f}  High {row['est_over_high']:.3f}")
        ratios.append(row["est_cycles"]/row["high_est_cycles"])
    print(f"Geometric mean vs Vela High {math.prod(ratios)**(1/len(ratios)):.4f}")
    print(f"{len(output['layers.csv'])} layers, {len(output['sweep.csv'])} scenarios, "
          f"CSVs {'written' if args.out else 'verified'}. Estimates only.")


if __name__ == "__main__":
    main()
