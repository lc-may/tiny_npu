"""Recompile the five local source models and align cost by semantic groups."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.npu.u55.compare_u55_32 import SYSTEMS, archived, estimate, reference_config
from .trace import ARCHIVE, HERE, read_csv, replay, save


def align(model, layers, estimates, budget):
    cursor = i = 0
    while i < len(layers):
        a = layers[i]
        ids = [i]
        expected = []
        # Preserve all source-boundary costs, even where TinyNPU packages
        # already contain signed inputs. Never treat these as a 1:1 speedup.
        if not i and model in ("mbv2", "lite0"):
            expected.append("Quantize")
        if model == "resnet8" and i in (5, 9):
            assert a.dw and layers[i+1].op == "PW" and layers[i+1].residual
            ids.append(i+1)
            expected.extend(["Conv2D", "Add"])
        elif model == "mbv2" and a.op == "GAP":
            assert layers[i+1].op == "ADD"
            ids.append(i+1)
            expected.extend(["Mean", "Mean"])
        elif a.op == "SOFTMAX":
            while cursor+len(expected) < len(estimates) and estimates[cursor+len(expected)]["Original Operator"] == "Softmax":
                expected.append("Softmax")
            assert expected
            if model in ("mbv2", "lite0"):
                expected.append("Quantize")
        else:
            expected.append({"RGB": "Conv2D", "DENSE": "Conv2D", "PW": "Conv2D",
                             "DW": "DepthwiseConv2D", "DW5": "DepthwiseConv2D",
                             "ADD": "Add", "GAP": "AvgPool",
                             "FC": "Conv2D" if model == "mbv2" else "FullyConnected"}[a.op])
            if a.residual:
                expected.append("Add")
        group = estimates[cursor:cursor+len(expected)]
        actual = [r["Original Operator"] for r in group]
        assert actual == expected, (model, i, expected, actual)
        if a.op in ("PW", "DW", "DW5", "DENSE", "FC") and len(ids) == 1 and (model, i) != ("kws", 0):
            assert int(group[0]["MAC Count"]) == a.macs, (model, i, group[0]["MAC Count"], a.macs)
        cycles = sum(int(r["Op Cycles"]) for r in group)
        row = dict(model=model, launches="+".join(map(str, ids)),
                   tiny_ops="+".join(layers[j].op+("_RES" if layers[j].residual else "") for j in ids),
                   vela_first=cursor, vela_last=cursor+len(group)-1,
                   vela_ops="+".join(expected) if a.op != "SOFTMAX" else "Softmax*"+("+Quantize" if expected[-1]=="Quantize" else ""),
                   deep=cycles)
        for k in ("dv20", "base", "pressure", "budget"):
            row[k] = round(sum(float(budget[j][k]) for j in ids), 4)
        row["dv20_minus_deep"] = round(row["dv20"]-cycles, 4)
        row["budget_minus_deep"] = int(row["budget"])-cycles
        yield row
        cursor += len(group)
        i += len(ids)
    assert cursor == len(estimates)


def main():
    nets = replay(ARCHIVE/"workload.csv")
    cfg = reference_config()
    refs = {r["model"]: r for r in archived("npu_u55_32_efficiency.csv") if r["vela_system"] == SYSTEMS[0]}
    src = {r["model"]: r for r in archived("npu_u55_public_vela_summary.csv")}
    rows = read_csv(HERE/"tile_budget.csv")
    result = []
    for model, layers in nets.items():
        path = Path(src[model]["input_file"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == src[model]["input_sha256"]
        with TemporaryDirectory() as tmp:
            stats, digest = estimate(path, SYSTEMS[0], cfg, Path(tmp))
            assert digest == refs[model]["vela_compiled_sha256"]
            detail = read_csv(next(Path(tmp).glob("*_per-layer.csv")))
        ops = [x for x in detail if int(x["Op Cycles"])]
        budget = [r for r in rows if r["model"] == model]
        assert [(int(r["index"]), r["op"]) for r in budget] == [(a.index, a.op) for a in layers]
        groups = list(align(model, layers, ops, budget))
        assert sum(r["deep"] for r in groups) == int(stats["cycles_total"]) == int(refs[model]["vela_est_cycles"])
        print(model, len(ops), "nonzero Vela rows,", len(groups), "groups,", stats["cycles_total"], "cycles")
        result.extend(groups)
    save("deep_groups.csv", result)


if __name__ == "__main__":
    main()
