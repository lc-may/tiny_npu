#!/usr/bin/env bash
# The software-only P7 profile always runs on the same hardware as P6.
# With --models, stage P7 SRAM tests after the KWS, ped035 and
# work/p1/p2_public inputs have been prepared.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# == 1 && $1 != --models ) ]]; then
    echo "usage: bash dv/run_p7.sh [--models]" >&2
    exit 2
fi
py=${TN_PY:-python3}
export TN_STREAM=1
export TN_PACKED=1 TN_DUMP_TENSORS=1 TN_HYBRID=0 TN_DUMP_SDRAM=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p work/p7
bash dv/run_tn_model.sh
"$py" -B -m tools.tinynpu.elementwise_selftest
"$py" -B -m tools.tinynpu.window_rewrite_selftest
"$py" -B -m dv.p7_cost
graphs=$(mktemp -d work/p7/ptq-XXXXXXXX)
"$py" -B -m tools.tinynpu.graph_coverage --out "$graphs/graphs"
echo "$graphs/graphs" >work/p7/latest_graphs.txt
compiler_lists=(work/compiler/{elementwise,window_rewrite}/*.cmd work/compiler/elementwise/guards/wide_add.cmd)
lists=("${compiler_lists[@]}" work/p7/sched_probe/*.cmd)
if [[ ${1:-} == --models ]]; then
    # Regenerate comparison programs from the same source weights and inputs.
    "$py" -B -m dv.p5_ped
    "$py" -B -m dv.p6_resnet
    "$py" -B -m dv.p6_kws
    "$py" -B -m dv.p7_view
    "$py" -B -m dv.p7_kws
    "$py" -B -m dv.p7_models
    lists+=(work/p7/kws/*.cmd work/p7/models/{resnet8,vww,mbv2,lite0}__FudanPed00001__{p7,base,all}.cmd)
else
    "$py" -B -m dv.p7_view --no-ped
fi
# Avoid replaying stale detector files when following --models with a short run.
mapfile -t view_lists < <("$py" -B - <<'PYTHON'
import json
from pathlib import Path
root = Path("work/p7/view")
for case in json.loads((root / "plan.json").read_text())["cases"]:
    print(root / case["cmd"]["file"])
PYTHON
)
[[ ${#view_lists[@]} -gt 0 ]] || exit 1
lists+=("${view_lists[@]}")
bash dv/run_npu.sh "${lists[@]}" >work/p7/rtl.log 2>&1 || { tail -20 work/p7/rtl.log; exit 1; }
for path in "${compiler_lists[@]}"; do
    cmp "$path.tensors" "${path%.cmd}.reference.tensors"
done
"$py" -B -m dv.p7_cost --check
if [[ ${1:-} == --models ]]; then
    for path in work/p7/kws/*.cmd; do
        cmp "$path.tensors" "${path%.cmd}.reference.tensors"
    done
    "$py" -B -m dv.p7_view --check-rtl
    "$py" -B -m dv.p7_models --check --sample FudanPed00001
    "$py" -B -m dv.p7_board --prepare
    python3 -B -m dv.p7_pack
else
    "$py" -B -m dv.p7_view --no-ped --check-rtl
fi
echo "PASS P7 software profile on P6 BL4 RTL, ${#lists[@]} programs"
