#!/usr/bin/env bash
# Exercise binary operations, broadcast and tensor views on the current RTL.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
export TN_STREAM=1
export TN_PACKED=1 TN_DUMP_TENSORS=1 TN_HYBRID=0 TN_DUMP_SDRAM=0
bash dv/run_tn_model.sh
python3 -B -m dv.p5_vectors
python3 -B -m dv.p5_ped
# Keep timing results from the BL4 run. The variable-delay model runs first.
for kind in stalls stream; do
    if [[ $kind == stalls ]]; then export TN_STREAM=0; else export TN_STREAM=1; fi
    echo "EW and view tests, $kind"
    bash dv/run_npu.sh work/p5/vectors/*.cmd work/p1/tn_model_p6/*.cmd work/p5/ped/*.cmd \
        >"work/p5/$kind.log" 2>&1 || { tail -n 20 "work/p5/$kind.log"; exit 1; }
    python3 -B -m dv.p5_vectors --check
    python3 -B -m dv.tn_model_vectors
    python3 -B -m dv.p5_ped --check
done
python3 -B -m dv.p5_compare > work/p5/current_compare.csv
echo "Matched BL4 program counters in work/p5/current_compare.csv"
