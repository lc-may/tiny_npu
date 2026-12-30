#!/usr/bin/env bash
# P4 / P5 matched RTL tests. P4 does not receive any P5-only descriptors.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
export TN_P2=p5 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1 TN_EARLY_WRITE=1
export TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1 TN_P1=full
export TN_PACKED=1 TN_DUMP_TENSORS=1 TN_HYBRID=0 TN_DUMP_SDRAM=0
mkdir -p work/p5/p4
bash dv/run_tn_model.sh
python3 -B -m dv.p5_vectors
python3 -B -m dv.p5_ped
p4=()
for file in work/p5/vectors/*_{base,native}.cmd work/p5/ped/ped_base.cmd; do
    cp "$file" "$file.rgbx" "$file.params" work/p5/p4/
    if [[ -f $file.rhs ]]; then cp "$file.rhs" work/p5/p4/; fi
    p4+=("work/p5/p4/${file##*/}")
done
# Fix test order so that refresh phases and measured cycle counts repeat.
mapfile -t ordered < <(printf '%s\n' "${p4[@]}" | sort)
TN_STREAM=1 TN_P2=p4 bash dv/run_npu.sh "${ordered[@]}" >work/p5/p4.log 2>&1 ||
    { tail -n 20 work/p5/p4.log; exit 1; }
# Keep timing results from the BL4 run. The variable-delay model runs first.
for kind in stalls stream; do
    if [[ $kind == stalls ]]; then export TN_STREAM=0; else export TN_STREAM=1; fi
    echo "P5 $kind"
    bash dv/run_npu.sh work/p5/vectors/*.cmd work/p1/tn_model_p5/*.cmd work/p5/ped/*.cmd \
        >"work/p5/$kind.log" 2>&1 || { tail -n 20 "work/p5/$kind.log"; exit 1; }
    python3 -B -m dv.p5_vectors --check
    python3 -B -m dv.tn_model_vectors
    python3 -B -m dv.p5_ped --check
done
python3 -B -m dv.p5_compare > work/p5/compare.csv
echo "P4/P5 SDRAM RTL comparison in work/p5/compare.csv"
