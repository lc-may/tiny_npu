#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
stage=${1:?Provide pool, dw5, lut, mul, full, unary, mbv3 or lite0}
variant=$stage
if [[ $stage == unary ]]; then variant=full; fi
export PYTHONDONTWRITEBYTECODE=1
p=evaluation/npu/u55/p1_cases.py
if [[ $stage == lite0 || $stage == mbv3 ]]; then
    p=evaluation/npu/u55/p1_cnn.py
    variant=full
fi
python "$p" "$stage"
export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1 TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_PACKED=1 TN_DUMP_TENSORS=1
TN_P1="$variant" bash dv/run_npu.sh work/p1/"$stage"/*.cmd 2>&1 | tee work/p1/"$stage"/sim.log
python "$p" "$stage" --compare
