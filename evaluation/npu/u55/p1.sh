#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
stage=${1:?Provide pool, dw5, lut, mul, full, unary, mbv3 or lite0}
export PYTHONDONTWRITEBYTECODE=1
p=evaluation/npu/u55/p1_cases.py
if [[ $stage == lite0 || $stage == mbv3 ]]; then
    p=evaluation/npu/u55/p1_cnn.py
fi
python "$p" "$stage"
export TN_STREAM=1 TN_PACKED=1 TN_DUMP_TENSORS=1
bash dv/run_npu.sh work/p1/"$stage"/*.cmd 2>&1 | tee work/p1/"$stage"/sim.log
python "$p" "$stage" --compare
