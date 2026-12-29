#!/usr/bin/env bash
# Run with the same WSL venv and input files as evaluation/npu/u55/run.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1
p=evaluation/npu/u55/step05.py
python "$p"
export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1 TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1
TN_PACKED=1 TN_DUMP_TENSORS=1 TN_SAME_CHECKS=1 bash dv/run_npu.sh work/step05/*.cmd 2>&1 | tee work/step05/test.log
python "$p" --compare
