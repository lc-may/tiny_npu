#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1
p=evaluation/npu/u55/public_cnn.py
python "$p"
export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1 TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1
TN_PACKED=1 TN_DUMP_TENSORS=1 bash dv/run_npu.sh work/step05/{resnet8,mbv2}/*.cmd 2>&1 | tee work/step05/public.log
python "$p" --compare
