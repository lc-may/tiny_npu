#!/usr/bin/env bash
# Run with the same WSL venv and input files as evaluation/npu/u55/run.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1
p=evaluation/npu/u55/step05.py
python "$p"
export TN_STREAM=1
TN_PACKED=1 TN_DUMP_TENSORS=1 bash dv/run_npu.sh work/step05/*.cmd 2>&1 | tee work/step05/test.log
python "$p" --compare
