#!/usr/bin/env bash
# Use the tag of the completed v2_slim_yolo run. All suites must share
# the same bitstream, firmware and simulation sources.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 1 || ! $1 =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'usage: bash dv/npu/v2/compact_audit.sh YOLO_RUN_TAG' >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1
py=${TN_U55_PY:-$HOME/fpga-tools/tn-u55-5.3.0/bin/python}
"$py" -B -m dv.npu.v2.yolo v2_slim_yolo --all --audit-tag "$1"
python3 -B -m dv.npu.v2.compact_gate --current-build --require-local
python3 -B -m dv.npu.v2.compact_gate
