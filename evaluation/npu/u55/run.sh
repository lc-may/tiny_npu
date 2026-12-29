#!/usr/bin/env bash
# WSL, Python 3.12 venv activated. No programmer, serial access or board writes.
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=evaluation/npu/u55
d=work/u55
export PYTHONDONTWRITEBYTECODE=1
python "$p/fetch.py"
(cd "$d" && vela --supported-ops-report)
python "$p/compile_vela.py"
python "$p/audit.py"
python "$p/probes.py"
python "$p/tiny_probes.py"
python "$p/vww.py"
export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1 TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1
TN_PACKED=1 TN_DUMP_TENSORS=1 bash dv/run_npu.sh "$d"/probes/*.cmd "$d"/vww/*.cmd 2>&1 | tee "$d/all-rtl.log"
python "$p/tiny_probes.py" --compare
python "$p/vww.py" --compare
python evaluation/npu/yolo/test_yolo.py
python evaluation/npu/yolo/compile_yolo.py --size 224 --classes 80 --alpha .35 \
    --fused3 --fuse-silu --pin-input --out "$d/tn"
TN_PACKED=0 TN_DUMP_TENSORS=0 bash dv/run_npu.sh "$d"/tn/*.cmd 2>&1 | tee "$d/tn-rtl.log"
python "$p/check.py"
python "$p/dashboard.py"
