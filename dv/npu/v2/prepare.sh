#!/usr/bin/env bash
# Assemble all 247 fixtures in a new suite. Existing v1 regression inputs are
# required so both versions use the same test data and archived model binaries.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 1 || ! $1 =~ ^v2_[a-zA-Z0-9_-]+$ ]]; then
    echo 'usage: TN_PY=/path/to/onnx/python bash dv/npu/v2/prepare.sh v2_NAME' >&2
    exit 2
fi
out=$1
for f in work/p1/{tn_model_p7,p6_onnx,p7_resnet8,p7_vww,p7_kws,p7_mbv2,p7_lite0}/plan.json work/p7/latest_graphs.txt; do
    [[ -s $f ]] || { echo "Missing $f. See docs/npu/v2/verification_zh.md" >&2; exit 1; }
done
for part in '' _boundary _classifier _p6_onnx _graphs _base _models; do
    [[ ! -e work/p1/$out$part ]] || { echo "Choose an unused suite name: $out$part already exists" >&2; exit 1; }
done
py=${TN_PY:-python3}
tmp=$(mktemp -d work/tn2-XXXXXXXX)
"$py" -B -m tools.tinynpu.v1.selftest --out "$tmp/fixture"
"$py" -B -m tools.tinynpu.v2 compile "$tmp/fixture/classifier.onnx" \
    --calibration "$tmp/fixture/calibration.npy" --validation "$tmp/fixture/validation.npy" \
    --out "work/p1/${out}_classifier"
command=(python3 -B -m dv.npu.v2.suite)
"${command[@]}" prepare boundary "${out}_boundary"
"${command[@]}" prepare p6_onnx "${out}_p6_onnx"
"${command[@]}" prepare graphs "${out}_graphs"
"${command[@]}" prepare tn_model_p7 "${out}_base"
"${command[@]}" prepare models "${out}_models"
"${command[@]}" bundle "$out" "${out}_"{boundary,classifier,p6_onnx,graphs,base,models}
