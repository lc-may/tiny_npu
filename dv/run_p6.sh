#!/usr/bin/env bash
# --models adds ResNet8 and KWS using staged classifier and MFCC inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# == 1 && $1 != --models ) ]]; then
    echo "usage: bash dv/run_p6.sh [--models]" >&2
    exit 2
fi
export LC_ALL=C
export TN_STREAM=1
export TN_PACKED=1 TN_DUMP_TENSORS=1 TN_HYBRID=0 TN_DUMP_SDRAM=0
py=${TN_PY:-python3}
mkdir -p work/p6/{legacy,onnx}
run_rtl() {
    local log=$1
    shift
    echo "TN_STREAM=$TN_STREAM, $# lists, $log"
    bash dv/run_npu.sh "$@" >"$log" 2>&1 || { tail -n 20 "$log"; exit 1; }
}
bash dv/run_tn_model.sh
"$py" -B -m dv.p6_vectors
models=()
if [[ ${1:-} == --models ]]; then
    python3 -B -m dv.p6_resnet
    python3 -B -m dv.p6_kws
    models+=(work/p6/resnet/*.cmd work/p6/kws/*.cmd)
fi
# Generate P5 fixtures in a separate directory, keeping archived P5 traces intact.
python3 -B - <<'PY'
from pathlib import Path
from dv.p5_vectors import cases
for c in cases():
    for path, data in c.inputs():
        (Path("work/p6/legacy") / path.name).write_bytes(data)
PY
legacy=(work/p6/legacy/*.cmd)
if [[ ${#legacy[@]} != 127 ]]; then echo 'Expected 127 EW and view programs'; exit 1; fi
for mode in stalls stream; do
    if [[ $mode == stalls ]]; then export TN_STREAM=0; else export TN_STREAM=1; fi
    run_rtl "work/p6/$mode.log" work/p6/vectors/*.cmd "${models[@]}" work/p1/tn_model_p7/*.cmd "${legacy[@]}"
    "$py" -B -m dv.p6_vectors --check
    python3 -B -m dv.tn_model_vectors
    if [[ ${1:-} == --models ]]; then
        python3 -B -m dv.p6_resnet --check
        python3 -B -m dv.p6_kws --check
    fi
    python3 -B - <<'PYTEST'
from pathlib import Path
from dv.p5_vectors import cases
for case in cases():
    trace = Path("work/p6/legacy") / (case.name + ".cmd.tensors")
    if trace.read_bytes() != b"".join(case.trace):
        raise ValueError(f"EW or view oracle mismatch: {case.name}")
print("PASS 127 EW and view programs against independent integer oracle")
PYTEST
done
"$py" -B -m tools.tinynpu.conv_window_selftest | tee work/p6/onnx/test.log
dir=$(sed -n 's/^Output: //p' work/p6/onnx/test.log)
test -f "$dir/conv_grid.csv"
run_rtl work/p6/onnx/rtl.log "$dir"/*.cmd "$dir"/*/sample_0000.cmd
for path in "$dir"/*.cmd; do cmp "$path.tensors" "${path%.cmd}.gold"; done
for path in "$dir"/*/sample_0000.cmd; do cmp "$path.tensors" "${path%.cmd}.reference.tensors"; done
printf '%s\n' "$dir" >work/p6/onnx/latest.txt
echo "PASS ONNX grid and residuals on BL4 RTL, $dir"
