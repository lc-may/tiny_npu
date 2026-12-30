#!/usr/bin/env bash
# Run with --models after preparing P5 ResNet8 and P4 KWS as in npu_p6_windows_zh.md.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# == 1 && $1 != --models ) ]]; then
    echo "usage: bash dv/run_p6.sh [--models]" >&2
    exit 2
fi
export LC_ALL=C
export TN_P2=p6 TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1 TN_EARLY_WRITE=1
export TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1 TN_P1=full
export TN_PACKED=1 TN_DUMP_TENSORS=1 TN_HYBRID=0 TN_DUMP_SDRAM=0
py=${TN_PY:-python3}
mkdir -p work/p6/{p5,legacy,onnx}
run_rtl() {
    local log=$1
    shift
    echo "TN_P2=$TN_P2 TN_STREAM=$TN_STREAM, $# lists, $log"
    bash dv/run_npu.sh "$@" >"$log" 2>&1 || { tail -n 20 "$log"; exit 1; }
}
bash dv/run_tn_model.sh
"$py" -B -m dv.p6_vectors
models=()
controls=(work/p6/vectors/*_base.cmd)
if [[ ${1:-} == --models ]]; then
    python3 -B -m dv.p6_resnet
    python3 -B -m dv.p6_kws
    controls+=(work/p6/resnet/resnet_base.cmd)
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
for path in "${controls[@]}"; do
    cp "$path" "$path.rgbx" "$path.params" work/p6/p5/
    if [[ -f $path.rhs ]]; then cp "$path.rhs" work/p6/p5/; fi
done
baselines=("${controls[@]##*/}")
baselines=("${baselines[@]/#/work/p6/p5/}")
legacy=(work/p6/legacy/*.cmd)
if [[ ${#legacy[@]} != 127 ]]; then echo 'Expected 127 P5 programs'; exit 1; fi
for path in "${legacy[@]}"; do
    cp "$path" "$path.rgbx" "$path.params" work/p6/p5/
    if [[ -f $path.rhs ]]; then cp "$path.rhs" work/p6/p5/; fi
done
files=("${legacy[@]##*/}")
TN_P2=p5 run_rtl work/p6/p5.log "${baselines[@]}" "${files[@]/#/work/p6/p5/}"
for mode in stalls stream; do
    if [[ $mode == stalls ]]; then export TN_STREAM=0; else export TN_STREAM=1; fi
    run_rtl "work/p6/$mode.log" work/p6/vectors/*.cmd "${models[@]}" work/p1/tn_model_p6/*.cmd "${legacy[@]}"
    "$py" -B -m dv.p6_vectors --check
    python3 -B -m dv.tn_model_vectors
    if [[ ${1:-} == --models ]]; then
        python3 -B -m dv.p6_resnet --check
        python3 -B -m dv.p6_kws --check
    fi
    python3 -B - "${legacy[@]}" "${controls[@]}" <<'PY'
from pathlib import Path
import sys
for item in sys.argv[1:]:
    path = Path(item)
    old = Path("work/p6/p5") / path.name
    def values(base):
        n, size, _, rd, wr = base.with_suffix(".cmd.stats").read_text().split()
        return n, size, rd, wr, base.with_suffix(".cmd.tensors").read_bytes()
    if values(old) != values(path):
        raise ValueError(f"P5 vs P6 mismatch for {item}")
print(f"PASS {len(sys.argv)-1} unchanged P5 programs, all tensors and DMA counts")
PY
done
"$py" -B -m tools.tinynpu.p6_selftest | tee work/p6/onnx/test.log
dir=$(sed -n 's/^Output: //p' work/p6/onnx/test.log)
test -f "$dir/conv_grid.csv"
run_rtl work/p6/onnx/rtl.log "$dir"/*.cmd "$dir"/*/sample_0000.cmd
for path in "$dir"/*.cmd; do cmp "$path.tensors" "${path%.cmd}.gold"; done
for path in "$dir"/*/sample_0000.cmd; do cmp "$path.tensors" "${path%.cmd}.reference.tensors"; done
printf '%s\n' "$dir" >work/p6/onnx/latest.txt
echo "PASS ONNX grid and residuals on BL4 RTL, $dir"
