#!/usr/bin/env bash
# Run from WSL using either the BL4 controller or a stalling DMA model.
set -eo pipefail
cd "$(dirname "$0")/.."
export TN_STREAM=${TN_STREAM:-1}
export PYTHONDONTWRITEBYTECODE=1
y=evaluation/npu/yolo
mode=stall
if [[ $TN_STREAM == 1 ]]; then mode=stream; fi
out="work/yolo/${mode}32"
mkdir -p "$out"
python3 "$y/test_yolo.py"
if [[ $# == 0 ]]; then
    python3 "$y/compile_yolo.py" --out "$out"
    python3 "$y/compile_yolo.py" --out "$out" --size 224 --alpha 0.75
    python3 "$y/compile_yolo.py" --out "$out" --size 224 --alpha 1
    set -- "$out"/v{5,8,11}_96_a0.35_c80.cmd "$out"/v{5,8,11}_224_a{0.75,1}_c80.cmd
fi
bash dv/run_npu.sh "$@" | tee "$out/rtl.log"
python3 "$y/decode.py" --csv "$out/results.csv" "$@"
