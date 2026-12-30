#!/usr/bin/env bash
# Two programs on the same 32-MAC RTL. Record the first group of selected layers.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=work/rtl_trace/npu
model=evaluation/npu/yolo/ped035
mkdir -p "$out"
cp "$model/ped.cmd" "$out/ped.cmd"
for n in ped base; do
    cp "$model/ped.cmd.params" "$out/$n.cmd.params"
    cp "${1:-work/ped/FudanPed00001.rgbx}" "$out/$n.cmd.rgbx"
done
python3 -B evaluation/npu/yolo/compile_yolo.py --versions 5 --size 224 --classes 1 --pin-input --out "$out"
cp "$out/v5_224_a0.35_c1_pin.cmd" "$out/base.cmd"
export TN_STREAM=1 TN_PACKED=1 TN_DUMP_SDRAM=1 TN_HYBRID=0
export TN_PED_TRACE=1 TN_DWPW_TRACE=0 TN_LAYER_TRACE=0
bash dv/run_npu.sh "$out/ped.cmd" "$out/base.cmd"
python3 -B evaluation/npu/rtl_trace/summarize.py
