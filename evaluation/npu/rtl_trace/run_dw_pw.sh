#!/usr/bin/env bash
# Capture a fused detector and a synthetic classifier on the current bitstream's RTL.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export TN_STREAM=1 TN_DWPW_TRACE=1 TN_PED_TRACE=0 TN_LAYER_TRACE=0 TN_HYBRID=0 TN_DUMP_SDRAM=0
out=work/dw_pw/npu
mkdir -p "$out"
python3 -B evaluation/npu/operators/program.py
python3 -B evaluation/npu/yolo/compile_yolo.py --versions 5 --size 224 --classes 1 \
    --pin-input --fused3 --fuse-silu --out "$out"
cp "$out/v5_224_a0.35_c1_f3_pin_silu.cmd" "$out/ped.cmd"
cp evaluation/npu/yolo/ped035/ped.cmd.params "$out/ped.cmd.params"
cp "${1:-work/ped/FudanPed00001.rgbx}" "$out/ped.cmd.rgbx"
cp work/npu_ops/vectors/224_a1.00_c1000_fused.cmd "$out/full.cmd"
TN_PACKED=1 bash dv/run_npu.sh "$out/ped.cmd"
cp "$out/states.csv" "$out/ped.csv"
TN_PACKED=0 bash dv/run_npu.sh "$out/full.cmd"
cp "$out/states.csv" "$out/full.csv"
python3 -B evaluation/npu/rtl_trace/summarize.py --dw-pw
