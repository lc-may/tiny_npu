#!/usr/bin/env bash
# Separate folders keep the original RTL handbook trace intact.
set -eo pipefail
cd "$(dirname "$0")/../../.."
export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1 TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_DWPW_TRACE=1
out=work/dw_pw
mkdir -p "$out"
python3 -B evaluation/npu/operators/program.py
for name in route_reg post_overlap; do
    export TN_POST_OVERLAP=0
    if [[ $name == post_overlap ]]; then export TN_POST_OVERLAP=1; fi
    prefix="$out/$name"
    cp work/ped/silu.cmd "$prefix-ped.cmd"
    cp work/ped/silu.cmd.params "$prefix-ped.cmd.params"
    cp work/ped/silu.cmd.rgbx "$prefix-ped.cmd.rgbx"
    cp work/npu_ops/vectors/224_a1.00_c1000_fused.cmd "$prefix-full.cmd"
    TN_PACKED=1 bash dv/run_npu.sh "$prefix-ped.cmd"
    cp "$out/states.csv" "$prefix-ped.csv"
    TN_PACKED=0 bash dv/run_npu.sh "$prefix-full.cmd"
    cp "$out/states.csv" "$prefix-full.csv"
done
