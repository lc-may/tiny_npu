#!/usr/bin/env bash
# Standalone Verilator observation of the two pedestrian instruction lists.
set -eo pipefail
cd "$(dirname "$0")/../../.."
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
out=work/rtl_trace
model=evaluation/npu/yolo/ped035
mkdir -p "$out"
if [[ ! -f work/ped/ped.cmd.rgbx ]]; then
    echo "Prepare the held-out image first with evaluation/npu/yolo/run_ped.sh" >&2
    exit 1
fi
python3 -B fpga/prepare_sdram.py
cp "$model/ped.cmd" "$out/ped.cmd"
for n in ped base; do
    cp "$model/ped.cmd.params" "$out/$n.cmd.params"
    cp work/ped/ped.cmd.rgbx "$out/$n.cmd.rgbx"
done
python3 -B evaluation/npu/yolo/compile_yolo.py --versions 5 --size 224 --classes 1 --pin-input --out "$out"
cp "$out/v5_224_a0.35_c1_pin.cmd" "$out/base.cmd"
obj=$(mktemp -d)
trap 'rm -rf -- "$obj"' EXIT
verilator -Wno-fatal --cc --exe --build -j 3 --top-module tb_tn_stream \
    -DTANG_NPU -DTN_MAC32 -DTN_YOLO --Mdir "$obj" -o sim \
    -CFLAGS "-iquote $PWD/sdk/include -UNDEBUG -DTN_STREAM -DTN_YOLO" \
    work/sipeed/sdram_stream.v rtl/memory/ahb_sdram.sv rtl/npu/*.sv \
    dv/tb_tn_stream.sv evaluation/npu/rtl_trace/probe.sv "$PWD/dv/tb_npu.cpp" \
    >"$out/compile.log" 2>&1 || { tail -30 "$out/compile.log"; exit 1; }
TN_PACKED=1 "$obj/sim" "$out/ped.cmd" "$out/base.cmd"
python3 -B evaluation/npu/rtl_trace/summarize.py
