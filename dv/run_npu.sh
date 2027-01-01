#!/usr/bin/env bash
# No files: independent operator checks. With files: one submission per graph.
# TN_PACKED=1 uses external tensors and the current C model. TN_HYBRID=1
# replays a CPU/NPU plan. Both DMA models exercise the same 32-MAC core.
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
if [[ $# == 0 ]]; then
    if [[ ${TN_PACKED:-0} == 1 || ${TN_HYBRID:-0} == 1 ]]; then
        echo "Provide packed command or hybrid plan files" >&2
        exit 2
    fi
    python3 -B evaluation/npu/operators/program.py
    p=work/npu_ops/vectors
    set -- --operators "$p"/96_a0.35_c10_{fused,explicit,clip}.cmd "$p"/128_a0.50_c1000_fused.cmd
fi
mkdir -p work
obj=$(mktemp -d)
trap 'rm -rf -- "$obj"' EXIT
iverilog -g2012 -s tb_tn_bridge -o "$obj/bridge.vvp" rtl/npu/v1/tn_bridge.sv dv/tb_tn_bridge.sv
vvp "$obj/bridge.vvp"
top=apb_tiny_npu
extra=()
link_extra=()
cflags=""
compile_log=work/npu-compile.log
if [[ ${TN_STREAM:-0} == 1 ]]; then
    top=tb_tn_stream
    extra=(-DTANG_NPU rtl/memory/ahb_sdram.sv rtl/memory/tn_sdram_bl4.sv dv/tb_tn_stream.sv)
    cflags=-DTN_STREAM
    case "${TN_LAYER_TRACE:-0}${TN_DWPW_TRACE:-0}${TN_PED_TRACE:-0}" in
        000) ;;
        100) mkdir -p work/npu_profile/npu
             compile_log=work/npu_profile/npu/compile.log
             extra+=(-DTN_LAYER_TRACE evaluation/npu/rtl_trace/probe.sv) ;;
        010) mkdir -p work/dw_pw/npu
             compile_log=work/dw_pw/npu/compile.log
             extra+=(-DTN_DWPW_TRACE evaluation/npu/rtl_trace/probe.sv) ;;
        001) mkdir -p work/rtl_trace/npu
             compile_log=work/rtl_trace/npu/compile.log
             extra+=(-DTN_PED_TRACE evaluation/npu/rtl_trace/probe.sv) ;;
        *) echo "Select only one of TN_LAYER_TRACE, TN_DWPW_TRACE and TN_PED_TRACE" >&2
           exit 2 ;;
    esac
fi
if [[ ${TN_HYBRID:-0} == 1 ]]; then
    cc -std=c11 -O2 -UNDEBUG -iquote "$PWD/sdk/include" -c sdk/bsp/tiny_npu_hybrid.c -o "$obj/tn_hybrid.o"
    cflags+=" -DTN_HYBRID"
    link_extra=(-LDFLAGS "$obj/tn_hybrid.o")
elif [[ ${TN_PACKED:-0} == 1 ]]; then
    cc -std=c11 -O2 -iquote "$PWD/sdk/include" -c tools/tinynpu/v1/tn_model.c -o "$obj/tn_model.o"
    cflags+=" -DTN_CHECK_MODEL -iquote $PWD/tools/tinynpu/v1"
    link_extra=(-LDFLAGS "$obj/tn_model.o")
fi
verilator -Wno-fatal --cc --exe --build -j 3 --top-module "$top" "${extra[@]}" "${link_extra[@]}" \
    --Mdir "$obj" -o sim -CFLAGS "-iquote $PWD/sdk/include -UNDEBUG $cflags" \
    rtl/npu/v1/*.sv "$PWD/dv/tb_npu.cpp" >"$compile_log" 2>&1 ||
    { tail -30 "$compile_log"; exit 1; }
"$obj/sim" "$@"
