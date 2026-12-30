#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
if [[ ${TN_YOLO:-0} != 1 || ${TN_PACKED:-0} != 1 ]]; then
    python3 -B evaluation/npu/operators/program.py
fi
mkdir -p work
bridge_opts=()
p1_memory=0
window_fast=0
stream_ops=0
dense_rows=0
p6=0
if [[ ${TN_P2:-} == p6 ]]; then
    TN_P2=p5
    p6=1
fi
p5=0
if [[ ${TN_P2:-} == p5 ]]; then
    TN_P2=p4
    p5=1
fi
if [[ ${TN_P2:-} == p4 ]]; then
    TN_P2=p3
    dense_rows=1
fi
if [[ ${TN_P2:-} == p3 ]]; then
    TN_P2=p2
    stream_ops=1
fi
if [[ ${TN_P2:-} == p2 ]]; then
    TN_P2=p1
    window_fast=1
fi
if [[ ${TN_P2:-} == p1 ]]; then
    p1_memory=1
    TN_P0=tile,fast,write,chain
    TN_P2=p0
fi
if [[ ${TN_P2:-} == p0 ]]; then
    TN_P2=full_pipe
    TN_P0=${TN_P0:-tile,fast,write,chain}
fi
if [[ ${TN_P2:-} == full_timed || ${TN_P2:-} == full_pipe ]]; then
    bridge_opts+=(-DTN_P2_CPU_RDATA)
fi
iverilog -g2012 "${bridge_opts[@]}" -s tb_tn_bridge -o work/tnbridge.vvp rtl/npu/tn_bridge.sv dv/tb_tn_bridge.sv
vvp work/tnbridge.vvp
obj=$(mktemp -d)
trap 'rm -rf -- "$obj"' EXIT
top=apb_tiny_npu
extra=()
link_extra=()
cflags=""
if [[ ${TN_STREAM:-0} == 1 ]]; then
    top=tb_tn_stream
    extra=(-DTANG_NPU rtl/memory/ahb_sdram.sv dv/tb_tn_stream.sv)
    if [[ $p1_memory == 1 ]]; then
        extra+=(rtl/memory/tn_sdram_bl4.sv)
    else
        python3 fpga/prepare_sdram.py
        extra+=(work/sipeed/sdram_stream.v)
    fi
    cflags=-DTN_STREAM
    if [[ ${TN_LAYER_TRACE:-0} == 1 ]]; then
        mkdir -p work/npu_profile
        extra+=(-DTN_LAYER_TRACE evaluation/npu/rtl_trace/probe.sv)
    elif [[ ${TN_DWPW_TRACE:-0} == 1 ]]; then
        mkdir -p work/dw_pw
        extra+=(-DTN_DWPW_TRACE evaluation/npu/rtl_trace/probe.sv)
    fi
fi
if [[ $p6 == 1 ]]; then
    extra+=(-DTN_P6)
    cflags+=" -DTN_P6"
fi
if [[ $p5 == 1 ]]; then
    extra+=(-DTN_P5)
    cflags+=" -DTN_P5"
fi
if [[ $stream_ops == 1 ]]; then
    extra+=(-DTN_STREAM_OPS)
    cflags+=" -DTN_STREAM_OPS"
    if [[ $dense_rows == 1 ]]; then
        extra+=(-DTN_DENSE_ROWS)
        cflags+=" -DTN_DENSE_ROWS"
    else
        extra+=(-DTN_STREAM_ROUTE)
    fi
fi
if [[ $window_fast == 1 ]]; then
    extra+=(-DTN_WINDOW_FAST)
    cflags+=" -DTN_WINDOW_FAST"
fi
if [[ ${TN_MAC32:-0} == 1 ]]; then
    extra+=(-DTN_MAC32)
fi
if [[ ${TN_EARLY_WRITE:-0} == 1 ]]; then
    extra+=(-DTN_EARLY_WRITE)
    if [[ ${TN_POST_OVERLAP:-0} == 1 ]]; then
        extra+=(-DTN_POST_OVERLAP)
    fi
fi
if [[ ${TN_YOLO:-0} == 1 ]]; then
    extra+=(-DTN_YOLO)
    case "${TN_P1:-}" in
        pool) extra+=(-DTN_POOL) ;;
        dw5) extra+=(-DTN_POOL -DTN_DW5) ;;
        lut) extra+=(-DTN_POOL -DTN_DW5 -DTN_LUT) ;;
        full) extra+=(-DTN_POOL -DTN_DW5 -DTN_LUT -DTN_MUL -DTN_LUT16)
              cflags+=" -DTN_P1_FULL" ;;
        mul) extra+=(-DTN_POOL -DTN_DW5 -DTN_LUT -DTN_MUL) ;;
        "") ;;
        *) echo "Unknown TN_P1"; exit 2 ;;
    esac
    case "${TN_P2:-}" in
        timing) extra+=(-DTN_P2_TIMING) ;;
        dense) extra+=(-DTN_P2_TIMING -DTN_P2_DENSE)
               cflags+=" -DTN_P2_DENSE" ;;
        reuse) extra+=(-DTN_P2_TIMING -DTN_P2_DENSE -DTN_P2_REUSE -DTN_P2_DMA)
               cflags+=" -DTN_P2_DENSE -DTN_P2_REUSE" ;;
        full|full_timed|full_pipe) extra+=(-DTN_P2_TIMING -DTN_P2_DENSE -DTN_P2_REUSE -DTN_P2_DMA -DTN_P2_SOFTMAX)
               if [[ $TN_P2 != full ]]; then extra+=(-DTN_P2_CPU_RDATA -DTN_P2_POST_CLIP); fi
               if [[ $TN_P2 == full_pipe ]]; then extra+=(-DTN_P2_DMA_ACK); fi
               cflags+=" -DTN_P2_DENSE -DTN_P2_REUSE -DTN_P2_SOFTMAX" ;;
        "") ;;
        *) echo "Unknown TN_P2"; exit 2 ;;
    esac
    if [[ ${TN_SAME_CHECKS:-0} == 1 ]]; then
        cflags+=" -DTN_SAME_CHECKS"
    fi
    if [[ ${TN_ROUTE_REG:-0} == 1 ]]; then
        extra+=(-DTN_ROUTE_REG)
    fi
    cflags+=" -DTN_YOLO"
    if [[ ${TN_FUSE_SILU:-0} == 1 ]]; then
        extra+=(-DTN_FUSE_SILU)
        cflags+=" -DTN_FUSE_SILU"
    fi
fi
if [[ $p1_memory == 1 ]]; then
    extra+=(-DTN_MEM_DMA -DTN_MEM_BL4)
    cflags+=" -DTN_MEM_BL4"
fi
if [[ -n ${TN_P0:-} ]]; then
    [[ ${TN_P2:-} == full_pipe && ${TN_P1:-} == full && ${TN_MAC32:-0} == 1 && ${TN_YOLO:-0} == 1 ]] ||
        { echo "P0 needs P2 full_pipe, P1 full, YOLO and MAC32"; exit 2; }
    IFS=, read -ra features <<<"$TN_P0"
    for feature in "${features[@]}"; do
        case "$feature" in
            tile) extra+=(-DTN_P0_TILE); cflags+=" -DTN_P0_TILE" ;;
            fast) extra+=(-DTN_P0_FAST) ;;
            write) extra+=(-DTN_P0_WRITE) ;;
            chain) [[ ,$TN_P0, == *,write,* ]] || { echo "chain requires write"; exit 2; }
                   extra+=(-DTN_P0_CHAIN) ;;
            *) echo "Unknown P0 feature $feature"; exit 2 ;;
        esac
    done
fi
if [[ ${TN_HYBRID:-0} == 1 ]]; then
    [[ ${TN_YOLO:-0} == 1 && ${TN_P2:-} == full_pipe ]] || { echo "Hybrid requires P2 full_pipe and YOLO"; exit 2; }
    cc -std=c11 -O2 -UNDEBUG -iquote "$PWD/sdk/include" -c sdk/bsp/tiny_npu_hybrid.c -o "$obj/tn_hybrid.o"
    cflags+=" -DTN_HYBRID"
    link_extra=(-LDFLAGS "$obj/tn_hybrid.o")
elif [[ ${TN_P2:-} == full_pipe && ${TN_P1:-} == full && ${TN_YOLO:-0} == 1 &&
        ${TN_FUSE_SILU:-0} == 1 && ${TN_PACKED:-0} == 1 ]]; then
    cc -std=c11 -O2 -iquote "$PWD/sdk/include" -c tools/tinynpu/tn_model.c -o "$obj/tn_model.o"
    cflags+=" -DTN_CHECK_MODEL -iquote $PWD/tools/tinynpu"
    link_extra=(-LDFLAGS "$obj/tn_model.o")
fi
verilator -Wno-fatal --cc --exe --build -j 3 --top-module "$top" "${extra[@]}" "${link_extra[@]}" \
    --Mdir "$obj" -o sim -CFLAGS "-iquote $PWD/sdk/include -UNDEBUG $cflags" \
    rtl/npu/*.sv "$PWD/dv/tb_npu.cpp" >work/npu-compile.log 2>&1 ||
    { tail -30 work/npu-compile.log; exit 1; }
p=work/npu_ops/vectors
if [[ ${TN_YOLO:-0} == 1 ]]; then
    [[ $# -gt 0 ]] || { echo "Provide YOLO *.cmd paths"; exit 2; }
    "$obj/sim" "$@"
    exit 0
fi
"$obj/sim" "$p"/96_a0.35_c10_{fused,explicit,clip}.cmd "$p"/128_a0.50_c1000_fused.cmd "$@"
