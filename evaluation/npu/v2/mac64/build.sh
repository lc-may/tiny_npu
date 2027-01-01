#!/usr/bin/env bash
set -e -o pipefail
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
obj="$PWD/obj"
common=(-iquote "$PWD/sdk/include" -iquote "$PWD/tools/tinynpu/v1" -iquote "$PWD/tools/tinynpu/v2/cmodel")
cc -std=c11 -O2 -Wall -Wextra -Werror "${common[@]}" -c tools/tinynpu/v1/tn_model.c -o "$obj/tn_model.o"
cc -std=c11 -O2 -Wall -Wextra -Werror "${common[@]}" -c tools/tinynpu/v2/cmodel/tn2_model.c -o "$obj/tn2_model.o"
files=()
for p in rtl/npu/v1/*.sv; do
    case "$p" in */op_dispatch.sv|*/apb_tiny_npu.sv) continue;; esac
    if [[ -f "rtl/npu/v2/compute/${p##*/}" ]]; then continue; fi
    files+=("$p")
done
mkdir -p work/npu_v2
verilator -Wno-fatal --cc --exe --build -j 1 --top-module tb_tn_stream -DTANG_NPU -DTN_OVERLAP \
    rtl/memory/ahb_sdram.sv rtl/memory/tn_sdram_bl4.sv dv/tb_tn_stream.sv \
    "${files[@]}" rtl/npu/v2/{frontend,compute,top}/*.sv "$PWD/dv/npu/v2/tb_stream.cpp" \
    --Mdir "$obj" -o sim -CFLAGS "-UNDEBUG -DTN_CHECK_MODEL -DTN_STREAM -DTN_DOT_PROFILE ${common[*]}" \
    -LDFLAGS "$obj/tn_model.o $obj/tn2_model.o" >work/npu_v2/compile.log 2>&1 ||
    { tail -35 work/npu_v2/compile.log; exit 1; }
