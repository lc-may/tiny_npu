#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
op=evaluation/npu/operators
out=work/npu_ops
python3 -B "$op/program.py"
python3 -B fpga/prepare_sdram.py
gcc -std=c11 -O3 -Wall -Wextra -Werror -iquote sdk/include "$op/reference.c" -o "$out/ref"
rv="$HOME/fpga-tools/rv-gcc10/usr/bin/riscv64-unknown-elf-gcc"
if [[ -x "$rv" ]]; then
    "$rv" -std=c11 -march=rv32imc -mabi=ilp32 -ffreestanding -fsyntax-only -x c -include sdk/include/tiny_npu_ops.h /dev/null
    echo "PASS RV32IMC descriptor layout"
fi
iverilog -g2012 -s tb_dispatch -o "$out/tb.vvp" work/sipeed/sdram.v rtl/memory/ahb_sdram.sv \
    rtl/npu/op_dispatch.sv "$op/tb_dispatch.sv"
for key in 224_a1.00_c1000 160_a0.50_c1000 128_a0.50_c1000 96_a0.35_c1000 96_a0.35_c10; do
    p="$out/vectors/$key"
    "$out/ref" "${p}_explicit.cmd" "${p}_clip.cmd" "${p}_fused.cmd"
    vvp "$out/tb.vvp" +file="${p}_explicit.hex" +n=99
    vvp "$out/tb.vvp" +file="${p}_clip.hex" +n=64
    vvp "$out/tb.vvp" +file="${p}_fused.hex" +n=54 +faults
done
