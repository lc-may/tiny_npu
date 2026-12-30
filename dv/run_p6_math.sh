#!/usr/bin/env bash
# Standalone arithmetic checks. No SDK, vectors or Verilator build needed.
set -euo pipefail
cd "$(dirname "$0")/.."
sim=$(mktemp)
trap 'rm -f "$sim"' EXIT
iverilog -g2012 -s tb_p6_math \
    -o "$sim" dv/tb_p6_math.sv rtl/npu/{tn_gap,tn_mac,tn_quant}.sv
vvp "$sim"
