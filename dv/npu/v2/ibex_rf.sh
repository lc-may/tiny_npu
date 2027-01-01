#!/usr/bin/env bash
# Run from the repository root. An optional argument selects an alternate DUT.
set -eo pipefail
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
set -u
ibex=third_party/ibex
rf=${1:-rtl/fpga/ibex_register_file_fpga.sv}
obj=$(mktemp -d)
trap 'rm -rf -- "$obj"' EXIT
verilator --binary --timing --top-module tb_ibex_rf --Mdir "$obj" -o compare \
    "+incdir+$ibex/vendor/lowrisc_ip/ip/prim/rtl" \
    "+incdir+$ibex/vendor/lowrisc_ip/dv/sv/dv_utils" \
    "$ibex"/rtl/{ibex_pkg,ibex_cheriot_pkg,ibex_register_file_ff}.sv \
    "$rf" "$(dirname "$0")/tb_ibex_rf.sv" >"$obj/build.log" 2>&1 || {
        tail -30 "$obj/build.log"
        exit 1
    }
"$obj/compare"
