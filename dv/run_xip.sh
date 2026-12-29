#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
bash sdk/build.sh boot out/xip.img
obj=$(mktemp -d)
trap 'rm -rf -- "$obj"' EXIT
ibex=third_party/ibex
prim=$ibex/vendor/lowrisc_ip
# Match the ordering of the Gowin SV file list, excluding synthesis-only macros.
mapfile -t files < <(sed -n '/^add_file .*\.sv$/ { /synthesis_defines/d; s|^add_file ||; s|^\.\./\.\./||; s|^\$ibex/|third_party/ibex/|; p; }' fpga/build.tcl)
mkdir -p work
verilator --binary --timing -j 2 --top-module tb_xip --Mdir "$obj" -o sim \
    -Wno-fatal -Wno-lint -Wno-style -Wno-TIMESCALEMOD \
    -I"$prim/ip/prim/rtl" -I"$ibex/rtl" -I"$prim/dv/sv/dv_utils" \
    rtl/fpga/xip_config.sv rtl/memory/ahb_flash_xip.sv "${files[@]}" dv/tb_xip.sv \
    >work/xip-compile.log 2>&1 || { tail -30 work/xip-compile.log; exit 1; }
"$obj/sim" +corrupt
"$obj/sim"
