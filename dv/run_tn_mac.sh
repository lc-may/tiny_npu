#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p work
prim=${GOWIN_PRIM:-../Gowin_V1.9.11.03_Education_x64/IDE/simlib/gw2a/prim_sim.v}
for lanes in 16 32; do
    flags=()
    if [[ "$lanes" == 32 ]]; then flags+=(-DTN_MAC32); fi
    echo "Testing $lanes multipliers"
    iverilog -g2012 "${flags[@]}" -s tb_tn_mac -o work/tnmac.vvp rtl/npu/tn_mac.sv dv/tb_tn_mac.sv
    vvp work/tnmac.vvp
    if test -f "$prim"; then
        iverilog -g2012 "${flags[@]}" -DSYNTHESIS -s tb_tn_mac -o work/tnmac_hw.vvp "$prim" rtl/npu/tn_mac.sv dv/tb_tn_mac.sv
        vvp work/tnmac_hw.vvp
    else
        echo "SKIP Gowin MULT9X9. Set GOWIN_PRIM to the GW2A prim_sim.v file."
    fi
done
