#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
dir=evaluation/npu/owlet
out=work/owlet_eval
mkdir -p "$out"
for p in 1 2 3 4; do
    iverilog -g2012 -DTILE_PAGES=$p -s tb_stripe_memory -o "$out/test$p.vvp" \
        "$dir/stripe_memory.sv" "$dir/tb_stripe_memory.sv"
    vvp "$out/test$p.vvp"
done
python3 -B "$dir/estimate.py"
