#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
python3 fpga/prepare_sdram.py
iverilog -g2012 -s tb_sdram -o work/sdram.vvp rtl/fpga/sdram_config.sv rtl/soc_pkg.sv \
  rtl/interconnect/ahb_interconnect.sv work/sipeed/sdram.v rtl/memory/ahb_sdram.sv dv/tb_sdram.sv
vvp work/sdram.vvp
iverilog -g2012 -DTANG_NPU -s tb_sdram -o work/sdram_stream.vvp rtl/fpga/sdram_config.sv rtl/soc_pkg.sv \
  rtl/interconnect/ahb_interconnect.sv work/sipeed/sdram_stream.v rtl/memory/ahb_sdram.sv dv/tb_sdram.sv
vvp work/sdram_stream.vvp
iverilog -g2012 -DTANG_NPU -DTN_P0_CHAIN -s tb_sdram -o work/sdram_chain.vvp \
  rtl/fpga/sdram_config.sv rtl/soc_pkg.sv rtl/interconnect/ahb_interconnect.sv \
  work/sipeed/sdram_stream.v rtl/memory/ahb_sdram.sv dv/tb_sdram.sv
vvp work/sdram_chain.vvp
iverilog -g2012 -s tb -o work/mac.vvp evaluation/npu/mac_probe.sv evaluation/npu/tb.sv
vvp work/mac.vvp
