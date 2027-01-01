# Batch build for the Tang Nano 20K. Run from fpga/build/, after building sdk/out/firmware.hex:
#   gw_sh ../build.tcl
# Check the log for warning EX3988, which means the ROM image was not found.
set ibex ../../third_party/ibex ;# lowRISC Ibex at commit f4515520
if {![info exists spi_demo]} {set spi_demo 0} ;# build_spi_demo.tcl sets this

set_device GW2AR-LV18QN88C8/I7 -device_version C
add_file ../../rtl/fpga/synthesis_defines.sv
if {![info exists npu]} {set npu 0}
if {$npu} {
    set sdram 1
    add_file ../../rtl/fpga/npu_config.sv
    add_file ../../rtl/npu/v1/tn_pool_mean.sv
    add_file ../../rtl/npu/v1/tn_window.sv
    add_file ../../rtl/npu/v1/tn_bridge.sv
    if {![info exists npu_version]} {set npu_version 1}
    set xip [expr {$npu_version == 1}]
    if {$npu_version==2} {
        add_file ../../rtl/npu/v2/compute/tn_dense_rows.sv
        add_file ../../rtl/npu/v2/compute/tn_mem_dma.sv
        add_file ../../rtl/npu/v2/compute/tn_softmax.sv
        add_file ../../rtl/npu/v2/compute/tn_route.sv
        add_file ../../rtl/npu/v2/frontend/op_dispatch.sv
        add_file ../../rtl/npu/v2/top/apb_tiny_npu.sv
    } elseif {$npu_version==1} {
        add_file ../../rtl/npu/v1/tn_dense_rows.sv
        add_file ../../rtl/npu/v1/tn_mem_dma.sv
        add_file ../../rtl/npu/v1/tn_softmax.sv
        add_file ../../rtl/npu/v1/tn_route.sv
        add_file ../../rtl/npu/v1/op_dispatch.sv
    } else {error "Unknown NPU version"}
    if {$npu_version==2} {
        add_file ../../rtl/npu/v2/compute/tn_mac.sv
    } else {add_file ../../rtl/npu/v1/tn_mac.sv}
    if {$npu_version==2} {
        add_file ../../rtl/npu/v2/compute/tn_quant.sv
        add_file ../../rtl/npu/v2/compute/tn_operand_cache.sv
    } else {
        add_file ../../rtl/npu/v1/tn_quant.sv
        add_file ../../rtl/npu/v1/tn_operand_cache.sv
    }
    add_file ../../rtl/npu/v1/tn_geometry.sv
    if {$npu_version==2} {
        add_file ../../rtl/npu/v2/compute/tn_gap.sv
    } else {add_file ../../rtl/npu/v1/tn_gap.sv}
    if {$npu_version==2} {
        add_file ../../rtl/npu/v2/compute/tn_post.sv
    } else {add_file ../../rtl/npu/v1/tn_post.sv}
    if {$npu_version==2} {
        add_file ../../rtl/npu/v2/compute/tn_engine.sv
    } else {add_file ../../rtl/npu/v1/tn_engine.sv}
    if {$npu_version==1} {add_file ../../rtl/npu/v1/apb_tiny_npu.sv}
}
if {![info exists sdram]} {set sdram 0}
if {$sdram} {
    add_file ../../rtl/fpga/sdram_config.sv
    if {$npu} {
        add_file ../../work/sipeed/npu_pll.v
        add_file ../../rtl/memory/tn_sdram_bl4.sv
    } else {
        add_file ../../work/sipeed/gowin_rpll.v
        add_file ../../work/sipeed/sdram.v
    }
    add_file ../../rtl/memory/ahb_sdram.sv
}
if {![info exists xip]} {set xip 0}
if {$xip} {
    if {![file exists ../../sdk/out/boot.hex]} {error "Build sdk/out/boot.hex first"}
    add_file ../../rtl/fpga/xip_config.sv
    add_file ../../rtl/memory/ahb_flash_xip.sv
    set_option -use_mspi_as_gpio 1
} elseif {$npu && $npu_version==2} {
    if {![file exists ../../sdk/out/boot_uart.hex]} {error "Build sdk/out/boot_uart.hex first"}
} elseif {$spi_demo} {
    if {![file exists ../../sdk/out/firmware_spi_demo.hex]} {error "Run make -C sdk spi_demo from the repository root first"}
} elseif {![file exists ../../sdk/out/firmware.hex]} {
    error "Run make -C sdk firmware from the repository root first"
}

add_file $ibex/rtl/ibex_pkg.sv
add_file $ibex/rtl/ibex_cheriot_pkg.sv
if {$npu && $npu_version==2} {
    add_file ../../rtl/fpga/ibex_register_file_fpga.sv
}
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_util_pkg.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_secded_pkg.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_mubi_pkg.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_cipher_pkg.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_count_pkg.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim_generic/rtl/prim_ram_1p_pkg.sv
add_file $ibex/rtl/ibex_top.sv
add_file $ibex/rtl/ibex_core.sv
add_file $ibex/rtl/ibex_alu.sv
add_file $ibex/rtl/ibex_branch_predict.sv
add_file $ibex/rtl/ibex_cheriot_ex.sv
add_file $ibex/rtl/ibex_compressed_decoder.sv
add_file $ibex/rtl/ibex_controller.sv
add_file $ibex/rtl/ibex_counter.sv
add_file $ibex/rtl/ibex_cs_registers.sv
add_file $ibex/rtl/ibex_csr.sv
add_file $ibex/rtl/ibex_decoder.sv
add_file $ibex/rtl/ibex_dummy_instr.sv
add_file $ibex/rtl/ibex_ex_block.sv
add_file $ibex/rtl/ibex_fetch_fifo.sv
add_file $ibex/rtl/ibex_icache.sv
add_file $ibex/rtl/ibex_id_stage.sv
add_file $ibex/rtl/ibex_if_stage.sv
add_file $ibex/rtl/ibex_lockstep.sv
add_file $ibex/rtl/ibex_load_store_unit.sv
add_file $ibex/rtl/ibex_multdiv_fast.sv
add_file $ibex/rtl/ibex_multdiv_slow.sv
add_file $ibex/rtl/ibex_pmp.sv
add_file $ibex/rtl/ibex_prefetch_buffer.sv
add_file $ibex/rtl/ibex_register_file_ff.sv
add_file $ibex/rtl/ibex_wb_stage.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_secded_inv_39_32_enc.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_secded_inv_39_32_dec.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_secded_inv_64_57_enc.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_secded_inv_64_57_dec.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_lfsr.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim/rtl/prim_count.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim_generic/rtl/prim_buf.sv
add_file $ibex/vendor/lowrisc_ip/ip/prim_generic/rtl/prim_flop.sv

add_file ../../rtl/soc_pkg.sv
add_file ../../rtl/core/prim_clock_gating.sv
add_file ../../rtl/core/ibex_ahb_cpu.sv
add_file ../../rtl/fpga/fpga_top.sv
if {$spi_demo} {add_file ../../rtl/fpga/fpga_top_spi_demo.sv}
add_file ../../rtl/fpga/ahb_selftest_master.sv
add_file ../../rtl/soc_top.sv
add_file ../../rtl/interconnect/obi_to_ahb_adapter.sv
add_file ../../rtl/interconnect/ahb_interconnect.sv
add_file ../../rtl/interconnect/ahb_to_apb_bridge.sv
add_file ../../rtl/memory/ahb_rom.sv
add_file ../../rtl/memory/ahb_sram.sv
add_file ../../rtl/peripherals/apb_uart.sv
add_file ../../rtl/peripherals/apb_spi.sv
add_file ../../rtl/peripherals/apb_gpio.sv
add_file ../../rtl/peripherals/apb_timer.sv
if {$xip} {
    # Gowin uses only the last CST. Supply a single fully constrained file.
    set combined [open tangnano20k_xip.cst w]
    foreach path {../tangnano20k.cst ../flash.cst} {
        set src [open $path r]
        puts $combined [read $src]
        close $src
    }
    close $combined
    add_file tangnano20k_xip.cst
} else {
    add_file ../tangnano20k.cst
}
add_file ../tangnano20k.sdc

set_option -output_base_name [expr {$spi_demo ? "tangnano20k_spi_demo" : "tangnano20k_soc"}]
if {$xip} {set_option -output_base_name tangnano20k_xip}
if {$sdram} {set_option -output_base_name tangnano20k_sdram}
if {$npu} {set_option -output_base_name [expr {$npu_version==2 ? "tangnano20k_npu_v2" : "tangnano20k_npu"}]}
set_option -top_module [expr {$spi_demo ? "fpga_top_spi_demo" : "fpga_top"}]
set_option -verilog_std sysv2017
set_option -include_path "$ibex/vendor/lowrisc_ip/ip/prim/rtl;$ibex/rtl;$ibex/vendor/lowrisc_ip/dv/sv/dv_utils"

# The v2 MAC/POST overlap uses the timing-closed GW2AR-18C placement.
if {$npu && $npu_version==2} {set_option -place_option 1}
run all
