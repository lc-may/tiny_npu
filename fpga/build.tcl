# Batch build for the Tang Nano 20K. Run from fpga/build/, after building sdk/out/firmware.hex:
#   gw_sh ../build.tcl
# Check the log for warning EX3988, which means the ROM image was not found.
set ibex ../../third_party/ibex ;# lowRISC Ibex at commit f4515520
if {![info exists spi_demo]} {set spi_demo 0} ;# build_spi_demo.tcl sets this

set_device GW2AR-LV18QN88C8/I7 -device_version C
add_file ../../rtl/fpga/synthesis_defines.sv
if {![info exists npu]} {set npu 0}
if {![info exists mac32]} {set mac32 0}
if {![info exists yolo]} {set yolo 0}
if {![info exists silu]} {set silu 0}
if {![info exists early]} {set early 0}
if {![info exists route_reg]} {set route_reg 0}
if {![info exists post_overlap]} {set post_overlap 0}
if {$npu} {
    set sdram 1
    set xip 1
    add_file ../../rtl/fpga/npu_config.sv
    if {$mac32} {add_file ../../rtl/fpga/npu32_config.sv}
    if {$yolo} {
        add_file ../../rtl/fpga/yolo_config.sv
        if {$silu} {add_file ../../rtl/fpga/silu_config.sv}
        if {$early} {add_file ../../rtl/fpga/early_config.sv}
        if {$route_reg} {add_file ../../rtl/fpga/route_reg_config.sv}
        if {$post_overlap} {add_file ../../rtl/fpga/post_overlap_config.sv}
        if {[info exists p1]} {
            add_file ../../rtl/fpga/p1_${p1}_config.sv
            add_file ../../rtl/npu/tn_pool_mean.sv
            if {$p1 eq "mul" || $p1 eq "full"} {add_file ../../rtl/npu/tn_mul.sv}
        }
        if {[info exists p2]} {
            if {$p2 in {p0 p1 p2 p3 p4 p5 p6}} {add_file ../../rtl/fpga/p2_full_pipe_config.sv}
            if {$p2 in {p1 p2 p3 p4 p5 p6}} {
                add_file ../../rtl/fpga/p2_p0_config.sv
            }
            if {$p2 in {p2 p3 p4 p5 p6}} {add_file ../../rtl/fpga/p2_p1_config.sv}
            if {$p2 in {p3 p4 p5 p6}} {add_file ../../rtl/fpga/p2_p2_config.sv}
            add_file ../../rtl/fpga/p2_${p2}_config.sv
            if {$p2 in {p4 p5 p6}} {add_file ../../rtl/npu/tn_dense_rows.sv}
            # DMA and its consumers must see the same TN_STREAM_OPS definition.
            if {$p2 in {p1 p2 p3 p4 p5 p6}} {add_file ../../rtl/npu/tn_mem_dma.sv}
            if {$p2 in {p2 p3 p4 p5 p6}} {add_file ../../rtl/npu/tn_window.sv}
            if {$p2 in {full full_timed full_pipe p0 p1 p2 p3 p4 p5 p6}} {
                add_file ../../rtl/npu/tn_softmax.sv
            }
        }
        add_file ../../rtl/npu/tn_route.sv
    }
    add_file ../../rtl/npu/tn_bridge.sv
    add_file ../../rtl/npu/op_dispatch.sv
    add_file ../../rtl/npu/tn_mac.sv
    add_file ../../rtl/npu/tn_quant.sv
    add_file ../../rtl/npu/tn_geometry.sv
    add_file ../../rtl/npu/tn_operand_cache.sv
    add_file ../../rtl/npu/tn_gap.sv
    add_file ../../rtl/npu/tn_post.sv
    add_file ../../rtl/npu/tn_engine.sv
    add_file ../../rtl/npu/apb_tiny_npu.sv
}
if {![info exists sdram]} {set sdram 0}
if {$sdram} {
    add_file ../../rtl/fpga/sdram_config.sv
    if {$npu} {
        add_file ../../work/sipeed/npu_pll.v
        if {[info exists p2] && $p2 in {p1 p2 p3 p4 p5 p6}} {
            add_file ../../rtl/memory/tn_sdram_bl4.sv
        } else {
            add_file ../../work/sipeed/sdram_stream.v
        }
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
} elseif {$spi_demo} {
    if {![file exists ../../sdk/out/firmware_spi_demo.hex]} {error "Run make -C sdk spi_demo from the repository root first"}
} elseif {![file exists ../../sdk/out/firmware.hex]} {
    error "Run make -C sdk firmware from the repository root first"
}

add_file $ibex/rtl/ibex_pkg.sv
add_file $ibex/rtl/ibex_cheriot_pkg.sv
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
if {$npu} {set_option -output_base_name tangnano20k_npu}
if {$mac32} {set_option -output_base_name tangnano20k_npu32}
if {$yolo} {set_option -output_base_name [expr {$mac32 ? "tangnano20k_yolo32" : "tangnano20k_yolo"}]}
if {$silu} {set_option -output_base_name tangnano20k_silu}
if {$early} {set_option -output_base_name tangnano20k_early}
if {$route_reg} {set_option -output_base_name tangnano20k_route_reg}
if {$post_overlap} {set_option -output_base_name tangnano20k_post_overlap}
if {[info exists same_upper] && $same_upper} {set_option -output_base_name tangnano20k_same_upper}
if {[info exists p1]} {set_option -output_base_name tangnano20k_p1_$p1}
if {[info exists p2]} {set_option -output_base_name tangnano20k_p2_$p2}
set_option -top_module [expr {$spi_demo ? "fpga_top_spi_demo" : "fpga_top"}]
set_option -verilog_std sysv2017
set_option -include_path "$ibex/vendor/lowrisc_ip/ip/prim/rtl;$ibex/rtl;$ibex/vendor/lowrisc_ip/dv/sv/dv_utils"

run all
