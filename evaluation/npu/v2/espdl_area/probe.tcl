# Launch in a separate build directory per top module.
set_device GW2AR-LV18QN88C8/I7 -device_version C
add_file [file join [file dirname [info script]] probes.sv]
set_option -top_module $::env(TN_AREA_TOP)
set_option -verilog_std sysv2017
set_option -output_base_name estimate
if {$::env(TN_AREA_TOP) eq "area_harness" || $::env(TN_AREA_TOP) eq "area_two"} {
    run all
} else {
    run syn
}
