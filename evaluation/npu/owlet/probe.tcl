set_device GW2AR-LV18QN88C8/I7 -device_version C
add_file pages.sv
add_file ../../../evaluation/npu/owlet/stripe_memory.sv
set_option -top_module stripe_memory
set_option -verilog_std sysv2017
set_option -output_base_name stripe_memory
run syn
