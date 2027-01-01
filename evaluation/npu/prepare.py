"""Generate a disposable APB probe build from the current XIP design."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
ops = "--ops" in sys.argv
sd = ops or "--sdram" in sys.argv
out = root / ("work/npu_ops" if ops else "work/npu_probe_sd" if sd else "work/npu_probe")
out.mkdir(parents=True, exist_ok=True)


def emit(source, name, replacements):
    data = (root / source).read_text(encoding="utf-8")
    for old, new in replacements:
        if data.count(old) != 1:
            raise ValueError(f"Expected one occurrence in {source}: {old!r}")
        data = data.replace(old, new)
    (out / name).write_text(data, encoding="utf-8")


# Use the unused 0x5000 page on the SPI leg for the experiment only.
emit("rtl/interconnect/ahb_to_apb_bridge.sv", "ahb_to_apb_bridge.sv", [
    ("in_apb_block(haddr, SPI_BASE) ||",
     "in_apb_block(haddr, 32'h4000_5000) || in_apb_block(haddr, SPI_BASE) ||"),
    ("in_apb_block(paddr, SPI_BASE);",
     "in_apb_block(paddr, SPI_BASE) || in_apb_block(paddr, 32'h4000_5000);"),
])
shim = """    wire probe_hit = apb_paddr[14];
    wire [31:0] probe_data;
    apb_mac_probe u_probe (
        .clk(clk), .rst_n(rst_sys_n), .sel(psel_spi && probe_hit),
        .en(apb_penable), .wr(apb_pwrite), .addr(apb_paddr[11:0]),
        .wd(apb_pwdata), .strb(apb_pstrb), .rd(probe_data)
    );
"""
extra = []
if ops:
    shim = (Path(__file__).parent / "operators/attach.sv.in").read_text()
    extra = [
        ("    ahb_sdram u_sdram (", """    wire op_req, op_ready, op_ack;
    wire [20:0] op_word;
    wire [31:0] op_rdata;
    ahb_sdram u_sdram ("""),
        (".dma_valid(1'b0)", ".dma_valid(op_req)"),
        (".dma_word(21'd0)", ".dma_word(op_word)"),
        (".dma_ready(), .dma_done(), .dma_rdata()",
         ".dma_ready(op_ready), .dma_done(op_ack), .dma_rdata(op_rdata)"),
    ]
emit("rtl/soc_top.sv", "soc_top.sv", extra + [
    ("    ahb_to_apb_bridge u_bridge (", shim + "\n    ahb_to_apb_bridge u_bridge ("),
    (".prdata_spi   (prdata_spi),", ".prdata_spi   (probe_hit ? probe_data : prdata_spi),"),
    (".psel         (psel_spi),", ".psel         (psel_spi && !probe_hit),"),
])
emit("fpga/build.tcl", "probe.tcl", [
    ("if {![info exists sdram]} {set sdram 0}", f"set sdram {int(sd)}"),
    ("if {![info exists xip]} {set xip 0}", "set xip 1"),
    ("add_file ../../rtl/soc_top.sv",
     ("add_file ../../rtl/npu/v1/op_dispatch.sv\n" if ops else "") +
     "add_file ../../evaluation/npu/mac_probe.sv\nadd_file soc_top.sv"),
    ("add_file ../../rtl/interconnect/ahb_to_apb_bridge.sv",
     "add_file ahb_to_apb_bridge.sv"),
    ("../tangnano20k.cst ../flash.cst", "../../fpga/tangnano20k.cst ../../fpga/flash.cst"),
    ("add_file ../tangnano20k.cst", "add_file ../../fpga/tangnano20k.cst"),
    ("add_file ../tangnano20k.sdc", "add_file ../../fpga/tangnano20k.sdc"),
    ("set_option -output_base_name tangnano20k_xip", "set_option -output_base_name probe"),
    ("set_option -output_base_name tangnano20k_sdram", "set_option -output_base_name probe"),
])
