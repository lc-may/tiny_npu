// The PLL model retains the 2:1 CPU/NPU ratio. SRAM-only code does not
// use SDRAM data. All other logic, including the boot ROM, is real RTL.
module Gowin_rPLL_nes(
    input wire clkin, reset,
    output wire lock, clkout, clkoutp, output reg clkcpu=0
);
    assign lock=!reset;
    assign clkout=clkin;
    assign clkoutp=!clkin;
    always @(posedge clkin) clkcpu<=!clkcpu;
endmodule

module tb_no_xip(
    input wire clk, rst, s2, rx,
    output wire tx, cpu_clk, reset_n, ready, err, wr, transfer, selected,
    output wire [31:0] addr
);
    fpga_top #(.POR_BITS(5)) dut(
        .clk_27m(clk), .btn_s1(rst), .btn_s2(s2), .uart_rx(rx), .uart_tx(tx), .spi_miso(1'b0)
    );
    assign cpu_clk=dut.sys_clk;
    assign reset_n=dut.rst_sync[1];
    assign ready=dut.u_soc.cpu_hready;
    assign err=dut.u_soc.cpu_hresp;
    assign addr=dut.u_soc.cpu_haddr;
    assign wr=dut.u_soc.cpu_hwrite;
    assign transfer=dut.u_soc.cpu_htrans[1];
    assign selected=dut.u_soc.imem_hsel || dut.u_soc.dmem_hsel || dut.u_soc.sd_sel || dut.u_soc.bridge_hsel;
`ifdef TANG_XIP
    initial $fatal(1, "Unexpected XIP macro");
`endif
endmodule
