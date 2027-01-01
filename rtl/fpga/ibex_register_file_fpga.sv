`define TN_V2_FPGA_RF
// V2 board configuration of the Ibex dual-read register file. The low
// 24 bits use two mirrors with independent asynchronous read ports.
// A resettable valid bit per word also keeps x0 hardwired to zero.
module ibex_register_file_fpga import ibex_pkg::*; #(
    parameter base_isa_e BaseIsa = BaseIsaRV32I,
    parameter bit RV32E = 0, DummyInstructions = 0,
    parameter int unsigned DataWidth = 32,
    parameter logic [DataWidth-1:0] WordZeroVal = '0,
    parameter int unsigned CapWidth = ibex_cheriot_pkg::REGCAP_W,
    parameter logic [CapWidth-1:0] CapWordZeroVal = '0
) (
    input wire clk_i, rst_ni, test_en_i, dummy_instr_id_i, dummy_instr_wb_i,
    input ibex_mubi_t cheriot_enable_i,
    input wire [4:0] raddr_a_i, raddr_b_i, waddr_a_i,
    input wire [DataWidth-1:0] wdata_a_i,
    input wire [CapWidth-1:0] wcap_a_i,
    input wire we_a_i,
    output wire [DataWidth-1:0] rdata_a_o, rdata_b_o,
    output wire [CapWidth-1:0] rcap_a_o, rcap_b_o
);
    if (RV32E || DummyInstructions || DataWidth != 32 || BaseIsa != BaseIsaRV32I)
        initial $error("Unsupported Ibex configuration for the v2 board");
    reg [23:0] a[0:31], b[0:31];
    (* syn_ramstyle="registers" *) reg [7:0] hi[0:31];
    reg [31:0] live;
    wire write = we_a_i && |waddr_a_i;
    always @(posedge clk_i) if (write) begin
        a[waddr_a_i] <= wdata_a_i[23:0];
        b[waddr_a_i] <= wdata_a_i[23:0];
        hi[waddr_a_i] <= wdata_a_i[31:24];
    end
    always @(posedge clk_i or negedge rst_ni)
        if (!rst_ni) live <= 0;
        else if (write) live[waddr_a_i] <= 1;
    assign rdata_a_o = live[raddr_a_i] ? {hi[raddr_a_i],a[raddr_a_i]} : WordZeroVal;
    assign rdata_b_o = live[raddr_b_i] ? {hi[raddr_b_i],b[raddr_b_i]} : WordZeroVal;
    assign rcap_a_o = CapWordZeroVal;
    assign rcap_b_o = CapWordZeroVal;
endmodule
