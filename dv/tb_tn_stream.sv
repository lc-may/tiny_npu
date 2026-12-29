// NPU and the selected SDRAM controller. External SDRAM pins are driven
// by the CAS=2 memory model in tb_npu.cpp.
module tb_tn_stream (
    input wire clk, rst_n, sel, en, wr,
    input wire [11:0] addr,
    input wire [31:0] wd,
    input wire [3:0] strb,
    output wire [31:0] rd,
    input wire dq_en, input wire [31:0] dq_in,
    output wire [31:0] dq_out, output wire [10:0] a,
    output wire [1:0] ba, output wire [2:0] cmd, output wire [3:0] mask
);
    wire dma_valid, dma_write, dma_ready, dma_done;
    wire [20:0] dma_word;
    wire [10:0] dma_count;
    wire [9:0] dma_stride;
    wire [31:0] dma_wdata, dma_rdata;
    apb_tiny_npu core(.*);
    wire [31:0] dq;
    assign dq=dq_en ? dq_in : 32'bz;
    assign dq_out=dq;
    ahb_sdram mem (
        .clk(clk), .rst_n(rst_n), .clk_sdram(~clk), .hsel(1'b0),
        .hready(1'b1), .hwrite(1'b0), .htrans(2'd0), .hsize(3'd2), .haddr(23'd0),
        .hwdata(32'd0), .hrdata(), .hreadyout(), .hresp(),
        .O_sdram_clk(), .O_sdram_cke(), .O_sdram_cs_n(), .O_sdram_ras_n(cmd[2]),
        .O_sdram_cas_n(cmd[1]), .O_sdram_wen_n(cmd[0]), .O_sdram_addr(a),
        .O_sdram_ba(ba), .O_sdram_dqm(mask), .IO_sdram_dq(dq), .*
    );
`ifdef TN_MEM_DMA
    // Cross-check the physical DMA handshakes separately from the
    // consumer counters. Speculation may change order, never word counts.
    reg [31:0] reads, writes;
    always @(posedge clk) begin
        if (!rst_n || core.list_start) begin
            reads<=0; writes<=0;
        end else if (core.go && dma_valid && dma_ready) begin
            if (dma_write) writes<=writes+1'b1;
            else reads<=reads+{21'b0,dma_count};
        end
        if (rst_n && (core.finished || core.failed)) begin
            if (reads!=core.reads || writes!=core.writes || !core.drained)
                $fatal(1,"DMA traffic mismatch or early retirement");
        end
`ifdef TN_DENSE_ROWS
        // Rolling refill is legal only during the final spatial group.
        // Protect the current RAM address AND the preceding synchronous
        // read pair still in flight, even when the DMA returns every cycle.
        if (core.u_engine.roll_weights && core.u_engine.begin_weights &&
            (core.u_engine.chunk>4 || core.u_engine.k!=4 || core.u_engine.og+1>=core.u_engine.yo))
            $fatal(1,"invalid rolling refill start");
        if (core.u_engine.roll_weights && core.u_engine.weight_beat) begin
            if (core.u_engine.write_index>=2044 ||
                (core.u_engine.mac_valid &&
                 core.u_engine.write_index[11:1]+1>=core.u_engine.read_index[11:1]))
                $fatal(1,"rolling refill overtook weight consumer");
        end else
`endif
        if (core.u_engine.weight_beat && core.u_engine.mac_valid &&
            core.u_engine.read_index[11]==core.u_engine.write_index[11])
            $fatal(1,"prefetch clobbered active weight bank");
    end
`endif
endmodule
