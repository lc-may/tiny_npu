// NPU and the BL4 SDRAM controller. External SDRAM pins are driven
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
`ifdef TN_OVERLAP
    , output reg [31:0] dot_cycles, ahead_cycles, captures
`endif
);
    wire dma_valid, dma_write, dma_ready, dma_done;
    wire [20:0] dma_word;
    wire [10:0] dma_count;
    wire [9:0] dma_stride;
    wire [31:0] dma_wdata, dma_rdata;
    apb_tiny_npu core(.*);
`ifdef TN_OVERLAP
    // Count accepted K items through the ownership transfer at ADV. The
    // synchronous RAM, product and pair registers must all be idle at capture.
    reg [11:0] issued_k;
    wire issuing=core.u_engine.ahead || core.u_engine.state==17;
    always @(posedge clk) begin
        if (!rst_n || core.list_start) begin
            dot_cycles<=0; ahead_cycles<=0; captures<=0; issued_k<=0;
        end else if (core.go) begin
            if (core.u_engine.state==43 || core.u_engine.state==59) issued_k<=0;
            if (issuing) begin
                if (issued_k!=core.u_engine.k || issued_k>=core.u_engine.klen)
                    $fatal(1,"Skipped or duplicated K issue");
                issued_k<=issued_k+{1'b0,core.u_engine.kstep};
                dot_cycles<=dot_cycles+1'b1;
            end
            if (core.u_engine.ahead) begin
                if (core.u_engine.chunk<=4 || core.u_engine.wide_dense ||
                    core.u_engine.state==17)
                    $fatal(1,"Speculative DOT crossed a tile or duplicated foreground work");
                ahead_cycles<=ahead_cycles+1'b1;
            end
            if (core.u_engine.state==59) begin
                if (core.u_engine.mac_valid || core.u_engine.u_mac.mul_valid ||
                    core.u_engine.u_mac.pair_valid || core.u_engine.post_tail ||
                    issued_k!=core.u_engine.klen)
                    $fatal(1,"Capturing incomplete or still-live results");
                captures<=captures+1'b1;
            end
            if (core.u_engine.carry) begin
                if (core.u_engine.residual || core.u_engine.vector ||
                    !(core.u_engine.state==59 || core.u_engine.state==core.u_engine.POST))
                    $fatal(1,"Invalid pending writeback owner");
                if (core.u_engine.u_post.post_issue &&
                    core.u_engine.issue_no[3:2]>=core.u_engine.row)
                    $fatal(1,"POST overwrote a pending output word");
            end
            if (core.u_engine.u_post.pop && core.u_engine.u_post.result_valid &&
                core.u_engine.u_post.result_tag[3:2]==core.u_engine.row &&
                !core.u_engine.residual)
                $fatal(1,"Concurrent pop and replacement of the same output word");
        end
    end
`endif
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
`ifdef TN_OVERLAP
        if (core.u_engine.take_row && (core.u_engine.col!=0 ||
            core.u_engine.ahead_eligible || core.u_engine.row_pending || core.u_engine.residual ||
            core.u_engine.line_no==0 || core.u_engine.line_no>core.u_engine.hi[7:0] ||
            core.u_engine.remaining<=1 || core.u_engine.next_at_capture))
            $fatal(1,"Invalid line prefetch");
        if (core.u_engine.row_beat && (core.u_engine.col==0 ||
            core.u_engine.col>core.u_engine.last_data_col || !core.u_engine.row_sent))
            $fatal(1,"Unexpected prefetch data");
        if (issuing && core.u_engine.op==1 &&
            (core.u_engine.rgb_slot[1:0]!=core.u_engine.rgb ||
             core.u_engine.rgb_slot[5:2]*12'd3+{10'd0,core.u_engine.rgb}!=core.u_engine.k))
            $fatal(1,"Invalid RGB K/weight address");
        if (core.u_engine.weight_beat && core.u_engine.mac_valid &&
            core.u_engine.read_index[10]==core.u_engine.write_index[10])
            $fatal(1,"prefetch clobbered active weight bank");
`else
        if (core.u_engine.roll_weights && core.u_engine.begin_weights &&
            (core.u_engine.chunk>4 || core.u_engine.k!=4 || core.u_engine.og+1>=core.u_engine.yo))
            $fatal(1,"invalid rolling refill start");
        if (core.u_engine.roll_weights && core.u_engine.weight_beat) begin
            if (core.u_engine.write_index>=2044 ||
                (core.u_engine.mac_valid &&
                 core.u_engine.write_index[11:1]+1>=core.u_engine.read_index[11:1]))
                $fatal(1,"rolling refill overtook weight consumer");
        end else if (core.u_engine.weight_beat && core.u_engine.mac_valid &&
            core.u_engine.read_index[11]==core.u_engine.write_index[11])
            $fatal(1,"prefetch clobbered active weight bank");
`endif
    end
endmodule
