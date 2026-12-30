// Exhaustive equivalence check for the signed-byte RELU datapath.
// Compile with tn_post.sv and tn_quant.sv.
module tb_tn_clip;
    tn_post dut(
        .clk(1'b0),.rst_n(1'b1),.d(512'd0),.issue_no(4'd0),.qi(4'd0),
        .og(10'd0),.row(2'd0),.last_row(2'd0),.acc(32'd0),.rdata(32'd0),
        .load_param(1'b0),.load_vector(1'b0),.load_rhs(1'b0),.store_gap(1'b0),
        .gap_byte(8'd0),.launch(1'b0),.clear_tile(1'b0),.post_issue(1'b0),
        .packed_byte(),.post_act(8'd0),.join_issue(1'b0),.join_mode(1'b0),.can_write(),.early_write(),
        .start_tail(),.post_tail(),.tile_done(),.join_done(),.word_data());
    integer value,minimum,maximum;
    reg signed [7:0] x,lo,hi;
    reg signed [33:0] extended_value;
    integer count=0;
    initial begin
        for (value=-128;value<128;value=value+1) begin
            x=value;
            extended_value={{26{x[7]}},x};
            for (minimum=-128;minimum<128;minimum=minimum+1) begin
                lo=minimum;
                for (maximum=-128;maximum<128;maximum=maximum+1) begin
                    hi=maximum;
                    if (dut.clip(extended_value,lo,hi)!==dut.clip_i8(x,lo,hi))
                        $fatal(1,"clip mismatch x=%0d lo=%0d hi=%0d",value,minimum,maximum);
                    count=count+1;
                end
            end
        end
        $display("PASS clipping %0d INT8 triples",count);
        $finish;
    end
endmodule
