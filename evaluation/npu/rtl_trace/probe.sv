// Passive simulation probe for NPU command lists. All signals sampled
// just before the rising edge. There are no ports back into the design.
module tn_profile(input wire clk);
    `define CORE tb_tn_stream.core
    `define FE tb_tn_stream.core.u_dispatch
    `define EN tb_tn_stream.core.u_engine
    wire [5:0] s=`EN.state;
    wire [15:0] i=`FE.index;
    integer f, csv, trace;
    integer residency[0:63];
    integer fetch, checks, reads, writes, pads, tiles, j, cycle;
    integer patch_requests, patch_reads;
    bit capture;
    wire accepted_write=`EN.req && `EN.ready && `EN.write_en;
    task automatic clear_counts;
        begin
            for (j=0;j<64;j=j+1) residency[j]=0;
            fetch=0; checks=0; reads=0; writes=0; pads=0; tiles=0;
            cycle=0; capture=0; patch_requests=0; patch_reads=0;
        end
    endtask
    initial begin
`ifdef TN_LAYER_TRACE
        f=$fopen("work/npu_profile/npu/states.csv","w");
`elsif TN_DWPW_TRACE
        f=$fopen("work/dw_pw/npu/states.csv","w");
`elsif TN_PED_TRACE
        f=$fopen("work/rtl_trace/npu/states.csv","w");
        csv=$fopen("work/rtl_trace/npu/events.csv","w");
        trace=$fopen("work/rtl_trace/npu/first_group.csv","w");
`endif
`ifdef TN_LAYER_TRACE
        $fdisplay(f,"count,index,fetch,checks,reads,writes,pad_words,tiles,patch_requests,patch_reads,state_histogram");
`else
        $fdisplay(f,"count,index,fetch,checks,reads,writes,pad_words,tiles,state_histogram");
`endif
`ifdef TN_PED_TRACE
        $fdisplay(csv,"index,cycle,state,issue,acc,tag,scaled,packed_tag,packed_byte,addr,data,rhs,write");
        $fdisplay(trace,"index,cycle,state,k,mac_valid,issue,scale_valid,tag,packed_valid,packed_tag,req,ready,ack,xrow0,w_even,w_odd,channel");
`endif
        clear_counts();
    end
    always @(posedge clk) begin
        if (!`FE.rst_n || `FE.list_start) clear_counts();
`ifdef TN_LAYER_TRACE
        else begin
`elsif TN_DWPW_TRACE
        else if (`FE.count==54 || `FE.count==99) begin
`else
        else if (`FE.count==128 || `FE.count==134) begin
`endif
            if (`FE.state==`FE.FETCH || `FE.state==`FE.DATA) fetch=fetch+1;
            if (`FE.state==`FE.CHECK) checks=checks+1;
            if (`FE.op_valid) begin
                residency[s]=residency[s]+1;
                // Count physical DMA transfers at the same boundary as the CSR.
                // Broadcast and prefetch decouple engine reads from pin traffic.
                if (`CORE.dma_valid && `CORE.dma_ready) begin
                    if (`CORE.dma_write) writes=writes+1;
                    else reads=reads+int'(`CORE.dma_count);
                end
                if (`EN.dense && s==`EN.XWAIT && `EN.req && `EN.ready && !`EN.write_en) begin
                    patch_requests=patch_requests+1;
                    patch_reads=patch_reads+int'(`EN.read_count);
                end
                if (`EN.dense && s==`EN.XWAIT && `EN.patch_pad) pads=pads+1;
                if (s==`EN.TILE) tiles=tiles+1;
`ifdef TN_PED_TRACE
                if (`FE.count==128 && (i==3 || i==8 || i==77 || i==97)) begin
                    if (s==`EN.ZERO && residency[`EN.ZERO]==1) capture=1;
                    if (capture) begin
                        $fdisplay(trace,"%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%08h,%08h,%08h,%0d",
                            i,cycle,s,`EN.k,`EN.mac_valid,`EN.issue_no,`EN.u_post.scale_valid,
                            `EN.u_post.tag,`EN.u_post.packed_valid,`EN.u_post.packed_tag,`EN.req,`EN.ready,`EN.ack,
                            `EN.pixels[31:0],`EN.wreg,`EN.w_odd,`EN.channel);
                        if (s==`EN.POST || s==`EN.JOIN || `EN.u_post.scale_valid ||
                            `EN.u_post.packed_valid || accepted_write)
                            $fdisplay(csv,"%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%h,%h,%h,%0d",
                                i,cycle,s,`EN.issue_no,$signed(`EN.acc),
                                `EN.u_post.scale_valid ? int'(`EN.u_post.tag) : -1,$signed(`EN.u_post.scaled),
                                `EN.u_post.packed_valid ? int'(`EN.u_post.packed_tag) : -1,
                                $signed(`EN.u_post.packed_byte),`EN.word_addr,`EN.wdata,`EN.u_post.rhs_word,accepted_write);
                        if (s==`EN.ADV) capture=0;
                    end
                end
`endif
                cycle=cycle+1;
                if (`FE.op_done || `FE.op_error) begin
                    $fwrite(f,"%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,",`FE.count,i,fetch,checks,reads,writes,pads,tiles);
`ifdef TN_LAYER_TRACE
                    $fwrite(f,"%0d,%0d,",patch_requests,patch_reads);
`endif
                    for (j=0;j<64;j=j+1) $fwrite(f,"%0d ",residency[j]);
                    $fdisplay(f,"");
                    clear_counts();
                end
            end
        end
    end
    final begin
        $fclose(f);
`ifdef TN_PED_TRACE
        $fclose(csv);
        $fclose(trace);
`endif
    end
    `undef CORE
    `undef FE
    `undef EN
endmodule
bind tb_tn_stream tn_profile profile(.clk(clk));
