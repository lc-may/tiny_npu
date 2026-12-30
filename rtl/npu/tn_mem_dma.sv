// P1 DMA. The consumer still sees one ack per logical word. Only independent
// ADD/MUL inputs may pass writes to a disjoint output slot. All other reads
// are ordered after stores. The pin controller accepts one stream at a time.
module tn_mem_dma (
    input wire clk, rst_n, go,
    input wire [511:0] desc,
    input wire [18:0] vector_words,
    input wire request_valid, request_write,
    input wire [20:0] request_word,
    input wire [10:0] request_count,
    input wire [9:0] request_stride,
    input wire [31:0] data_wdata,
    output wire request_ready, drained,
`ifdef TN_STREAM_OPS
    output wire read_ready, write_ready,
`endif
    output reg posted_ack, response_done,
    output reg [31:0] response_data,
    output wire dma_valid, dma_write,
    output wire [20:0] dma_word,
    output wire [10:0] dma_count,
    output wire [9:0] dma_stride,
    output wire [31:0] dma_wdata,
    input wire dma_ready, dma_done,
    input wire [31:0] dma_rdata
);
    // A bank holds eight OC4 words from each input. Reserve before queuing
    // the LHS and release only after the consumer takes the final RHS.
    wire mul=desc[7:0]==19;
`ifdef TN_P5
    // Keep the two existing eight-word banks. Split at pixel boundaries
    // only when a broadcast dimension changes the read pattern.
    wire ew=desc[7:0]==22;
    wire bh=ew && desc[291], bw=ew && desc[292], bc=ew && desc[293];
    reg [7:0] col;
    reg [20:0] row_rhs;
    wire end_row=col==desc[215:208]-1'b1;
    wire channel=(mul && desc[448]) || bh || bw || bc;
    wire vector=go && (desc[7:0]==4 || mul || ew);
`else
    wire bc=0;
    wire vector=go && (desc[7:0]==4 || mul);
    wire channel=mul && desc[448];
`endif
    wire scalar=mul && desc[449];
    wire [8:0] groups=desc[242+:9];
    reg running, producer, side, consumer, operand;
    reg [1:0] reserved, filled;
    reg [2:0] pos, last[0:1];
    reg [18:0] remaining;
    reg [8:0] channel_left;
    reg [20:0] lhs, rhs;
    wire [3:0] length=channel && channel_left<8 ? channel_left[3:0] :
                      remaining<8 ? remaining[3:0] : 4'd8;
    wire [20:0] next_rhs=rhs+{17'b0,(bc ? 4'd1 : length)};
    wire start=vector && request_valid && !running;
    wire hit=filled[consumer] && running;
    wire take=vector && request_valid && !request_write && hit;
    wire release_bank=take && operand && pos==last[consumer];

    // Independent read descriptor and posted write FIFOs. Pointer MSBs
    // distinguish empty from full. Keep the chosen request stable on stalls.
    reg [44:0] reads[0:3]; // vector, bank, side, stride, count, word
    reg [52:0] writes[0:7];
    reg [2:0] rp, rt;
    reg [3:0] wp, wt;
    wire read_full=rt==(rp^3'd4);
    wire write_full=wt==(wp^4'd8);
    wire [3:0] level=wt-wp;
    wire prefetch=running && remaining!=0 && (side || !reserved[producer]);
    wire enqueue=!read_full && (prefetch || (!vector && request_valid && !request_write));
    wire store=request_valid && request_write && !write_full;
`ifdef TN_STREAM_OPS
    // Expose the same two FIFO conditions to the local sequencers. They
    // know the direction before the engine's shared DMA mux resolves it.
    assign read_ready=vector ? hit : !read_full;
    assign write_ready=!write_full;
    assign request_ready=request_write ? write_ready : read_ready;
`else
    assign request_ready=request_write ? !write_full : vector ? hit : !read_full;
`endif
    always @(posedge clk) begin
        if (enqueue) reads[rt[1:0]]<=prefetch ?
            {1'b1,producer,side,9'd0,!(side && scalar),7'd0,(side && bc ? 4'd1 : length),side ? rhs : lhs} :
            {3'd0,request_stride,request_count,request_word};
        if (store) writes[wt[2:0]]<={request_word,data_wdata};
        if (enqueue && prefetch && side) last[producer]<=length[2:0]-1'b1;
    end
    wire [44:0] head=reads[rp[1:0]];
    wire [52:0] front=writes[wp[2:0]];
    reg reading, writing, stalled, held_write;
    reg [10:0] left;
    reg [2:0] tag, offset;
    wire [4:0] location={tag[1:0],offset};
    wire read_beat=reading && dma_done;
    wire read_end=read_beat && left==1;
    wire fill_bank=read_end && tag[2] && tag[0];
    // Drain ordinary writes in order and chain same-page data. Prefetch
    // gets priority below the high watermark, with at most four reads
    // reserved across both banks. Stop issuing writes to turn the bus.
    wire want_read=rt!=rp && (wt==wp || (running && level<4));
    assign dma_write=stalled ? held_write : !want_read;
    assign dma_valid=!reading && (dma_write ? wt!=wp : !writing && rt!=rp);
    assign dma_word=dma_write ? front[52:32] : head[20:0];
    assign dma_wdata=front[31:0];
    assign dma_count=dma_write ? 11'd1 : head[31:21];
    assign dma_stride=dma_write ? 10'd1 : head[41:32];
    wire accept=dma_valid && dma_ready;
    wire send_read=accept && !dma_write;
    wire send_write=accept && dma_write;
    assign drained=wt==wp && !writing && rt==rp && !reading;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rp<=0; rt<=0; wp<=0; wt<=0;
            reading<=0; writing<=0; stalled<=0;
            posted_ack<=0; response_done<=0;
        end else begin
            stalled<=dma_valid && !dma_ready;
            held_write<=dma_write;
            posted_ack<=store;
            response_done<=take || (read_beat && !tag[2]);
            if (enqueue) rt<=rt+1'b1;
            if (store) wt<=wt+1'b1;
            if (send_write) begin wp<=wp+1'b1; writing<=1; end
            else if (dma_done) writing<=0;
            if (send_read) begin
                rp<=rp+1'b1; reading<=1;
                tag<=head[44:42]; left<=head[31:21]; offset<=0;
            end else if (read_beat) begin
                left<=left-1'b1; offset<=offset+1'b1;
                if (read_end) reading<=0;
            end
        end
    end
    reg [31:0] buffer_mem[0:31];
    always @(posedge clk) begin
        if (read_beat && tag[2]) buffer_mem[location]<=dma_rdata;
        response_data<=running ? buffer_mem[{consumer,operand,(operand && bc ? 3'd0 : pos)}] : dma_rdata;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            running<=0; reserved<=0; filled<=0;
        end else if (!go) begin
            running<=0; reserved<=0; filled<=0;
        end else if (start) begin
            // request_valid cannot rise until CHECK_SIZE has passed.
            running<=1; producer<=0; consumer<=0; operand<=0; side<=0; pos<=0;
            remaining<=vector_words; channel_left<=groups;
            lhs<=desc[34+:21]; rhs<=desc[66+:21];
`ifdef TN_P5
            col<=0; row_rhs<=desc[66+:21];
`endif
        end else if (running) begin
            if (enqueue) begin
                side<=!side;
                if (!side) reserved[producer]<=1;
                else begin
                    producer<=!producer;
                    remaining<=remaining-{15'b0,length};
                    lhs<=lhs+{17'b0,length};
                    if (channel && channel_left<=8) begin
                        channel_left<=groups;
`ifdef TN_P5
                        col<=end_row ? 8'd0 : col+1'b1;
                        if (mul || (bh && end_row)) rhs<=desc[66+:21];
                        else if (bw && !end_row) rhs<=row_rhs;
                        else begin
                            rhs<=next_rhs;
                            row_rhs<=next_rhs;
                        end
`else
                        rhs<=desc[66+:21];
`endif
                    end else if (!scalar) begin
                        channel_left<=channel_left-{5'b0,length};
                        if (!bc) rhs<=next_rhs;
                    end
                end
            end
            if (fill_bank) filled[tag[1]]<=1;
            if (take) begin
                operand<=!operand;
                if (operand) pos<=pos+1'b1;
                if (release_bank) begin
                    reserved[consumer]<=0; filled[consumer]<=0;
                    pos<=0; consumer<=!consumer;
                end
            end
        end
    end
endmodule
