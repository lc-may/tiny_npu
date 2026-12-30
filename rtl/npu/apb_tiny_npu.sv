// TinyNPU 顶层，位于 54 MHz 域。tn_bridge 已完成 CPU 时钟域转换。
// 取指和计算共用控制器的一条 DMA 通道。go=0 时前端逐字取描述符；
// go=1 时执行器拥有端口，最后一次写应答返回后才能切回前端。
// 这里的 reads/writes 是张量 DMA 字数，不包含描述符取指和 CPU 访问。
module apb_tiny_npu (
    input wire clk, rst_n, sel, en, wr,
    input wire [11:0] addr,
    input wire [31:0] wd,
    input wire [3:0] strb,
    output wire [31:0] rd,
    output wire dma_valid, dma_write,
    output wire [20:0] dma_word,
    output wire [10:0] dma_count, output wire [9:0] dma_stride,
    output wire [31:0] dma_wdata,
    input wire dma_ready, dma_done,
    input wire [31:0] dma_rdata
);
    wire go, finished, failed, fetch, req, write_en, list_start;
    wire [20:0] pc, data_addr;
    wire [10:0] data_count;
    wire [9:0] data_stride;
    wire [511:0] desc;
    wire [31:0] csr;
    reg [31:0] reads, writes;
    wire request_valid=go ? req : fetch;
    wire [20:0] request_word=go ? data_addr : pc;
    wire request_write=go && write_en;
`ifdef TN_P0_FAST
    wire [10:0] request_count=go ? data_count : 11'd16;
`else
    wire [10:0] request_count=go ? data_count : 11'd1;
`endif
    wire [9:0] request_stride=go ? data_stride : 10'd1;
    wire [31:0] data_wdata;
    wire request_ready;
`ifdef TN_MEM_DMA
    wire drained, posted_ack, response_done;
    wire [31:0] response_data;
    wire [18:0] vector_words;
`ifdef TN_STREAM_OPS
    wire read_ready, write_ready;
`endif
    tn_mem_dma u_dma(.*);
`else
`ifdef TN_P0_WRITE
    // Up to three posted stores (output register, spill slot, controller).
    // Count from enqueue through physical completion, including a same-page
    // handoff where dma_done and dma_ready can be true on the same cycle.
    reg [1:0] stores;
    wire drained=stores==0;
    wire read_done=dma_done && drained;
    reg posted_ack;
`else
    wire read_done=dma_done;
`endif
`ifdef TN_P2_DMA_ACK
    // 物理控制器每拍可返回一字。将应答与读数据同步打一拍，在
    // SDRAM 数据寄存器和执行器写入/量化路径之间建立时序边界。
    // 上游仍在等待本次应答，所以延迟后的最后一字才释放 DMA 所有权。
    reg response_valid_q;
    reg [31:0] response_data_q;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) response_valid_q<=0;
        else response_valid_q<=read_done;
    always @(posedge clk) response_data_q<=dma_rdata;
    wire response_done=response_valid_q;
    wire [31:0] response_data=response_data_q;
`else
    wire response_done=read_done;
    wire [31:0] response_data=dma_rdata;
`endif
`ifdef TN_P2_DMA
    // 单项请求寄存器隔开执行器的大扇出译码和 SDRAM 控制器。
    // 接受请求后上游即进入等待应答态；寄存器保存完整 DMA 描述直到
    // 物理控制器 ready。每个 done 仍直达上游，突发最后一个 done
    // 之前上游不会发下一项请求。CPU 和刷新仲裁可任意延长物理等待。
    reg pending;
    reg [20:0] queued_word;
    reg queued_write;
    reg [10:0] queued_count;
    reg [9:0] queued_stride;
    reg [31:0] queued_wdata;
`ifdef TN_P0_WRITE
    reg spill;
    reg [20:0] spill_word;
    reg [31:0] spill_data;
    assign request_ready=request_write ? (!spill && stores!=3) : (!pending && drained);
    wire push=request_valid && request_ready;
    wire push_store=push && request_write;
    wire pop=pending && dma_ready;
    wire save_spill=push_store && pending && !pop;
    wire retire_store=dma_done && !drained;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pending<=0; spill<=0; stores<=0; posted_ack<=0;
        end else begin
            // tn_route waits for a one-cycle posted ack. YREQ can advance
            // immediately, and never treats this pulse as read data.
            posted_ack<=push_store;
            case ({push_store,retire_store})
                2'b10: stores<=stores+1'b1;
                2'b01: stores<=stores-1'b1;
                default: stores<=stores;
            endcase
            if (pop) begin pending<=spill || push; spill<=0; end
            else if (push) begin pending<=1; spill<=pending; end
        end
    end
    always @(posedge clk) begin
        if (save_spill) begin
            spill_word<=request_word;
            spill_data<=data_wdata;
        end
        if (pop && spill) begin
            queued_word<=spill_word; queued_wdata<=spill_data;
            // Both entries are writes, so direction/count/stride stay the same.
        end else if (push && !save_spill) begin
            queued_word<=request_word; queued_wdata<=data_wdata;
            queued_count<=request_count; queued_stride<=request_stride;
            queued_write<=request_write;
        end
    end
`else
    assign request_ready=!pending;
`endif
    assign dma_valid=pending;
    assign dma_word=queued_word;
    assign dma_write=queued_write;
    assign dma_count=queued_count;
    assign dma_stride=queued_stride;
    assign dma_wdata=queued_wdata;
`ifndef TN_P0_WRITE
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) pending<=0;
        else if (pending) begin
            if (dma_ready) pending<=0;
        end else if (request_valid) pending<=1;
    end
    always @(posedge clk) if (request_valid && request_ready) begin
        queued_word<=request_word;
        queued_write<=request_write;
        queued_count<=request_count;
        queued_stride<=request_stride;
        queued_wdata<=data_wdata;
    end
`endif
`else
    assign request_ready=dma_ready;
    assign dma_valid=request_valid;
    assign dma_word=request_word;
    assign dma_write=request_write;
    assign dma_count=request_count;
    assign dma_stride=request_stride;
    assign dma_wdata=data_wdata;
`endif
`endif
    // 0x24/0x28 统计读写，0x2c/0x30 返回接口版本和计数器频率。
    // 其他偏移由 op_dispatch 解码。按请求被接受的时刻计数，突发读累加 count。
    assign rd = addr==12'h024 ? reads : addr==12'h028 ? writes :
                addr==12'h02c ? 32'h544e_0101 : addr==12'h030 ? 32'd54000000 : csr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin reads<=0; writes<=0; end
        else if (list_start) begin
            reads<=0; writes<=0;
`ifdef TN_P5
        // C broadcast can serve eight logical operands from one DMA word.
        // Count accepted physical requests, still excluding command fetch.
        end else if (go && dma_valid && dma_ready) begin
            if (dma_write) writes<=writes+1'b1;
            else reads<=reads+{21'b0,dma_count};
`else
        end else if (go && req && request_ready) begin
            if (write_en) writes<=writes+1'b1;
            else reads<=reads+{21'b0,data_count};
`endif
        end
    end
    op_dispatch u_dispatch (
        .clk(clk), .rst_n(rst_n), .sel(sel), .en(en), .wr(wr), .addr(addr),
        .wd(wd), .strb(strb), .rd(csr),
        .dma_valid(fetch), .dma_word(pc), .dma_ready(request_ready),
        .dma_done(response_done), .dma_rdata(response_data),
        .op_valid(go), .list_start(list_start), .descriptor(desc),
        .op_done(finished), .op_error(failed)
    );
    tn_engine u_engine (
        .clk(clk), .rst_n(rst_n), .go(go), .d(desc), .finished(finished), .failed(failed),
        .req(req), .write_en(write_en), .word_addr(data_addr), .wdata(data_wdata),
        .read_count(data_count), .read_stride(data_stride),
        .ready(request_ready), .rdata(response_data),
`ifdef TN_P0_WRITE
`ifdef TN_MEM_DMA
`ifdef TN_STREAM_OPS
        .read_ready(read_ready), .write_ready(write_ready),
`endif
        .vector_words(vector_words), .read_ack(response_done),
`endif
        .drained(drained), .ack((response_done || posted_ack) && go)
`else
        .ack(response_done && go)
`endif
    );
endmodule
