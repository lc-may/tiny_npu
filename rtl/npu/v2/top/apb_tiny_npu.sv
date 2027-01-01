// TinyNPU 顶层，位于 54 MHz 域。tn_bridge 已完成 CPU 时钟域转换。
// 取指和计算共用控制器的一条 DMA 通道。go=0 时前端每次读取最多 16 字的命令块；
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
    wire [10:0] data_count, fetch_count;
    wire [9:0] data_stride;
    wire [511:0] desc;
    wire [31:0] csr;
    reg [31:0] reads, writes;
    wire request_valid=go ? req : fetch;
    wire [20:0] request_word=go ? data_addr : pc;
    wire request_write=go && write_en;
    wire [10:0] request_count=go ? data_count : fetch_count;
    wire [9:0] request_stride=go ? data_stride : 10'd1;
    wire [31:0] data_wdata;
    wire request_ready;
    wire drained, posted_ack, response_done;
    wire [31:0] response_data;
    wire [18:0] vector_words;
    wire read_ready, write_ready;
    tn_mem_dma u_dma(.*);
    // 0x24/0x28 统计读写，0x2c/0x30 返回接口版本和计数器频率。
    // 其他偏移由 op_dispatch 解码。按请求被接受的时刻计数，突发读累加 count。
    assign rd = addr==12'h024 ? reads : addr==12'h028 ? writes :
                addr==12'h02c ? 32'h544e_0200 : addr==12'h030 ? 32'd54000000 : csr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin reads<=0; writes<=0; end
        else if (list_start) begin
            reads<=0; writes<=0;
        // C broadcast can serve eight logical operands from one DMA word.
        // Count accepted physical requests, still excluding command fetch.
        end else if (go && dma_valid && dma_ready) begin
            if (dma_write) writes<=writes+1'b1;
            else reads<=reads+{21'b0,dma_count};
        end
    end
    op_dispatch u_dispatch (
        .clk(clk), .rst_n(rst_n), .sel(sel), .en(en), .wr(wr), .addr(addr),
        .wd(wd), .strb(strb), .rd(csr),
        .fetch_count(fetch_count), .dma_valid(fetch), .dma_word(pc), .dma_ready(request_ready),
        .dma_done(response_done), .dma_rdata(response_data),
        .op_valid(go), .list_start(list_start), .descriptor(desc),
        .op_done(finished), .op_error(failed)
    );
    tn_engine u_engine (
        .clk(clk), .rst_n(rst_n), .go(go), .d(desc), .finished(finished), .failed(failed),
        .req(req), .write_en(write_en), .word_addr(data_addr), .wdata(data_wdata),
        .read_count(data_count), .read_stride(data_stride),
        .ready(request_ready), .rdata(response_data),
        .read_ready(read_ready), .write_ready(write_ready),
        .vector_words(vector_words), .read_ack(response_done),
        .drained(drained), .ack((response_done || posted_ack) && go)
    );
endmodule
