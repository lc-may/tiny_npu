// AHB single-word accesses and counted NPU reads share one SDRAM port.
// The AHB master holds HWDATA until HREADY. A pending transfer therefore
// remains valid even when a refresh or a DMA word wins arbitration first.
module ahb_sdram (
    input wire clk, rst_n, clk_sdram,
    input wire hsel, hready, hwrite,
    input wire [1:0] htrans,
    input wire [2:0] hsize,
    input wire [22:0] haddr,
    input wire [31:0] hwdata,
    output wire [31:0] hrdata,
    output wire hreadyout, hresp,
    // A grant starts one write or a counted read. Each done returns one
    // word. The DMA receiver must always be able to sink read responses.
`ifdef TANG_NPU
    input wire [10:0] dma_count, input wire [9:0] dma_stride,
`endif
    input wire dma_valid, dma_write,
    input wire [20:0] dma_word,
    input wire [31:0] dma_wdata,
    output wire dma_ready, dma_done,
    output wire [31:0] dma_rdata,
    output wire O_sdram_clk, O_sdram_cke, O_sdram_cs_n,
    output wire O_sdram_cas_n, O_sdram_ras_n, O_sdram_wen_n,
    output wire [10:0] O_sdram_addr,
    output wire [1:0] O_sdram_ba,
    output wire [3:0] O_sdram_dqm,
    inout wire [31:0] IO_sdram_dq
);
    wire busy, data_ready;
    wire [31:0] dout;
    reg [31:0] read_q, dma_data_q;
    reg [20:0] cpu_word, dma_word_q;
    reg [3:0] cpu_mask;
    reg pending, cpu_wr, err1, err2;
    reg active, owner_dma, prefer_dma;
    reg [8:0] age;
    // 360 clocks = 13.33 us. Refresh preempts new grants, never an active word.
    wire due = age >= 9'd359;
    wire refresh = rst_n && due && !busy;
    wire idle = rst_n && !busy && !active && !due;
`ifdef TANG_NPU
    reg [10:0] words_left;
    reg [9:0] stride;
    reg [4:0] page_beat;
    reg saved_wr, resume_read, read_valid;
    wire read_column;
    wire [10:0] next_col={3'd0,dma_word_q[7:0]}+{1'b0,stride};
    wire more_columns=owner_dma && words_left>1 && !(&page_beat) && next_col<256;
    wire restart=resume_read;
`else
    wire restart=1'b0;
`endif
    wire grant_slot = idle && (!pending || prefer_dma);
`ifdef TN_P0_CHAIN
    // Chain only already queued DMA writes in this row.
    // Never defer refresh or CPU arbitration to extend a series of writes.
    wire write_column;
    wire chain_write=write_column && active && owner_dma && saved_wr &&
                     dma_valid && dma_write && dma_word[20:8]==dma_word_q[20:8] &&
                     !pending && !due && !(&page_beat);
    assign dma_ready = (grant_slot && !restart) || chain_write;
`else
    assign dma_ready = grant_slot && !restart;
`endif
    wire grant_dma = (dma_valid || restart) && grant_slot;
    wire grant_cpu = idle && pending && !grant_dma;
    wire launch = grant_cpu || grant_dma;
    wire wr = grant_dma ? (!restart && dma_write) : cpu_wr;
    wire complete = active && !busy;
    wire cpu_done = complete && !owner_dma;
`ifdef TANG_NPU
`ifdef TN_P0_CHAIN
    assign dma_done = chain_write || (owner_dma && (saved_wr ? complete : read_valid));
`else
    assign dma_done = owner_dma && (saved_wr ? complete : read_valid);
`endif
`else
    assign dma_done = complete && owner_dma;
`endif
    assign hrdata = read_q;
    assign dma_rdata = read_q;
    assign hreadyout = !err1 && (!pending || cpu_done);
    assign hresp = err1 || err2;

    wire accept = hready && hsel && htrans[1];
    wire invalid = (hsize > 2) || (hsize == 1 && haddr[0]) ||
                   (hsize == 2 && |haddr[1:0]);
    // The example also samples address and data on the command after ACT.
    wire use_dma = active ? owner_dma : grant_dma;
    wire [20:0] word_addr = use_dma ? (active || restart ? dma_word_q : dma_word) : cpu_word;
    wire [31:0] data = use_dma ? (active ? dma_data_q : dma_wdata) : hwdata;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pending <= 0;
            err1 <= 0;
            err2 <= 0;
            active <= 0;
            prefer_dma <= 0;
            owner_dma <= 0;
            age <= 0;
`ifdef TANG_NPU
            resume_read<=0; read_valid<=0; saved_wr<=0;
`endif
        end else begin
            if (refresh) age <= 0;
            else if (!due) age <= age + 1'b1;
            err1 <= accept && invalid;
            err2 <= err1;
            if (cpu_done) pending <= 0;
            if (accept && !invalid) begin
                pending <= 1;
                cpu_wr <= hwrite;
                cpu_word <= haddr[22:2];
                cpu_mask <= hsize == 0 ? (4'b0001 << haddr[1:0]) :
                            hsize == 1 ? (haddr[1] ? 4'b1100 : 4'b0011) : 4'b1111;
            end
            if (complete) active <= 0;
            if (launch) begin
                active <= 1;
                owner_dma <= grant_dma;
                prefer_dma <= grant_cpu;
            end
            if (grant_dma && !restart) begin
                dma_word_q <= dma_word;
                dma_data_q <= dma_wdata;
`ifdef TANG_NPU
                saved_wr<=dma_write;
                words_left<=dma_count;
                stride<=dma_stride;
`endif
            end
`ifdef TANG_NPU
            read_valid<=data_ready;
            if (grant_dma) begin page_beat<=0; resume_read<=0; end
`ifdef TN_P0_CHAIN
            if (chain_write) begin
                dma_word_q<=dma_word; dma_data_q<=dma_wdata;
                page_beat<=page_beat+1'b1;
            end
`endif
            if (read_column && owner_dma) begin
                dma_word_q<=dma_word_q+{11'd0,stride};
                words_left<=words_left-1'b1;
                page_beat<=page_beat+1'b1;
            end
            if (complete && owner_dma && !saved_wr && words_left!=0)
                resume_read<=1;
`endif
            if (data_ready) read_q <= dout;
        end
    end

`ifdef TANG_NPU
`ifdef TN_MEM_BL4
    tn_sdram_bl4 u_bl4 (
        .linear_read(stride==1),
        .linear_write(dma_word[7:0]==dma_word_q[7:0]+1'b1),
`else
    sdram #(.FREQ(54_000_000)) u_nestang (
`endif
        .read_column(read_column), .more_columns(more_columns),
`ifdef TN_P0_CHAIN
        .write_column(write_column), .more_writes(chain_write),
`endif
`else
    sdram #(.FREQ(27_000_000)) u_nestang (
`endif
        .clk(clk), .clk_sdram(clk_sdram), .resetn(rst_n),
        .rd(launch && !wr), .wr(launch && wr), .refresh(refresh),
        .addr({word_addr, 2'b00}), .din(data), .wstrb(use_dma ? 4'hf : cpu_mask),
`ifndef TN_MEM_BL4
        .dout(),
`endif
        .dout32(dout), .busy(busy), .data_ready(data_ready),
        .SDRAM_CLK(O_sdram_clk), .SDRAM_CKE(O_sdram_cke), .SDRAM_nCS(O_sdram_cs_n),
        .SDRAM_nRAS(O_sdram_ras_n), .SDRAM_nCAS(O_sdram_cas_n),
        .SDRAM_nWE(O_sdram_wen_n), .SDRAM_A(O_sdram_addr), .SDRAM_BA(O_sdram_ba),
        .SDRAM_DQ(IO_sdram_dq), .SDRAM_DQM(O_sdram_dqm)
    );
endmodule
