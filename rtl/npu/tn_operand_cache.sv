// 片上操作数存储。所有 RAM 同步读，仅读使能后的有效数据会送入 MAC。
// 空间路径把同一行字复制到 4 个 bank，可同时读取 4 个相邻的输出窗口。
// PW/FC/DENSE3 路径按像素号 mod 4 分库，每库每地址保存 4 个输入通道。
// 激活缓存 16 KiB，启用 DW5 后 32 KiB。复位不清 RAM，避免破坏 BSRAM 推断。
module tn_operand_cache (
    input wire clk, spatial, step2, xfill, wfill,
    input wire [31:0] fill_word, weight_word,
`ifdef TN_WINDOW_FAST
    input wire window, window_fill,
    input wire [10:0] window_index,
    input wire [1:0] window_bank,
    input wire [31:0] window_word,
`endif
    input wire [7:0] cx, col,
    input wire [2:0] line_bank,
`ifdef TN_P6
    input wire tall, line_hi,
    input wire [3:0] tx, ty,
`else
    input wire [2:0] tx, ty,
`endif
    input wire [1:0] row,
    input wire [10:0] offset, inner,
`ifdef TN_P0_TILE
    input wire [11:0] k,
`else
    input wire [10:0] k,
`endif
`ifdef TN_P2_REUSE
    // 权重驻留时，激活仍按段内 k 读取；weight_k 是 OC4 组内绝对 K。
    input wire [11:0] weight_k,
`ifdef TN_MEM_DMA
    input wire [11:0] write_k,
`endif
`endif
    output wire [127:0] pixels,
    output wire [31:0] wreg
`ifdef TN_MAC32
    , output wire [31:0] w_odd
`endif
);
    // DW5 保留 8 行，每行 256 个字，支持 224 宽度和左右各两个补边。
`ifdef TN_DW5
    localparam AW=11;
`else
    localparam AW=10;
`endif
`ifdef TN_P6
    // Select 16 rows x 128 columns instead of 8 x 256 for tall DW windows.
    wire [7:0] ring_col={tall ? line_hi : col[7],col[6:0]};
`else
    wire [7:0] ring_col=col;
`endif
    wire [10:0] xwrite=spatial ? {line_bank,ring_col} : offset+inner;
`ifdef TN_P0_TILE
    wire [10:0] xread=offset+{1'b0,k[11:2]};
`else
    wire [10:0] xread=offset+{2'd0,k[10:2]};
`endif
    // Keep the RAM ports synchronous. The two engines are mutually exclusive.
`ifdef TN_WINDOW_FAST
    wire [10:0] write_addr_x=window ? window_index : xwrite;
    wire [31:0] xdata=window ? window_word : fill_word;
    wire [1:0] write_bank=window ? window_bank : row;
    wire write_valid=window ? window_fill : xfill;
`else
    wire [10:0] write_addr_x=xwrite;
    wire [31:0] xdata=fill_word;
    wire [1:0] write_bank=row;
    wire write_valid=xfill;
`endif
    genvar bank;
    generate for (bank=0;bank<4;bank=bank+1) begin: cache
        reg [31:0] xbuf[0:(1<<AW)-1];
        reg [31:0] out;
        localparam [7:0] B=bank;
`ifdef TN_P6
        wire [7:0] rx=cx+{4'b0,tx}+(step2 ? (B<<1) : B);
        wire [7:0] sx={tall ? ty[3] : rx[7],rx[6:0]};
`else
        wire [7:0] sx=cx+{5'b0,tx}+(step2 ? (B<<1) : B);
`endif
        wire [10:0] read_index=
`ifdef TN_WINDOW_FAST
            window ? window_index :
`endif
            spatial ? {ty[2:0],sx} : xread;
        always @(posedge clk) begin
            if (write_valid && (spatial || write_bank==bank)) xbuf[write_addr_x[AW-1:0]]<=xdata;
            out<=xbuf[read_index[AW-1:0]];
        end
        assign pixels[bank*32+:32]=out;
    end endgenerate
`ifdef TN_MAC32
    // 每个 K 项为一个 OC4 字，偶数和奇数分库，单拍读取两个相邻 K。
    // REUSE 将两库各扩到 2048 字，最多容纳完整的 4096-K 权重组。
`ifdef TN_P2_REUSE
    localparam WA=11;
    wire [WA:0] weight_addr=weight_k;
`else
    localparam WA=10;
    wire [WA:0] weight_addr=k;
`endif
`ifdef TN_MEM_DMA
    wire [WA:0] write_addr=write_k;
`else
    wire [WA:0] write_addr=weight_addr;
`endif
    reg [31:0] weights_even[0:(1<<WA)-1], weights_odd[0:(1<<WA)-1];
    reg [31:0] w_even, odd_data;
    assign w_odd=odd_data;
    reg select_odd;
    always @(posedge clk) begin
        if (wfill && !write_addr[0]) weights_even[write_addr[WA:1]]<=weight_word;
        if (wfill && write_addr[0]) weights_odd[write_addr[WA:1]]<=weight_word;
        w_even<=weights_even[weight_addr[WA:1]];
        odd_data<=weights_odd[weight_addr[WA:1]];
        select_odd<=weight_addr[0];
    end
    assign wreg=select_odd ? w_odd : w_even;

`else
    reg [31:0] weights[0:2047];
    reg [31:0] weight_data;
    always @(posedge clk) begin
        if (wfill) weights[k]<=weight_word;
        weight_data<=weights[k];
    end
    assign wreg=weight_data;
`endif
endmodule
