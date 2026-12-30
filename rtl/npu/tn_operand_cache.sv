// 片上操作数存储。所有 RAM 同步读，仅读使能后的有效数据会送入 MAC。
// 空间路径把同一行字复制到 4 个 bank，可同时读取 4 个相邻的输出窗口。
// PW/FC/DENSE3 路径按像素号 mod 4 分库，每库每地址保存 4 个输入通道。
// 激活缓存 32 KiB，按 4 个 2048 × 32 位 bank 组织。复位不清 RAM，避免破坏 BSRAM 推断。
module tn_operand_cache (
    input wire clk, spatial, step2, xfill, wfill,
    input wire [31:0] fill_word, weight_word,
    input wire window, window_fill,
    input wire [10:0] window_index,
    input wire [1:0] window_bank,
    input wire [31:0] window_word,
    input wire [7:0] cx, col,
    input wire [2:0] line_bank,
    input wire tall, line_hi,
    input wire [3:0] tx, ty,
    input wire [1:0] row,
    input wire [10:0] offset, inner,
    input wire [11:0] k,
    // 权重驻留时，激活仍按段内 k 读取；weight_k 是 OC4 组内绝对 K。
    input wire [11:0] weight_k,
    input wire [11:0] write_k,
    output wire [127:0] pixels,
    output wire [31:0] wreg
    , output wire [31:0] w_odd
);
    // DW5 保留 8 行，每行 256 个字，支持 224 宽度和左右各两个补边。
    localparam AW=11;
    // Select 16 rows x 128 columns instead of 8 x 256 for tall DW windows.
    wire [7:0] ring_col={tall ? line_hi : col[7],col[6:0]};
    wire [10:0] xwrite=spatial ? {line_bank,ring_col} : offset+inner;
    wire [10:0] xread=offset+{1'b0,k[11:2]};
    // Keep the RAM ports synchronous. The two engines are mutually exclusive.
    wire [10:0] write_addr_x=window ? window_index : xwrite;
    wire [31:0] xdata=window ? window_word : fill_word;
    wire [1:0] write_bank=window ? window_bank : row;
    wire write_valid=window ? window_fill : xfill;
    genvar bank;
    generate for (bank=0;bank<4;bank=bank+1) begin: cache
        reg [31:0] xbuf[0:(1<<AW)-1];
        reg [31:0] out;
        localparam [7:0] B=bank;
        wire [7:0] rx=cx+{4'b0,tx}+(step2 ? (B<<1) : B);
        wire [7:0] sx={tall ? ty[3] : rx[7],rx[6:0]};
        wire [10:0] read_index=
            window ? window_index :
            spatial ? {ty[2:0],sx} : xread;
        always @(posedge clk) begin
            if (write_valid && (spatial || write_bank==bank)) xbuf[write_addr_x[AW-1:0]]<=xdata;
            out<=xbuf[read_index[AW-1:0]];
        end
        assign pixels[bank*32+:32]=out;
    end endgenerate
    // 每个 K 项为一个 OC4 字，偶数和奇数分库，单拍读取两个相邻 K。
    // 两库各有 2048 字，最多容纳完整的 4096-K 权重组。
    localparam WA=11;
    wire [WA:0] weight_addr=weight_k;
    wire [WA:0] write_addr=write_k;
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

endmodule
