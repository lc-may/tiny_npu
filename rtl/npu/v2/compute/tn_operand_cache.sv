// Synchronous 16 KiB activation storage and 8 KiB weight storage.
// PW and lowered patches stripe four pixels across independent X banks.
// A spatial line is replicated four ways, or twice for oversized rings.
module tn_operand_cache (
    input wire clk, spatial, step2, xfill, wfill,
    input wire [31:0] fill_word, weight_word,
    input wire window, window_fill,
    input wire [10:0] window_index,
    input wire [1:0] window_bank,
    input wire [31:0] window_word,
    input wire [7:0] cx, col,
    input wire [2:0] line_bank,
    input wire wide_line, narrow_tall, half_rows, line_hi,
    input wire [3:0] tx, ty,
    input wire [1:0] row,
    input wire [10:0] offset, inner,
    input wire [11:0] k, weight_k, write_k,
    output wire [127:0] pixels,
    output wire [31:0] wreg, w_odd
);
    // Keep the lowest six column bits and two row bits fixed. The
    // remaining two select 4x256, 8x128 or 16x64 according to the pitch.
    wire [9:0] ring_write={line_bank[1:0],wide_line ? col[7] : line_bank[2],
                          narrow_tall ? line_hi : col[6],col[5:0]};
    wire [9:0] xwrite=spatial ? ring_write : offset[9:0]+inner[9:0];
    wire [9:0] xread=offset[9:0]+k[11:2];
    wire [9:0] write_addr=window ? window_index[9:0] : xwrite;
    wire [31:0] xdata=window ? window_word : fill_word;
    // Two-row resize and AVG can span 2047 words per row. Three-row
    // MAX uses one bank per row and is limited to a 1024-word pitch.
    wire [1:0] write_bank=window ? (window_bank | {window_index[10],1'b0}) : row;
    wire write_valid=window ? window_fill : xfill;
    wire write_page=wide_line ? line_bank[2] : line_hi;
    wire [127:0] raw;
    reg read_page;
    always @(posedge clk)
        read_page<=window ? window_index[10] : half_rows && (wide_line ? ty[2] : ty[3]);
    assign pixels={raw[127:64],read_page ? raw[127:64] : raw[63:0]};
    genvar bank;
    generate for (bank=0;bank<4;bank=bank+1) begin: cache
        reg [31:0] xbuf[0:1023];
        reg [31:0] out;
        localparam [7:0] B=bank;
        // In two-pixel mode a column in bank 2/3 is read by lane 0/1.
        wire [7:0] lane=half_rows ? {7'b0,B[0]} : B;
        wire [7:0] rx=cx+{4'b0,tx}+(step2 ? (lane<<1) : lane);
        wire [9:0] ring_read={ty[1:0],wide_line ? rx[7] : ty[2],
                              narrow_tall ? ty[3] : rx[6],rx[5:0]};
        wire [9:0] read_addr=window ? window_index[9:0] : spatial ? ring_read : xread;
        wire select_bank=spatial ? (!half_rows || write_page==B[1]) : write_bank==B[1:0];
        always @(posedge clk) begin
            if (write_valid && select_bank) xbuf[write_addr]<=xdata;
            out<=xbuf[read_addr];
        end
        assign raw[bank*32+:32]=out;
    end endgenerate

    // Adjacent K values are read in one cycle. For K<=1024 the upper
    // address bit separates two OC4 groups during background prefetch.
    reg [31:0] weights_even[0:1023], weights_odd[0:1023];
    reg [31:0] w_even, odd_data;
    reg select_odd;
    always @(posedge clk) begin
        if (wfill && !write_k[0]) weights_even[write_k[10:1]]<=weight_word;
        if (wfill && write_k[0]) weights_odd[write_k[10:1]]<=weight_word;
        w_even<=weights_even[weight_k[10:1]];
        odd_data<=weights_odd[weight_k[10:1]];
        select_odd<=weight_k[0];
    end
    assign wreg=select_odd ? odd_data : w_even;
    assign w_odd=odd_data;
endmodule
