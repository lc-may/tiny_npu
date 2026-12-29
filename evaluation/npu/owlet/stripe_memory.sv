// Capacity probe only. No DMA controller, sequencer, arithmetic or board I/O.
// 4 replicated padded scan lines (up to 112+2 columns) serve spatial reads.
// The intermediate is written in OC4 units and read as 4 pixels in parallel.
module stripe_memory (
    input wire clk, line_we, tile_we,
    input wire [8:0] line_wr,
    input wire [35:0] line_rd,
    input wire [31:0] xword, yword,
    input wire [1:0] lane,
    input wire [10:0] tile_wr, tile_rd,
    output wire [127:0] line_pixels, tile_pixels
);
    localparam PAGES=`TILE_PAGES;  // 8 KiB per page across four banks
    reg [1:0] page;
    always @(posedge clk) page<=tile_rd[10:9];
    genvar b,p;
    generate for (b=0;b<4;b=b+1) begin: bank
        reg [31:0] lines[0:511];
        reg [31:0] window;
        always @(posedge clk) begin
            if (line_we) lines[line_wr]<=xword;
            window<=lines[line_rd[9*b+:9]];
        end
        assign line_pixels[32*b+:32]=window;
        wire [31:0] words[0:PAGES-1];
        for (p=0;p<PAGES;p=p+1) begin: slab
            reg [31:0] buf32[0:511];
            reg [31:0] value;
            always @(posedge clk) begin
                if (tile_we && lane==b && tile_wr[10:9]==p) buf32[tile_wr[8:0]]<=yword;
                value<=buf32[tile_rd[8:0]];
            end
            assign words[p]=value;
        end
        assign tile_pixels[32*b+:32]=(PAGES==1) ? words[0] : words[page];
    end endgenerate
endmodule
