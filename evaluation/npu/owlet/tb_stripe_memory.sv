// Fill the cache in DW channel-major order. Read four pixels in PW order.
module tb_stripe_memory;
    localparam PAGES=`TILE_PAGES;
    localparam GROUPS=16;
    localparam PIXELS=512*PAGES*4/GROUPS;
    reg clk=0, line_we=0, tile_we=0;
    reg [8:0] line_wr;
    reg [35:0] line_rd;
    reg [31:0] xword, yword;
    reg [1:0] lane;
    reg [10:0] tile_wr, tile_rd;
    wire [127:0] line_pixels, tile_pixels;
    stripe_memory dut(.*);
    task tick;
        begin #1; clk=1; #1; clk=0; #1; end
    endtask
    function automatic [31:0] value(input integer pix, group_id);
        value=32'h10203040 ^ (pix<<12) ^ group_id;
    endfunction
    integer i, b, g;
    initial begin
        line_we=1;
        for(i=0;i<512;i=i+1) begin
            line_wr=i; xword=32'h42a10000+i; tick();
        end
        line_we=0; tile_we=1;
        for(g=0;g<GROUPS;g=g+1)
            for(i=0;i<PIXELS;i=i+1) begin
                lane=i%4; tile_wr=i/4*GROUPS+g; yword=value(i,g); tick();
            end
        tile_we=0;
        for(i=0;i<PIXELS;i=i+4)
            for(g=0;g<GROUPS;g=g+1) begin
                tile_rd=i/4*GROUPS+g;
                for(b=0;b<4;b=b+1) line_rd[9*b+:9]=(tile_rd+31*b)%512;
                tick();
                for(b=0;b<4;b=b+1) begin
                    if (tile_pixels[32*b+:32] !== value(i+b,g)) $fatal(1,"tile mismatch");
                    if (line_pixels[32*b+:32] !== 32'h42a10000+((tile_rd+31*b)%512))
                        $fatal(1,"line mismatch");
                end
            end
        $display("PASS tile %0d KiB, %0d OC4 words, four independent line reads",PAGES*8,PIXELS*GROUPS);
        $finish;
    end
endmodule
