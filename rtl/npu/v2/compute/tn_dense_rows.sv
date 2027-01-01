// Cache dense 3x3 input lines in one 512 x 32 SRAM. A fourth
// slot allows a power-of-two ring. Each valid input row is fetched once.
// Emit [ky,kx,C/4] words into the normal tiled MAC path, including ZX pad.
module tn_dense_rows(
    input wire clk, start, active, ready, read_ack,
    input wire [511:0] d,
    input wire [7:0] pitch,
    input wire [31:0] rdata,
    input wire lookup, load_lut,
    input wire [5:0] lut_word, lut_index,
    output wire req,
    output reg [20:0] addr,
    output reg valid, pad,
    output reg [31:0] data
);
    localparam [2:0] ROW=0, REQUEST=1, LOAD=2, SCAN=3, NEXT=4;
    reg [2:0] state;
    reg [7:0] loaded, groups, width, height, xmax, x;
    reg [8:0] top, left, sx, sy;
    reg [1:0] kx, ky;
    reg [6:0] pos, base, col, g;
    reg step2, leading;
    wire [8:0] step=step2 ? 9'd2 : 9'd1;
    // A leading coordinate of -1 wraps in nine bits and fails the bounds
    // check. The last row of that first window is still +1.
    wire [8:0] bottom=top+9'd2;
    wire outside_row=sy>={1'b0,height};
    wire outside_col=sx>={1'b0,width};
    wire [6:0] origin=leading ? -groups[6:0] : 7'd0;
    reg [31:0] rows[0:511];
    assign req=state==REQUEST;
    always @(posedge clk) begin
        // PW and DW never need dense input rows. Reuse this SRAM and its
        // synchronous read latency for the final post-quantization lookup.
        if (load_lut || (active && state==LOAD && read_ack))
            rows[lookup ? {3'b0,lut_word} : {loaded[1:0],pos}]<=rdata;
        data<=rows[lookup ? {3'b0,lut_index} : {sy[1:0],col}];
        pad<=outside_row || outside_col;
        valid<=active && state==SCAN;
    end

    always @(posedge clk) begin
        if (start) begin
            addr<=d[34+:21]; loaded<=0; x<=0;
            groups<=d[226+:8]; width<=d[208+:8]; height<=d[192+:8];
            xmax<=d[272+:8]-1'b1;
            step2<=d[17]; leading<=d[304];
            top<={9{d[288]}}; left<={9{d[304]}};
            base<=d[304] ? -d[226+:7] : 7'd0;
            state<=ROW;
        end else if (active) case (state)
            ROW: begin
                if (loaded<height && {1'b0,loaded}<=bottom) state<=REQUEST;
                else begin
                    sx<=left; sy<=top; kx<=0; ky<=0; g<=0; col<=base;
                    state<=SCAN;
                end
            end
            REQUEST: if (ready) begin pos<=0; state<=LOAD; end
            LOAD: if (read_ack) begin
                pos<=pos+1'b1;
                if ({1'b0,pos}+8'd1==pitch) begin
                    loaded<=loaded+1'b1; addr<=addr+{13'b0,pitch}; state<=ROW;
                end
            end
            SCAN: begin
                col<=col+1'b1;
                g<=g+1'b1;
                if ({1'b0,g}+8'd1==groups) begin
                    g<=0; kx<=kx+1'b1; sx<=sx+1'b1;
                    if (kx==2) begin
                        kx<=0; ky<=ky+1'b1; sx<=left; sy<=sy+1'b1; col<=base;
                        if (ky==2) state<=NEXT;
                    end
                end
            end
            // The SRAM returns the final word here. The engine can pause
            // after any complete window to run all OC4s of a full tile.
            NEXT: begin
                state<=ROW;
                if (x==xmax) begin
                    x<=0; top<=top+step; left<={9{leading}}; base<=origin;
                end else begin
                    x<=x+1'b1; left<=left+step;
                    base<=base+(step2 ? {groups[5:0],1'b0} : groups[6:0]);
                end
            end
            default: state<=ROW;
        endcase
    end
endmodule
