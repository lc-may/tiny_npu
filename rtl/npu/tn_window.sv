// P2 VALID stride-2 pooling and asymmetric bilinear 2x. One DMA read
// per covered input row. The X banks supply all rows of a column at once.
// The sequencer waits for every read beat but posts writes into tn_mem_dma.
module tn_window(
    input wire clk, rst_n, start, active, ready, read_ack,
    input wire [511:0] d,
    input wire [10:0] pitch,
    input wire [127:0] pixels,
    output wire req, wr, done,
    output wire [20:0] addr,
    output reg [10:0] length,
    output wire [31:0] data,
    output wire fill,
    output wire [1:0] bank,
    output wire [10:0] index
);
    localparam [3:0] ROW=0, READ=1, LOAD=2, INDEX=3, COL0=4, COL1=5,
        COL2=6, REDUCE=7, WRITE=8, FINISH=9, LAST=10;
    reg [3:0] state;
    reg mx, up;
`ifdef TN_STREAM_OPS
    reg nearest;
    always @(posedge clk) if (start) nearest<=d[7:0]==8;
    wire resize=d[7:0]==21 || d[7:0]==8;
`else
    wire nearest=0, resize=d[7:0]==21;
`endif
    reg [20:0] src, dst;
    reg [10:0] pos, base, col;
    reg [8:0] groups, g, x, y, xmax, ymax;
    reg [7:0] loaded, need;
    wire last_x=x==xmax, last_y=y==ymax;
    wire last_g=g+1'b1==groups;
    wire mix_x=!up || (x[0] && !last_x);
    wire mix_y=!up || (y[0] && !last_y);
    wire [10:0] dx={2'b0,groups};

    assign fill=state==LOAD && read_ack;
    // MAX3 keeps the common even row. Replace the middle row in bank 2
    // and the oldest even row in bank 0/1. AVG and resize use banks 0/1.
    assign bank=mx ? (loaded[0] ? 2'd2 : {1'b0,loaded[1]}) : {1'b0,loaded[0]};
    assign index=state==LOAD ? pos : col;
    assign req=state==READ || state==WRITE;
    assign wr=state==WRITE;
    assign done=state==FINISH;
    assign addr=wr ? dst : src;

    // Synchronous X bank read, followed by vertical reduction and a
    // horizontal accumulator. Duplicate even coordinates and clamped edges
    // so every non-max result has divisor four. Never round intermediate sums.
    genvar j;
    for (j=0;j<4;j=j+1) begin: lanes
        wire signed [7:0] a=pixels[j*8+:8];
        wire signed [7:0] b=pixels[32+j*8+:8];
        wire signed [7:0] c=pixels[64+j*8+:8];
        wire signed [7:0] ab=a>b ? a : b;
        wire signed [7:0] vmax=ab>c ? ab : c;
        wire signed [7:0] first=(!mix_y && y[1]) ? b : a;
        wire signed [7:0] second=(!mix_y && !y[1]) ? a : b;
        reg signed [8:0] vertical;
        reg signed [9:0] acc;
        always @(posedge clk) begin
            if (mx) vertical<={vmax[7],vmax};
            else vertical<=first+second;
            // Nearest needs one synchronous read. Bypass both reductions
            // and undo the rounding stage's divide by four.
            if (nearest && state==COL1) acc<={y[1] ? b : a,2'b0};
            else if (state==COL2 || (!mx && state==LAST)) acc<={vertical[8],vertical};
            else if (mx && (state==LAST || state==REDUCE)) begin
                if ($signed({vertical[8],vertical})>acc) acc<={vertical[8],vertical};
            end else if (state==REDUCE) acc<=acc+vertical;
        end
        // Signed floor((s+2-(s<0))/4) gives half ties away from zero.
        wire signed [9:0] rounded=acc+(acc[9] ? 10'sd1 : 10'sd2);
        assign data[j*8+:8]=mx ? acc[7:0] : rounded[9:2];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) state<=FINISH;
        else if (start) begin
            mx<=d[7:0]==15;
            up<=resize;
            groups<=d[226+:9];
            // VALID discards an unused trailing column on opposite parity.
            length<=pitch-((!resize && (d[208]!=(d[7:0]==15))) ?
                          {2'b0,d[226+:9]} : 11'd0);
            src<=d[34+:21]; dst<=d[98+:21];
            xmax<=d[272+:9]-1'b1; ymax<=d[256+:9]-1'b1;
            x<=0; y<=0; g<=0; loaded<=0; base<=0;
            need<=d[7:0]==15 ? 3 : d[7:0]==16 ? 2 : 1;
            state<=ROW;
        end else if (active) case (state)
            ROW: state<=loaded<need ? READ : INDEX;
            READ: if (ready) begin pos<=0; state<=LOAD; end
            LOAD: if (read_ack) begin
                pos<=pos+1'b1;
                if (pos+1'b1==length) begin
                    loaded<=loaded+1'b1; src<=src+{10'd0,pitch}; state<=ROW;
                end
            end
            INDEX: begin col<=base+{2'b0,g}; state<=COL0; end
            COL0: begin if (mix_x) col<=col+dx; state<=COL1; end
            COL1: begin col<=col+dx; state<=nearest ? WRITE : mx ? COL2 : LAST; end
            COL2: state<=LAST;
            LAST: state<=REDUCE;
            REDUCE: state<=WRITE;
            WRITE: if (ready) begin
                dst<=dst+1'b1;
                state<=INDEX;
                if (!last_g) g<=g+1'b1;
                else begin
                    g<=0;
                    if (!last_x) begin
                        x<=x+1'b1;
                        if (!up) base<=base+(dx<<1);
                        else if (x[0]) base<=base+dx;
                    end else begin
                        x<=0; base<=0; y<=y+1'b1;
                        if (!up) need<=need+8'd2;
                        else if (!y[0] && y+1'b1!=ymax) need<=need+1'b1;
                        state<=last_y ? FINISH : ROW;
                    end
                end
            end
            default: state<=FINISH;
        endcase
    end
endmodule
