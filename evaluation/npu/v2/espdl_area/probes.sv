// Standalone synthesis probes, not part of the SoC or a functional NPU.
// Configuration inputs come from an external descriptor. No bus controller,
// memory, arbitration or software-visible interface is included.
module address_walk(
    input wire clk, start, advance,
    input wire [22:0] x0, y0, dx0, dx1, dx2, dy0, dy1, dy2,
    input wire [13:0] last0, last1, last2,
    output reg [22:0] x, y,
    output reg active
);
    reg [13:0] i, j, k;
    wire wrap0 = i == last0;
    wire wrap1 = wrap0 && j == last1;
    // Deltas include the rewind of all inner axes.
    always @(posedge clk) begin
        if (start) begin
            i <= 0; j <= 0; k <= 0;
            x <= x0; y <= y0;
            active <= 1;
        end else if (active && advance) begin
            i <= wrap0 ? 0 : i + 1;
            if (wrap0) j <= wrap1 ? 0 : j + 1;
            if (wrap1) k <= k + 1;
            x <= x + (wrap1 ? dx2 : wrap0 ? dx1 : dx0);
            y <= y + (wrap1 ? dy2 : wrap0 ? dy1 : dy0);
            if (wrap1 && k == last2) active <= 0;
        end
    end
endmodule

module byte_merge(
    input wire clk,
    input wire [31:0] lo, hi, old_word, pad_word,
    input wire [3:0] mask, pad,
    input wire [1:0] shift,
    output reg [31:0] merged
);
    wire [31:0] aligned = {hi, lo} >> (8 * shift);
    genvar b;
    generate for (b=0; b<4; b=b+1) begin: lane
        always @(posedge clk)
            merged[8*b+:8] <= mask[b] ? (pad[b] ? pad_word[8*b+:8] : aligned[8*b+:8])
                                         : old_word[8*b+:8];
    end endgenerate
endmodule

module wide_dot #(parameter LANES=4) (
    input wire clk, load, step,
    input wire [63:0] x, w,
    input wire signed [47:0] bias,
    input wire [1:0] select_lane,
    output wire signed [47:0] result
);
    wire [47:0] sums[0:LANES-1];
    genvar i;
    generate for (i=0; i<LANES; i=i+1) begin: lane
        wire signed [15:0] a = x[i*16+:16];
        wire signed [15:0] b = w[i*16+:16];
        reg signed [31:0] product;
        reg signed [47:0] sum;
        always @(posedge clk) begin
            product <= a * b;
            if (load) sum <= bias;
            else if (step) sum <= sum + product;
        end
        assign sums[i] = sum;
    end endgenerate
    assign result = sums[select_lane[$clog2(LANES)-1:0]];
endmodule

// Time-shared INT16/INT8 packer. Only right shifts and ties away from zero.
module narrow(
    input wire clk, byte_mode,
    input wire signed [47:0] x,
    input wire [5:0] shift,
    output reg signed [15:0] y
);
    reg [47:0] mag;
    reg [48:0] scale;
    reg [5:0] r;
    reg s0, s1, b0, b1;
    wire [48:0] rounded = {1'b0,scale[48:1]} + scale[0];
    wire [15:0] limit = b1 ? (s1 ? 16'd128 : 16'd127)
                            : (s1 ? 16'd32768 : 16'd32767);
    wire [15:0] clipped = rounded > limit ? limit : rounded[15:0];
    always @(posedge clk) begin
        mag <= x[47] ? -x : x;
        s0 <= x[47]; s1 <= s0;
        b0 <= byte_mode; b1 <= b0;
        r <= shift;
        scale <= {mag,1'b0} >> r;
        y <= s1 ? -clipped : clipped;
    end
endmodule

// Compare/exchange one candidate per step. Heap storage and scans are external.
module rank_pair(
    input wire clk,
    input wire signed [15:0] a, b,
    input wire [13:0] ia, ib,
    output reg [29:0] winner, loser
);
    wire take_a = a > b || (a == b && ia < ib);
    always @(posedge clk) begin
        winner <= take_a ? {a,ia} : {b,ib};
        loser  <= take_a ? {b,ib} : {a,ia};
    end
endmodule

// One serial reduction lane for sum, min/max, and fixed-point updates.
module scalar_lane(
    input wire clk, enable,
    input wire [2:0] op,
    input wire signed [47:0] data,
    input wire [4:0] shift,
    output reg signed [47:0] acc
);
    wire signed [47:0] scaled = data >>> shift;
    wire signed [47:0] term = op[2] ? scaled : data;
    wire signed [47:0] plus = acc + term;
    always @(posedge clk) if (enable) begin
        case (op[1:0])
            0: acc <= term;
            1: acc <= plus;
            2: acc <= acc < term ? term : acc;
            3: acc <= acc < term ? acc : term;
        endcase
    end
endmodule

// Standalone place-and-route harness to check DSP packing. The input chain
// and XOR outputs are test fixtures, not a proposed integration interface.
module area_harness #(parameter LANES=4) (input wire clk, input wire [15:0] din, output reg [8:0] out);
    reg [717:0] v;
    always @(posedge clk) v <= {v[701:0],din};
    wire [22:0] x, y;
    wire active;
    wire [31:0] packed_word;
    wire signed [47:0] dot, acc;
    wire signed [15:0] value;
    wire [29:0] winner, loser;
    address_walk u_walk(clk,v[0],v[1],v[2+:23],v[25+:23],v[48+:23],v[71+:23],v[94+:23],
                         v[117+:23],v[140+:23],v[163+:23],v[186+:14],v[200+:14],v[214+:14],x,y,active);
    byte_merge u_merge(clk,v[228+:32],v[260+:32],v[292+:32],v[324+:32],v[356+:4],v[360+:4],
                       v[364+:2],packed_word);
    wide_dot #(.LANES(LANES)) u_dot(clk,v[366],v[367],v[368+:64],v[432+:64],v[496+:48],v[544+:2],dot);
    narrow u_narrow(clk,v[546],v[547+:48],v[595+:6],value);
    rank_pair u_rank(clk,v[601+:16],v[617+:16],v[633+:14],v[647+:14],winner,loser);
    scalar_lane u_scalar(clk,v[661],v[662+:3],v[665+:48],v[713+:5],acc);
    always @(posedge clk) out <= {^x, ^y, active, ^packed_word, ^dot, ^value, ^winner, ^loser, ^acc};
endmodule

module area_two(input wire clk, input wire [15:0] din, output wire [8:0] out);
    area_harness #(.LANES(2)) u_two(clk,din,out);
endmodule
