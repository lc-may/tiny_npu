// One issue per cycle, five stages. shift[5] selects a rounded Q31 high
// multiply before the usual right shift and INT32 saturation. JOIN and
// legacy per-channel scales use the full product and round only once.
module tn_quant (
    input wire clk, rst_n, issue,
    input wire [3:0] tag,
    input wire signed [31:0] value, bias,
    input wire bypass_bias,
    input wire signed [31:0] vector_value,
    input wire signed [31:0] multiplier,
    input wire [5:0] shift,
    output wire valid,
    output wire [3:0] out_tag,
    output reg signed [31:0] scaled
);
    reg [4:0] v;
    reg [19:0] tags;
    reg signed [31:0] a,b;
    reg signed [63:0] p;
    reg [5:0] s0,s1;
    reg [4:0] s2;
    reg neg2,neg3;

    // |INT32| * (2^31-1) < 2^62. In Q31 mode h = (p + 2^30) >>> 31,
    // so h is the signed high part plus p[30] (ties toward +infinity).
    // Fold this increment into the same adder used for absolute value:
    // for p < 0, |h| = ~high + !p[30]. Even INT32_MIN times the largest
    // multiplier gives |h| <= 2^31-1. Both modes share the barrel shifter.
    wire q31=s1[5];
    wire [30:0] low=(q31 ? p[61:31] : p[30:0]) ^ {31{p[63]}};
    wire [30:0] high=(p[61:31] ^ {31{p[63]}}) & {31{!q31}};
    wire carry=p[63] ^ (q31 && p[30]);
    reg [61:0] magnitude;
    reg [31:0] shifted;
    reg overflow;
    wire [62:0] fraction={magnitude,1'b0} >> s2;
    wire [30:0] overflow_mask=31'h7fffffff << s2;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) v<=0;
        else v<={v[3:0],issue};
    always @(posedge clk) begin
        tags<={tags[15:0],tag};
        a<=bypass_bias ? vector_value : value+bias;
        b<=multiplier;
        s0<=shift;
        p<=a*b;
        s1<=s0;
        magnitude<={high,low}+{61'd0,carry};
        neg2<=p[63]; s2<=s1[4:0];
        shifted<=fraction[31:0];
        overflow<=|(magnitude[61:31] & overflow_mask);
        neg3<=neg2;
        // Final right shift rounds ties away from zero, including for
        // negative products: -(n+round) == ~n + (1-round).
        if (overflow || (&shifted))
            scaled<=neg3 ? 32'sh80000000 : 32'sh7fffffff;
        else scaled<=({1'b0,shifted[31:1]} ^ {32{neg3}})+{31'd0,shifted[0]^neg3};
    end
    assign valid=v[4];
    assign out_tag=tags[19:16];
endmodule
