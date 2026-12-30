// 共享定点缩放单元，每拍接受一个有符号值。输入加 bias 必须在 INT32 内。
// 数学结果为 round((value+bias)*multiplier / 2^shift)，恰好一半时远离零。
// 五级数据与标签同行，未发射的拍也推进流水线，由 valid 标出有效结果。
// 本模块输出 INT32，零点、饱和到 INT8、融合激活和 OC4 拼装位于 tn_post。
module tn_quant (
    input wire clk, rst_n, issue,
    input wire [3:0] tag,
    input wire signed [31:0] value, bias,
`ifdef TN_P5
    input wire bypass_bias,
    input wire signed [31:0] vector_value,
`endif
    input wire [30:0] multiplier,
    input wire [4:0] shift,
    output wire valid,
    output wire [3:0] out_tag,
    output reg signed [31:0] scaled
);
    reg [4:0] v;
    reg [19:0] tags;
    reg signed [31:0] a,b;
    reg signed [63:0] p;
    reg [4:0] s0,s1,s2;
`ifdef TN_P6
    // |INT32| * (2^31-1) < 2^62. Only 31 magnitude bits and the round
    // bit are needed after shifting. A mask detects all higher bits.
    reg [61:0] magnitude;
    reg [31:0] shifted;
    reg overflow;
    wire [62:0] fraction={magnitude,1'b0} >> s2;
    wire [30:0] overflow_mask=31'h7fffffff << s2;
`else
    reg [62:0] magnitude;
    reg [63:0] shifted;
    wire [31:0] rounded=shifted[32:1]+{31'd0,shifted[0]};
`endif
    reg neg2,neg3;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) v<=0;
        else v<={v[3:0],issue};
    always @(posedge clk) begin
        tags<={tags[15:0],tag};
`ifdef TN_P5
        // Each vector operand is already centered. Bypass the MAC adder.
        a<=bypass_bias ? vector_value : value+bias;
`else
        a<=value+bias;
`endif
        b<={1'b0,multiplier};
        s0<=shift;
        p<=a*b;
        s1<=s0;
`ifdef TN_P6
        magnitude<=p[63] ? -p[61:0] : p[61:0];
        neg2<=p[63]; s2<=s1;
        shifted<=fraction[31:0];
        overflow<=|(magnitude[61:31] & overflow_mask);
        neg3<=neg2;
        // For a negative product, -(n+round) == ~n + (1-round).
        // An all-ones low word rounds to 2^31, also a saturation case.
        if (overflow || (&shifted))
            scaled<=neg3 ? 32'sh80000000 : 32'sh7fffffff;
        else scaled<=({1'b0,shifted[31:1]} ^ {32{neg3}})+{31'd0,shifted[0]^neg3};
`else
        // 先转绝对值，延迟符号到末级。乘数最多 31 位，幅值可用 63 位保存。
        magnitude<=p[63] ? -p[62:0] : p[62:0];
        neg2<=p[63]; s2<=s1;
        // 额外的低位充当半单位舍入位，shift=0 时自然为零。
        shifted<={magnitude,1'b0} >> s2;
        neg3<=neg2;
        if (|shifted[63:32] || rounded[31])
            scaled<=neg3 ? 32'sh80000000 : 32'sh7fffffff;
        else scaled<=neg3 ? -$signed(rounded) : $signed(rounded);
`endif
    end
    assign valid=v[4];
    assign out_tag=tags[19:16];
endmodule
