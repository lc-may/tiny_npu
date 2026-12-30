// INT8 逐点乘与 SE 门控。调用方提供一个 OC4 输入字和一个对齐后的 RHS 字，
// start 时锁存，done 时 result[31:0] 有效。连续四拍发射四个通道，通道号
// 经过定点量化流水线返回。相邻两字之间等待 SDRAM，不需跨字 FIFO。
// y = sat8(zy + round((x-zx)*(r-zr)*M/2^S))。两路差为 9 位有符号数。
module tn_mul (
    input wire clk, rst_n, start,
    input wire [31:0] lhs, rhs,
    input wire signed [7:0] zx, zr, zy,
    input wire [30:0] multiplier,
    input wire [4:0] shift,
    output reg done,
    output reg [31:0] result
);
    reg [31:0] a, b;
    reg [2:0] issued;
    reg [1:0] lane;
    reg valid;
    wire signed [8:0] x=$signed({a[7],a[7:0]})-zx;
    wire signed [8:0] r=$signed({b[7],b[7:0]})-zr;
    reg signed [17:0] product;
    wire [3:0] tag;
    wire ready;
    wire signed [31:0] scaled;
    tn_quant u_scale(.clk(clk),.rst_n(rst_n),.issue(valid),.tag({2'b0,lane}),
`ifdef TN_P5
        // Standalone simulations only. P5 routes MUL through tn_post.
        .bypass_bias(1'b0),.vector_value(32'd0),
`endif
        .value({{14{product[17]}},product}),.bias(32'd0),.multiplier(multiplier),
        .shift(shift),.valid(ready),.out_tag(tag),.scaled(scaled));
    // 先将缩放结果限制到 [-256,255]，任意 INT8 零点都无法将范围外的值
    // 拉回有效区间。避免把 32 位加法和双边界比较串到写回路径。
    wire signed [8:0] narrow=scaled>255 ? 9'sd255 : scaled< -256 ? 9'sh100 : scaled[8:0];
    wire signed [9:0] shifted=narrow+$signed({{2{zy[7]}},zy});
    wire [7:0] clipped=shifted>127 ? 8'h7f : shifted< -128 ? 8'h80 : shifted[7:0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            issued<=4; valid<=0; done<=0;
        end else begin
            done<=ready && tag==3;
            valid<=!issued[2];
            if (start) begin
                a<=lhs; b<=rhs; issued<=0;
            end else if (!issued[2]) begin
                a<=a>>8; b<=b>>8; issued<=issued+1'b1;
                product<=x*r; lane<=issued[1:0];
            end
            if (ready) result<={clipped,result[31:8]};
        end
    end
endmodule
