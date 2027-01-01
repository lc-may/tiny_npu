// 局部平均池化的归约通路。外层 tn_route 只为实际命中的像素发出 add。
// 对同一量化域的原始 INT8 值求平均。补边不加入总和，也不参与除数。
// 最高 25 个样本，和在 [-3200,3175]。四通道共享一个逐位除法器。
// 绝对值加 floor(count/2) 后除以 count，负数在最后恢复符号。
module tn_pool_mean(
    input wire clk, clear, add, begin_lane, advance,
    input wire [31:0] word_in,
    input wire [1:0] lane,
    output wire [7:0] value
);
    reg signed [12:0] sum[0:3];
    reg [4:0] count;
    integer i;
    always @(posedge clk) begin
        if (clear) begin
            for (i=0;i<4;i=i+1) sum[i]<=0;
            count<=0;
        end else if (add) begin
            for (i=0;i<4;i=i+1)
                sum[i]<=sum[i]+$signed({{5{word_in[i*8+7]}},word_in[i*8+:8]});
            count<=count+1'b1;
        end
    end
    wire signed [12:0] current=sum[lane];
    wire [12:0] magnitude=current[12] ? -current : current;
    reg [12:0] div;
    reg negative;
    wire [5:0] trial=div[12:7];
    wire take=trial>={1'b0,count};
    wire [5:0] rem_next=take ? trial-{1'b0,count} : trial;
    // 商最多 128，初始高五位已经小于 count。八次移位即可产生一个字节。
    always @(posedge clk) begin
        if (begin_lane) begin
            div<=magnitude+{9'b0,count[4:1]};
            negative<=current[12];
        end else if (advance) div<={rem_next[4:0],div[6:0],take};
    end
    assign value=negative ? -div[7:0] : div[7:0];
endmodule
