// 全局均值池化数据通路。每次处理一组 4 通道，地址步进由主 FSM 负责。
// 先减输入零点后累加，四路共用一个逐位恢复除法器。先取绝对值，
// 迭代 32 拍后用 2*余数 >= 像素数向远离零方向舍入，再恢复符号和零点。
// 几何模块要求输入、输出零点相同。等尺度是软件约束，GAP 不做重定标。
module tn_gap (
    input wire clk, clear, accumulate, div_start, div_step, div_finish,
    input wire [31:0] rdata,
    input wire [15:0] ipix,
    input wire signed [7:0] zx, zy,
    input wire [1:0] lane,
    output wire div_last,
    output reg [7:0] gap_byte
);
    reg signed [31:0] sums[0:3];
    reg [31:0] quotient;
    reg [16:0] remainder;
    reg [5:0] div_left;
    reg neg;
    wire [17:0] trial={remainder,quotient[31]};
    wire take=trial>={2'd0,ipix};
    // |mean(x-z)| <= 255. With zx==zy the restored average always fits INT8.
    wire [8:0] gap_round={1'b0,quotient[7:0]}+{8'b0,({remainder,1'b0}>={2'd0,ipix})};
    assign div_last=div_left==1;
    integer j;
    always @(posedge clk) begin
        if (clear)
            for (j=0;j<4;j=j+1) sums[j]<=0;
        else if (accumulate)
            for (j=0;j<4;j=j+1)
                sums[j]<=sums[j]+$signed({{24{rdata[8*j+7]}},rdata[j*8+:8]})
                         -$signed({{24{zx[7]}},zx});
        if (div_start) begin
            neg<=sums[lane][31];
            quotient<=sums[lane][31] ? -sums[lane] : sums[lane];
            remainder<=0;
            div_left<=32;
        end else if (div_step) begin
            remainder<=take ? trial[16:0]-{1'b0,ipix} : trial[16:0];
            quotient<={quotient[30:0],take};
            div_left<=div_left-1'b1;
        end
        if (div_finish) gap_byte<=neg ? zy-gap_round[7:0] : zy+gap_round[7:0];
    end
endmodule
