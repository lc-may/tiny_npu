// 全局均值池化数据通路。每次处理一组 4 通道，地址步进由主 FSM 负责。
// 四路共用一个逐位恢复除法器。恰好半单位时朝远离量化零点的方向舍入。
// 几何模块要求输入、输出零点相同。等尺度是软件约束，GAP 不做重定标。
module tn_gap (
    input wire clk, clear, accumulate, div_start, div_step, div_finish,
`ifdef TN_STREAM_OPS
    input wire [3:0] last_group, read_group,
`endif
    input wire [31:0] rdata,
    input wire [15:0] ipix,
    input wire signed [7:0] zx, zy,
    input wire [1:0] lane,
    output wire div_last,
    output reg [7:0] gap_byte
);
`ifdef TN_STREAM_OPS
    // Interleaved OC4 partial sums. A first pass seeds each group directly
    // from the input, avoiding both a RAM reset and stale words across lists.
    // 224*224*255 < 2^24. P6 sums x+128, avoiding signed partial sums.
    reg first;
    reg [3:0] group_no;
    // The divider samples once, on DIV_INIT. Keep the DMA return and
    // dispatch acknowledgement out of the partial-sum RAM read address.
    wire [3:0] at=div_start ? read_group : group_no;
`ifdef TN_P6
    wire [23:0] sums[0:3];
`else
    wire signed [24:0] sums[0:3];
`endif
    always @(posedge clk) begin
        if (clear) begin first<=1; group_no<=0; end
        else if (accumulate) begin
            if (group_no==last_group) begin group_no<=0; first<=0; end
            else group_no<=group_no+1'b1;
        end
    end
    genvar i;
    for (i=0;i<4;i=i+1) begin: partial
`ifdef TN_P6
        reg [23:0] memory[0:15];
        wire [7:0] sample=rdata[8*i+:8]^8'h80;
        assign sums[i]=memory[at];
        always @(posedge clk) if (accumulate)
            memory[group_no]<=(first ? 24'd0 : sums[i])+{16'd0,sample};
`else
        reg signed [24:0] memory[0:15];
        wire signed [8:0] centered=$signed({rdata[8*i+7],rdata[8*i+:8]})-$signed({zx[7],zx});
        assign sums[i]=memory[at];
        always @(posedge clk) if (accumulate)
            memory[group_no]<=(first ? 25'd0 : sums[i])+{{16{centered[8]}},centered};
`endif
    end
`ifndef TN_P6
    wire [24:0] selected=sums[lane];
`ifndef TN_P5
    wire [24:0] magnitude=selected[24] ? -selected : selected;
`endif
`endif
    reg [7:0] quotient;
    reg [3:0] div_left;
`else
    reg signed [31:0] sums[0:3];
    reg [31:0] quotient;
    reg [5:0] div_left;
`endif
`ifdef TN_P6
    // zx == zy. The mean of x+128 is unsigned. At an exact half, round up
    // iff the unrounded mean is above zx+128. Reuse the divider's subtract
    // and borrow bit for both the restoring step and the final comparison.
    reg [15:0] remainder;
    wire [16:0] trial={remainder,div_finish ? 1'b0 : quotient[7]};
    wire [17:0] delta={1'b0,trial}-{2'd0,ipix};
    wire take=!delta[17];
    wire [7:0] zero=zx^8'h80;
    wire round_up=take && (|delta[16:0] || quotient>=zero);
    assign div_last=div_left==1;
    always @(posedge clk) begin
        if (div_start) begin
            {remainder,quotient}<=sums[lane];
            div_left<=8;
        end else if (div_step) begin
            remainder<=take ? delta[15:0] : trial[15:0];
            quotient<={quotient[6:0],take};
            div_left<=div_left-1'b1;
        end
        if (div_finish) gap_byte<=(quotient+{7'd0,round_up})^8'h80;
    end
`else
    reg [16:0] remainder;
    reg neg;
    wire [17:0] trial={remainder,quotient[$bits(quotient)-1]};
    wire take=trial>={2'd0,ipix};
    // |mean(x-z)| <= 255. With zx==zy the restored average always fits INT8.
    wire [8:0] gap_round={1'b0,quotient[7:0]}+{8'b0,({remainder,1'b0}>={2'd0,ipix})};
    assign div_last=div_left==1;
    integer j;
    always @(posedge clk) begin
`ifndef TN_STREAM_OPS
        if (clear)
            for (j=0;j<4;j=j+1) sums[j]<=0;
        else if (accumulate)
            for (j=0;j<4;j=j+1)
                sums[j]<=sums[j]+$signed({{24{rdata[8*j+7]}},rdata[j*8+:8]})
                         -$signed({{24{zx[7]}},zx});
`endif
        if (div_start) begin
`ifdef TN_STREAM_OPS
            // The integer quotient never exceeds 255. Seed the restoring
            // divider with the high bits, then emit only eight quotient bits.
            neg<=selected[24];
`ifdef TN_P5
            // Break RAM read -> lane select -> negate into two cycles.
            // Reuse the divider registers for the signed input.
            {remainder,quotient}<=selected;
            div_left<=9;
`else
            quotient<=magnitude[7:0];
            remainder<=magnitude[24:8];
            div_left<=8;
`endif
`else
            neg<=sums[lane][31];
            quotient<=sums[lane][31] ? -sums[lane] : sums[lane];
            remainder<=0;
            div_left<=32;
`endif
`ifdef TN_P5
        end else if (div_step && div_left==9) begin
            if (neg) {remainder,quotient}<= -{remainder,quotient};
            div_left<=8;
`endif
        end else if (div_step) begin
            remainder<=take ? trial[16:0]-{1'b0,ipix} : trial[16:0];
            quotient<={quotient[$bits(quotient)-2:0],take};
            div_left<=div_left-1'b1;
        end
        if (div_finish) gap_byte<=neg ? zy-gap_round[7:0] : zy+gap_round[7:0];
    end
`endif
endmodule
