// 有符号 INT8 点积阵列。行 i 对应 4 个空间位置，列 j 对应同一 OC4 的 4 个通道。
// PW、FC、DENSE3 和 RGB 路径广播选中的输入字节；DW 每列选自己的输入通道。
// 中心化 x-zx 范围为 -255..255，必须扩到 9 位。权重是零点为 0 的有符号数。
// 16 路版本每拍处理 1 个 K。32 路版本把两个相邻 K 分给成对乘法器，
// 在累加前先归约。空间路径令第二个权重为零，仍按一个 tap 前进。
// sel={像素号,输出通道号} 选择 16 个独立 INT32 累加结果之一送给 tn_post。
module tn_mac (
    input wire clk, clear, valid, dw,
    input wire [1:0] channel,
    input wire signed [7:0] zx,
    input wire [127:0] pixels,
    input wire [31:0] weights,
`ifdef TN_MAC32
    // High half of a channel pair. The engine sends zero for spatial ops.
    input wire [31:0] weights_odd,
`endif
    input wire [3:0] sel,
    output wire signed [31:0] result
);
    reg mul_valid;
`ifdef TN_P6
    // K <= 9*1280. Even all equal signs give |sum| <= 376012800 < 2^29.
    // Bias is added outside the array, after sign extension to INT32.
    localparam ACC_BITS=30;
`else
    localparam ACC_BITS=32;
`endif
    wire [ACC_BITS-1:0] sums[0:15];
    // 有效位跟随 DSP 输出寄存器。clear 只清反馈和有效位，不复位乘法器。
    always @(posedge clk) mul_valid <= valid && !clear;
`ifdef TN_MAC32
    reg pair_valid;
    always @(posedge clk) pair_valid <= mul_valid && !clear;
`endif
    genvar i,j;
    generate for (i=0;i<4;i=i+1) begin: rows
        wire [31:0] x=pixels[32*i+:32];
        wire signed [7:0] v=x[channel*8+:8];
`ifdef TN_MAC32
        wire signed [7:0] odd=channel[1] ? x[31:24] : x[15:8];
`endif
        for (j=0;j<4;j=j+1) begin: cols
            wire signed [7:0] a=dw ? x[8*j+:8] : v;
            wire signed [8:0] center=$signed(a)-$signed(zx);
            // Explicit multiplier with a continuously clocked output.
            // Keep the sum and its clear/enable out of the DSP accumulator.
            wire signed [8:0] weight={weights[j*8+7],weights[j*8+:8]};
`ifdef SYNTHESIS
            wire signed [17:0] product;
            MULT9X9 #(.AREG(1'b0), .BREG(1'b0), .PIPE_REG(1'b0), .OUT_REG(1'b1),
                      .ASIGN_REG(1'b0), .BSIGN_REG(1'b0)) u_product (
                .A(center), .B(weight), .ASIGN(1'b1), .BSIGN(1'b1),
                .SIA(9'd0), .SIB(9'd0), .ASEL(1'b0), .BSEL(1'b0),
                .CLK(clk), .CE(1'b1), .RESET(1'b0), .DOUT(product), .SOA(), .SOB());
`else
            reg signed [17:0] product;
            always @(posedge clk) product<=center*weight;
`endif
`ifdef TN_MAC32
            // Use the same per-column input selection on both halves of
            // each DSP. DW masks the second product with a zero weight.
            wire signed [7:0] a_odd=dw ? x[8*j+:8] : odd;
            wire signed [8:0] center_odd=$signed(a_odd)-$signed(zx);
            wire signed [8:0] w_odd={weights_odd[j*8+7],weights_odd[j*8+:8]};
`ifdef SYNTHESIS
            wire signed [17:0] product_odd;
            MULT9X9 #(.AREG(1'b0), .BREG(1'b0), .PIPE_REG(1'b0), .OUT_REG(1'b1),
                      .ASIGN_REG(1'b0), .BSIGN_REG(1'b0)) u_odd (
                .A(center_odd), .B(w_odd), .ASIGN(1'b1), .BSIGN(1'b1),
                .SIA(9'd0), .SIB(9'd0), .ASEL(1'b0), .BSEL(1'b0),
                .CLK(clk), .CE(1'b1), .RESET(1'b0), .DOUT(product_odd), .SOA(), .SOB());
`else
            reg signed [17:0] product_odd;
            always @(posedge clk) product_odd<=center_odd*w_odd;
`endif
            // 独立归约拍缩短反馈路径。主状态机对应多等待一个 REDUCE。
`ifdef TN_P6
            // |product| <= 255*128 = 32640 and |pair| <= 65280.
            reg signed [16:0] pair;
            always @(posedge clk) pair<=$signed(product[15:0])+$signed(product_odd[15:0]);
            wire signed [ACC_BITS-1:0] term={{(ACC_BITS-17){pair[16]}},pair};
`else
            reg signed [18:0] pair;
            always @(posedge clk) pair<=product+product_odd;
            wire signed [31:0] term={{13{pair[18]}},pair};
`endif
            wire add_valid=pair_valid;
`else
            wire signed [ACC_BITS-1:0] term={{(ACC_BITS-18){product[17]}},product};
            wire add_valid=mul_valid;
`endif
            reg signed [ACC_BITS-1:0] sum;
            always @(posedge clk) begin
                if (clear) sum<=0;
                else if (add_valid) sum<=sum+term;
            end
            assign sums[4*i+j]=sum;
        end
    end endgenerate
    assign result={{(32-ACC_BITS){sums[sel][ACC_BITS-1]}},sums[sel]};
endmodule
