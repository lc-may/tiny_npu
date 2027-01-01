// INT8 分类向量的 Softmax。C 为 1..1280，NHWC4 最后一字允许尾通道。
// D4 指向 256 个 UINT32 表项，exp(-delta*scale*beta) 预先以 Q20 量化。
// 先读入表，再用三次输入扫描依次求 max、exp 总和和各类别概率。
// 输入零点在差值 x_max-x 中抵消；Q0.8 输出存成 INT8 (zero=-128)。
// 只有真实 C 个字节参与归约，输出的补齐字节固定为 -128。
module tn_softmax (
    input wire clk, rst_n, start, active,
    input wire [511:0] d,
    output wire req, wr, done,
    output wire [20:0] addr,
    output wire [31:0] data,
    input wire ready, ack,
    input wire [31:0] rdata,
    output wire table_we,
    output wire [7:0] table_addr,
    input wire [31:0] table_q
);
    localparam [4:0] IDLE=0, TABLE_REQ=1, TABLE_WAIT=2,
        MAX_REQ=3, MAX_WAIT=4, MAX_BYTE=5,
        SUM_REQ=6, SUM_WAIT=7, SUM_LOOKUP=8, SUM_ADD=9,
        OUT_REQ=10, OUT_WAIT=11, OUT_LOOKUP=12, DIV_START=13,
        DIV_STEP=14, DIV_ROUND=15, PACK=16,
        WRITE_REQ=17, WRITE_WAIT=18, FINISH=19;
    reg [4:0] state;
    wire [20:0] x_base=d[34+:21];
    wire [10:0] channels=d[224+:11];
    // Geometry admits only D15=0 (legacy) or 0x534d (row Q0.7).
    // Reuse the table loader counter for rows once the table is resident.
    wire row_mode=d[480];
    wire [7:0] limit={~row_mode,7'h7f};
    reg [20:0] row_base;
    reg [20:0] read_ptr, write_ptr;
    reg [7:0] table_index;
    reg [10:0] remaining;
    reg [1:0] lane;
    reg [31:0] input_word, output_word;
    reg signed [7:0] maximum;
    reg [30:0] sum;

    // 表项均非负且不超过 Q20 的 1。限制表项范围使 31 位总和不会溢出：
    // 1280 * 2^20 = 1,342,177,280 < 2^31。原始字存入空闲权重库，读出时限幅。
    wire [20:0] exp_value=|table_q[31:20] ? 21'h100000 : {1'b0,table_q[19:0]};
    wire [7:0] delta=maximum-input_word[7:0];
    assign table_we=active && state==TABLE_WAIT && ack;
    assign table_addr=state==TABLE_WAIT ? table_index : delta;

    // 恢复余数除法：exp < sum 时从余数 exp 开始，逐拍生成 8 位商。
    // 第 9 次比较根据余数舍入，商最大饱和至 255。每拍只需 32 位减法和
    // 选择器，不需要组合除法器、乘法器或 DSP。sum=exp 时概率为 1。
    reg [30:0] remainder;
    reg [7:0] quotient, probability;
    reg [2:0] div_bit;
    wire [32:0] trial={1'b0,remainder,1'b0}-{2'b00,sum};
    wire subtract_ok=!trial[32];

    assign req=state==TABLE_REQ || state==MAX_REQ || state==SUM_REQ ||
               state==OUT_REQ || state==WRITE_REQ;
    assign wr=state==WRITE_REQ;
    assign addr=wr ? write_ptr : read_ptr;
    assign data=output_word;
    assign done=state==FINISH;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) state<=IDLE;
        else if (start) begin
            read_ptr<=d[130+:21];
            row_base<=x_base;
            write_ptr<=d[98+:21];
            table_index<=0;
            maximum<=-8'sd128;
            remaining<=channels;
            sum<=0;
            state<=TABLE_REQ;
        end else if (active) case(state)
            TABLE_REQ: if (ready) state<=TABLE_WAIT;
            TABLE_WAIT: if (ack) begin
                table_index<=table_index+1'b1;
                read_ptr<=read_ptr+1'b1;
                if (table_index==255) begin
                    table_index<=row_mode ? d[208+:8] : 8'd1;
                    read_ptr<=x_base;
                    state<=MAX_REQ;
                end else state<=TABLE_REQ;
            end
            MAX_REQ: if (ready) state<=MAX_WAIT;
            MAX_WAIT: if (ack) begin
                input_word<=rdata;
                read_ptr<=read_ptr+1'b1;
                lane<=0;
                state<=MAX_BYTE;
            end
            MAX_BYTE: begin
                if ($signed(input_word[7:0])>maximum)
                    maximum<=input_word[7:0];
                input_word<=input_word>>8;
                remaining<=remaining-1'b1;
                lane<=lane+1'b1;
                if (remaining==1) begin
                    read_ptr<=row_base;
                    remaining<=channels;
                    state<=SUM_REQ;
                end else if (lane==3) state<=MAX_REQ;
            end
            SUM_REQ: if (ready) state<=SUM_WAIT;
            SUM_WAIT: if (ack) begin
                input_word<=rdata;
                read_ptr<=read_ptr+1'b1;
                lane<=0;
                state<=SUM_LOOKUP;
            end
            SUM_LOOKUP: state<=SUM_ADD;
            SUM_ADD: begin
                sum<=sum+{10'b0,exp_value};
                input_word<=input_word>>8;
                remaining<=remaining-1'b1;
                lane<=lane+1'b1;
                if (remaining==1) begin
                    read_ptr<=row_base;
                    remaining<=channels;
                    state<=OUT_REQ;
                end else state<=lane==3 ? SUM_REQ : SUM_LOOKUP;
            end
            OUT_REQ: if (ready) state<=OUT_WAIT;
            OUT_WAIT: if (ack) begin
                input_word<=rdata;
                output_word<=32'h80808080;
                read_ptr<=read_ptr+1'b1;
                lane<=0;
                state<=OUT_LOOKUP;
            end
            OUT_LOOKUP: state<=DIV_START;
            DIV_START: begin
                remainder<={10'b0,exp_value};
                quotient<=0;
                div_bit<={2'b0,row_mode};
                // 合法表的 delta=0 项为 2^20，总和至少为 2^20。
                // 防护损坏的全零表，避免出现无定义的除零。
                if (sum==0 || exp_value==0) begin
                    probability<=0;
                    state<=PACK;
                end else if ({10'b0,exp_value}>=sum) begin
                    probability<=limit;
                    state<=PACK;
                end else state<=DIV_STEP;
            end
            DIV_STEP: begin
                remainder<=subtract_ok ? trial[30:0] : {remainder[29:0],1'b0};
                quotient<={quotient[6:0],subtract_ok};
                div_bit<=div_bit+1'b1;
                if (div_bit==7) state<=DIV_ROUND;
            end
            DIV_ROUND: begin
                probability<=subtract_ok && quotient!=limit ? quotient+1'b1 : quotient;
                state<=PACK;
            end
            PACK: begin
                output_word[lane*8+:8]<=probability^{~row_mode,7'b0};
                input_word<=input_word>>8;
                remaining<=remaining-1'b1;
                lane<=lane+1'b1;
                state<=remaining==1 || lane==3 ? WRITE_REQ : OUT_LOOKUP;
            end
            WRITE_REQ: if (ready) state<=WRITE_WAIT;
            WRITE_WAIT: if (ack) begin
                write_ptr<=write_ptr+1'b1;
                if (remaining!=0) state<=OUT_REQ;
                else if (table_index==1) state<=FINISH;
                else begin
                    table_index<=table_index-1'b1;
                    row_base<=read_ptr;
                    remaining<=channels;
                    maximum<=-8'sd128;
                    sum<=0;
                    state<=MAX_REQ;
                end
            end
            default: state<=IDLE;
        endcase
    end
endmodule
