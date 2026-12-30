// 量化、残差和输出打包。每拍发射一条标量，四位标签 = {像素, 输出通道}。
// 结果队列容纳 4 像素 x 4 通道。权重对应的 bias/mul/shift 按通道各占 3 字。
// POST 在 INT32 累加之后按通道量化；JOIN 前四拍缩放左分支，后四拍缩放右分支。
// 输出 valid 与标签跟随量化流水线前进，不受同时进行的 SDRAM 写等待影响。
module tn_post (
    input wire clk, rst_n,
    input wire [511:0] d,
    input wire [3:0] issue_no, qi,
    input wire [9:0] og,
    input wire [1:0] row, last_row,
    input wire signed [31:0] acc,
    input wire [31:0] rdata,
    input wire load_param, load_vector, load_rhs, store_gap,
    input wire [7:0] gap_byte,
    input wire launch, clear_tile, post_issue, join_issue, join_mode,
    output wire can_write, early_write, start_tail, post_tail,
    output wire tile_done, join_done,
    output wire [31:0] word_data
`ifdef TN_FUSE_SILU
    , output reg [7:0] packed_byte,
    input wire [7:0] post_act
`endif
);
    wire relu=d[8], residual=d[9];
    wire clip_vector=d[7:0]==5;
    wire [15:0] co=d[240+:16];
    wire signed [7:0] zm=d[328+:8], zr=d[336+:8], zy=d[344+:8];
    wire signed [7:0] lo=d[352+:8], high=d[360+:8];
    reg [31:0] params[0:11];
    always @(posedge clk) if (load_param) params[qi]<=rdata;
`ifndef TN_FUSE_SILU
    reg [7:0] packed_byte;
`endif
    function automatic [7:0] clip(input signed [33:0] v, input signed [7:0] mn,mx);
`ifdef TN_P5
        // Out-of-range signed values hit the corresponding INT8 limit
        // regardless of the programmed interval. Only compare low bytes
        // when all high bits agree with bit 7.
        if (v[33] && !(&v[33:7])) clip=mn;
        else if (!v[33] && |v[33:7]) clip=mx;
        else if ($signed(v[7:0])<mn) clip=mn;
        else if ($signed(v[7:0])>mx) clip=mx;
`else
        if (v<$signed({{26{mn[7]}},mn})) clip=mn;
        else if (v>$signed({{26{mx[7]}},mx})) clip=mx;
`endif
        else clip=v[7:0];
    endfunction
`ifdef TN_P2_POST_CLIP
    // 独立 RELU 指令的输入已为 INT8。用原生 8 位比较器直接裁剪，
    // 避免 SDRAM 回读至 result 写端口经过宽位数的累加结果裁剪网络。
    // 此处与 clip 的 34 位符号扩展形式在全部 INT8 输入上等价。
    function automatic [7:0] clip_i8(input signed [7:0] v,mn,mx);
        if (v<mn) clip_i8=mn;
        else if (v>mx) clip_i8=mx;
        else clip_i8=v;
    endfunction
`endif
    // One shared requantization pipeline. For ADD, issue four left scales
    // followed by four right scales. Each side rounds independently.
    reg [7:0] result[0:15];
    reg [31:0] rhs_word;
    reg signed [31:0] lhs[0:3];
    wire [1:0] lane=issue_no[1:0];
    wire [3:0] pi={lane,2'b0}-{2'b0,lane};
    wire signed [7:0] amid=result[{row,lane}];
    wire signed [7:0] ar=rhs_word[8*lane+:8];
`ifdef TN_P5
    // 原 MUL 和 EW 的 MUL/MIN/MAX 仅发射 4..7。两级前置流水
    // 分别寄存去零点后的有符号数和乘积，复用 POST 的量化与饱和。
    // MIN/MAX 同量化域，乘数为 1，移位为 0。
    wire ew=d[7:0]==22, old_mul=d[7:0]==19;
    // Decode once, before any arithmetic. Keep the descriptor fanout
    // and opcode decode off the input-to-scale critical path.
    wire one_input=old_mul || (ew && |d[290:289]);
    reg single_scale, broadcast_c, subtract;
    reg signed [7:0] left_zero;
    always @(posedge clk) if (launch) begin
        single_scale<=one_input;
        broadcast_c<=(ew && d[293]) || (old_mul && d[449]);
        subtract<=ew && d[290:288]==3'd1;
        left_zero<=one_input ? d[327:320] : zm;
    end
    wire signed [8:0] lval=$signed({amid[7],amid})-left_zero;
    wire signed [8:0] rval=$signed({ar[7],ar})-zr;
    reg signed [8:0] a_q,b_q;
    reg signed [17:0] value_q;
    reg [1:0] lane_q,scale_lane;
    reg pair_valid,value_valid;
    wire signed [17:0] product=a_q*b_q;
    wire signed [8:0] selected=((a_q<b_q) ^ d[290]) ? a_q : b_q;
    always @(posedge clk) begin
        a_q<=lval; b_q<=rval;
        lane_q<=lane; scale_lane<=lane_q;
        value_q<=ew && (d[290] || d[288]) ? {{9{selected[8]}},selected} : product;
    end
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin pair_valid<=0; value_valid<=0; end
        else begin pair_valid<=join_issue && single_scale; value_valid<=pair_valid; end
    wire [3:0] scale_tag=single_scale ? {2'b01,scale_lane} : issue_no;
    wire issue_join=single_scale ? value_valid : join_issue;
    wire right_scale=!single_scale && issue_no[2];
    wire signed [8:0] side=issue_no[2] ? rval : lval;
    wire signed [31:0] join_value=single_scale ? {{14{value_q[17]}},value_q} :
                                               {{23{side[8]}},side};
`else
    wire signed [31:0] lval=$signed({{24{amid[7]}},amid})-$signed({{24{zm[7]}},zm});
    wire signed [31:0] rval=$signed({{24{ar[7]}},ar})-$signed({{24{zr[7]}},zr});
    wire [3:0] scale_tag=issue_no;
    wire issue_join=join_issue, right_scale=issue_no[2];
    wire signed [31:0] join_value=issue_no[2] ? rval : lval;
`endif
    wire scale_valid;
    wire [3:0] tag;
    wire signed [31:0] scaled;
`ifdef TN_POST_OVERLAP
    // After issuing two OC4 words, the remaining tags can enter the
    // quantizer during YREQ/YWAIT. DMA progress never clocks the tags.
    reg tail_active;
    assign post_tail=tail_active;
`else
    assign post_tail=1'b0;
`endif
    tn_quant u_scale(.clk(clk),.rst_n(rst_n),.issue(post_issue || issue_join || post_tail),
`ifdef TN_P5
        .tag(scale_tag),.value(acc),.bias(params[pi]),
        .bypass_bias(join_mode),.vector_value(join_value),
`else
        .tag(scale_tag),.value(join_mode ? join_value : acc),
        .bias(join_mode ? 32'd0 : params[pi]),
`endif
        .multiplier(join_mode ? (right_scale?d[478:448]:d[414:384]) : params[pi+1][30:0]),
        .shift(join_mode ? (right_scale?d[484:480]:d[420:416]) : params[pi+2][4:0]),
        .valid(scale_valid),.out_tag(tag),.scaled(scaled));
    wire signed [33:0] wide={{2{scaled[31]}},scaled};
    wire signed [31:0] lhs_val=lhs[tag[1:0]];
    wire [11:0] tag_co={og,tag[1:0]};
    // Separate accumulation/zero-point addition and saturation from
    // the high-fanout write port. Delay tags and completion with data.
    reg signed [33:0] sum_q;
    reg signed [7:0] lo_q,hi_q;
    reg pad_q, sum_valid, packed_valid;
    reg [3:0] sum_tag,packed_tag;
`ifdef TN_FUSE_SILU
    // Apply SiLU after INT8 saturation. Only fused tiles pay one drain cycle.
    reg act_valid;
    reg [3:0] act_tag;
    reg [7:0] act_byte;
    always @(posedge clk) begin
        act_tag<=packed_tag;
        act_byte<=post_act;
    end
    always @(posedge clk or negedge rst_n)
        if (!rst_n) act_valid<=0;
`ifdef TN_P6
        // A prefetched skip can enter JOIN immediately after DRAIN.
        // Never replay the last unactivated POST byte as an activated tag.
        else act_valid<=packed_valid && (!residual || join_mode);
`else
        else act_valid<=packed_valid;
`endif
`ifdef TN_P6
    wire final_stage=!residual || join_mode;
    wire activate=d[10] && final_stage;
`else
    wire activate=d[10];
`endif
    wire result_valid=activate ? act_valid : packed_valid;
    wire [3:0] result_tag=activate ? act_tag : packed_tag;
    wire [7:0] result_byte=activate ? act_byte : packed_byte;
`else
    wire result_valid=packed_valid;
    wire [3:0] result_tag=packed_tag;
    wire [7:0] result_byte=packed_byte;
`endif
    wire signed [7:0] zero_point=join_mode ? zy : zm;
`ifdef TN_P5
    // SUB 先分别缩放并饱和到 INT32，再按 34 位计算 L + (~R) + (zy + 1)。
    // 不能在 INT32 上直接取负，否则 INT32_MIN 会溢出。
    wire signed [33:0] skip=join_mode && !single_scale ? {{2{lhs_val[31]}},lhs_val} : 34'sd0;
    wire signed [8:0] adjusted_zero=$signed({zero_point[7],zero_point})+$signed({8'd0,subtract});
    always @(posedge clk) begin
        sum_q<=(wide ^ {34{subtract}})+skip+{{25{adjusted_zero[8]}},adjusted_zero};
`else
    wire signed [33:0] skip=join_mode ? {{2{lhs_val[31]}},lhs_val} : 34'sd0;
    always @(posedge clk) begin
        sum_q<=wide+skip+$signed({{26{zero_point[7]}},zero_point});
`endif
        pad_q<=!join_mode && tag_co>=co[11:0];
`ifdef TN_P6
        lo_q<=relu && final_stage ? lo : 8'sh80;
        hi_q<=relu && final_stage ? high : 8'sh7f;
`else
        lo_q<=relu && !join_mode ? lo : 8'sh80;
        hi_q<=relu && !join_mode ? high : 8'sh7f;
`endif
        sum_tag<=tag;
        packed_tag<=sum_tag;
        packed_byte<=pad_q ? zy : clip(sum_q,lo_q,hi_q);
    end
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin sum_valid<=0; packed_valid<=0; end
        else begin
            sum_valid<=scale_valid && (!join_mode || tag[2]);
            packed_valid<=sum_valid;
        end
`ifdef TN_EARLY_WRITE
    // One ready bit per OC4 word. Tags emerge in order. When the last
    // lane is stored, subsequent writes can use the word even with a
    // zero-stall DMA target. JOIN still needs the full intermediate tile.
    reg [3:0] word_ready;
    always @(posedge clk) begin
        if (launch) word_ready<=4'hf; // vector or GAP
        else if (clear_tile) word_ready<=0;
        else if (result_valid && result_tag[1:0]==3)
            word_ready[result_tag[3:2]]<=1'b1;
    end
    assign can_write=word_ready[row];
    assign early_write=!residual && last_row[1];
`else
    assign can_write=1'b1;
    assign early_write=1'b0;
`endif
`ifdef TN_POST_OVERLAP
    assign start_tail=early_write && issue_no==7;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) tail_active<=0;
        else if (post_issue && start_tail) tail_active<=1;
        else if (post_tail && issue_no=={last_row,2'b11}) tail_active<=0;
    end
`else
    assign start_tail=1'b0;
`endif

    // 末尾的 FC 可能只有 1..3 个有效通道，未使用字节已经填 zy。
    // 加法等待右支最后一项；提前写回仅在没有残差且至少三行时启用。
    assign tile_done=result_valid && result_tag=={last_row,2'b11};
`ifdef TN_P6
    assign join_done=result_valid && result_tag==7;
`else
    assign join_done=packed_valid && packed_tag==7;
`endif
    assign word_data={result[{row,2'd3}],result[{row,2'd2}],result[{row,2'd1}],result[{row,2'd0}]};
    integer j;
    always @(posedge clk) begin
`ifdef TN_P5
        if (load_rhs) rhs_word<=broadcast_c ? {4{rdata[7:0]}} : rdata;
`else
        if (load_rhs) rhs_word<=rdata;
`endif
        if (scale_valid && join_mode && !tag[2]) lhs[tag[1:0]]<=scaled;
        if (result_valid)
            result[join_mode ? {row,result_tag[1:0]} : result_tag]<=result_byte;
        if (load_vector)
            for (j=0;j<4;j=j+1)
`ifdef TN_STREAM_ROUTE
                result[j]<=rdata[8*j+:8];
`elsif TN_P2_POST_CLIP
                result[j]<=clip_vector ? clip_i8($signed(rdata[8*j+:8]),lo,high)
                                       : rdata[j*8+:8];
`else
                result[j]<=clip_vector ? clip($signed({{26{rdata[8*j+7]}},rdata[8*j+:8]}),lo,high)
                                       : rdata[j*8+:8];
`endif
        if (store_gap) result[issue_no]<=gap_byte;
    end
endmodule
