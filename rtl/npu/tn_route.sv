// NHWC4 特征图路由与窗口遍历。start 初始化本层，active 允许推进。
// UP2、CONCAT、SLICE、MAX5、COL3、SiLU 和 P1 扩展共享 OC4 字写回。
// 局部池化在窗口准备阶段判断边界，WAIT_R 仅归约有效 tap。LUT 在首像素前
// 预取常量表。MUL 暂存左输入后再读右输入。三者均不占用卷积 MAC。
// DENSE3 借用同一遍历器，只在 XWAIT 向 tn_operand_cache 喂数；MAC 计算
// 和写回时本模块暂停，x/y、tap 和通道组计数器保持在下一次取数的位置。
module tn_route (
    input wire clk, rst_n, start, active,
    output wire patch_valid, patch_pad,
`ifdef TN_FUSE_SILU
    input wire [7:0] post_byte,
    output wire [7:0] post_act,
`endif
`ifdef TN_STREAM_ROUTE
    input wire [18:0] input_words, total_words,
    output wire [10:0] read_count,
`endif
`ifdef TN_DENSE_ROWS
    output wire [10:0] patch_count,
`endif
    input wire [511:0] d,
    input wire [16:0] pitch,
    output wire done, req, wr,
    output wire [20:0] addr,
    output wire [31:0] data,
    input wire ready, ack,
    input wire [31:0] rdata
);
    localparam UP2=8, CAT=9, SLICE=10, MAX5=11, COL3=12, SILU=13;
    localparam [4:0] IDLE=0, PIXEL=1, PREP=2, READ=3, WAIT_R=4, ACT=5,
        WRITE=6, WAIT_W=7, NEXT_TAP=8, NEXT_PIXEL=9, FINISH=10;
    reg [4:0] state;
    reg [31:0] route_data;
    wire [7:0] op=d[7:0];
    wire up=op==UP2;
`ifdef TN_POOL
    wire local_pool=op==15 || op==16;
`else
    wire local_pool=0;
`endif
`ifdef TN_ROUTE_REG
    // start precedes PIXEL. Keep opcode decoding out of the coordinate
    // comparisons driving patch_valid and the engine's state enable.
    reg dense, pool, col, step2;
    always @(posedge clk) if (start) begin
        dense<=op==14;
        pool<=op==MAX5 || local_pool;
        col<=op==COL3 || op==14;
        step2<=d[17];
    end
`else
    wire dense=op==14;
    wire pool=op==MAX5 || local_pool, col=op==COL3 || dense, step2=d[17];
`endif
    wire [8:0] hi=d[192+:9], wi=d[208+:9], ho=d[256+:9], wo=d[272+:9];
    wire [8:0] xi=d[226+:9], yo=d[242+:9], skip=d[386+:9];
    wire [20:0] dx={12'b0,xi}, dy={4'b0,pitch};
    reg [20:0] center, row_start, tap, tap_row, src, rhs, dst;
    reg [8:0] x,y,g;
`ifdef TN_P6
    localparam [4:0] ORIGIN=25;
    wire flex=d[12];
    wire sx2=flex ? d[376] : step2;
    reg [3:0] kx,ky,last_x,last_y;
    wire [20:0] tap_dx=flex && d[377] ? dx<<1 : dx;
    wire [20:0] tap_dy=flex && d[378] ? dy<<1 : dy;
`else
    wire flex=0, sx2=step2;
    wire [20:0] tap_dx=dx, tap_dy=dy;
    reg [2:0] kx,ky,last_x,last_y;
`endif
    reg [1:0] lane;
    wire second=op==CAT && g>=xi;
    wire last_tap=kx==last_x && ky==last_y;
    // PIXEL 先计算窗口起点，PREP 在每个 tap 对两个轴分别做边界检查。
    // D9 的 top、left 已经校验。MAX5 仍为 p2。先寄存上界，避免每拍
    // 将“尺寸 + 补边”的加法串到 patch_valid 和 tile 写使能上。
    reg [8:0] pad_x, pad_y, end_x, end_y;
    reg [20:0] origin_offset;
`ifdef TN_P6
    wire [8:0] left_pad={6'b0,d[306:304]}, top_pad={6'b0,d[290:288]};
`else
    wire [8:0] left_pad={7'b0,d[305:304]}, top_pad={7'b0,d[289:288]};
`endif
    always @(posedge clk) if (start) begin
        pad_x<=left_pad;
        pad_y<=top_pad;
        end_x<=wi+left_pad;
        end_y<=hi+top_pad;
`ifdef TN_P6
        last_x<=flex ? d[371:368] : local_pool ? d[387:384]-1'b1 : op==MAX5 ? 4'd4 : 4'd2;
        last_y<=flex ? d[375:372] : local_pool ? d[395:392]-1'b1 : op==MAX5 ? 4'd4 : 4'd2;
        origin_offset<=0;
    end else if (active && state==ORIGIN) begin
        origin_offset<=origin_offset+(kx!=0 ? dx : dy);
    end
    wire [8:0] sx=(sx2 ? x<<1 : x)+(flex && d[377] ? {4'b0,kx,1'b0} : {5'b0,kx});
    wire [8:0] sy=(step2 ? y<<1 : y)+(flex && d[378] ? {4'b0,ky,1'b0} : {5'b0,ky});
`else
        last_x<=local_pool ? d[386:384]-1'b1 : op==MAX5 ? 3'd4 : 3'd2;
        last_y<=local_pool ? d[394:392]-1'b1 : op==MAX5 ? 3'd4 : 3'd2;
        origin_offset<= (d[305] ? dx<<1 : d[304] ? dx : 21'd0) +
                        (d[289] ? dy<<1 : d[288] ? dy : 21'd0);
    end
    wire [8:0] sx=(step2 ? x<<1 : x)+{6'b0,kx};
    wire [8:0] sy=(step2 ? y<<1 : y)+{6'b0,ky};
`endif
    wire outside=sx<pad_x || sy<pad_y || sx>=end_x || sy>=end_y;
`ifdef TN_P2_TIMING
    // PREP 计算一次窗口边界，CHECK_TAP 只消费寄存后的结果。
    // 避免坐标加法、边界比较、填充值选择串到行缓冲 BSRAM 写端口。
    // 密集卷积无效 tap 在 CHECK_TAP 内仍可连续产生 xi 个补边字，
    // 无特殊窗口的逐点路由保持原有 PREP 至 READ 的节拍。
    localparam [4:0] CHECK_TAP=20;
    reg outside_q;
    wire border=(pool || col) && outside_q;
`else
    wire border=(pool || col) && outside;
`endif
    // 地址可暂时落在图像外。只有非 border 的 tap 才能进入 READ。
    wire [20:0] first_tap=center-origin_offset;
    wire [20:0] next_row=row_start+(step2 ? dy<<1 : dy);
`ifdef TN_LUT
    // D4 指向按无符号字节索引排列的 256 个 INT8 输出。每层只装表一次。
    // 表中已含输入、输出的尺度及零点。同步读后再按低两位选择字节，
    // 每次将结果移入 data 高位，四次移位后 OC4 的通道顺序不变。
    localparam [4:0] LUT_REQ=14, LUT_WAIT=15, LUT_INDEX=16;
`ifdef TN_LUT16
    // OC4 组号和组内字节号共同选表。单表模式始终选表 0，
    // 避免读到上一次多表模式中其余 15 个通道的残留值。
    localparam LUT_BITS=10;
`ifdef TN_STREAM_ROUTE
    reg [31:0] buffered;
    // During TAKE, index the first byte straight from the block RAM.
    // During ACT the synchronous RAM fetches the next byte's entry.
    // The current byte and its lane still select the previous response.
    wire [1:0] lut_lane=state==ACT ? lane+1'b1 : 2'd0;
    wire [5:0] lut_index=state==ACT ? route_data[15:10] : buffered[7:2];
    wire [9:0] lut_addr={d[388] ? {g[1:0],lut_lane} : 4'b0,lut_index};
`else
    wire [9:0] lut_addr={d[388] ? {g[1:0],lane} : 4'b0,route_data[7:2]};
`endif
    wire [9:0] lut_last=d[388] ? 10'd1023 : 10'd63;
`else
    localparam LUT_BITS=6;
    wire [5:0] lut_addr=route_data[7:2], lut_last=6'd63;
`endif
    reg [LUT_BITS-1:0] lut_word;
    reg [31:0] lut_mem[0:(1<<LUT_BITS)-1];
    reg [31:0] lut_q;
    always @(posedge clk) begin
        if (active && state==LUT_WAIT && ack) lut_mem[lut_word]<=rdata;
        lut_q<=lut_mem[lut_addr];
    end
`ifdef TN_P6
    wire [7:0] shared_act=silu(op==SILU ? route_data[7:0] : post_byte);
    wire [7:0] act_byte=op==18 ? lut_q[route_data[1:0]*8+:8] : shared_act;
`else
    wire [7:0] act_byte=op==18 ? lut_q[route_data[1:0]*8+:8] : silu(route_data[7:0]);
`endif
    wire lut_read=state==LUT_REQ;
`else
    wire [7:0] act_byte=silu(route_data[7:0]);
    wire lut_read=0;
`endif
`ifndef TN_P5
`ifdef TN_MUL
    // P5 将 MUL 移到 tn_post，与 ADD 共用量化器。
`define TN_ROUTE_MUL
`endif
`endif
`ifdef TN_ROUTE_MUL
    // D14 指定 RHS 寻址方式。逐元素连续前进，逐通道在每个像素回卷，
    // 标量重复使用同一个字的低字节。读回后再发射，避免覆盖左操作数。
    localparam [4:0] MUL_REQ=17, MUL_WAIT=18, MUL_RUN=19;
    wire mul_read=state==MUL_REQ;
    wire mul_done;
    wire [31:0] mul_out;
    tn_mul u_mul(.clk(clk),.rst_n(rst_n),.start(active && state==MUL_WAIT && ack),
        .lhs(route_data),.rhs(d[449] ? {4{rdata[7:0]}} : rdata),
        .zx(d[327:320]),.zr(d[343:336]),.zy(d[351:344]),
        .multiplier(d[414:384]),.shift(d[420:416]),.done(mul_done),.result(mul_out));
`else
    wire mul_read=0;
`endif
    wire route_wr=state==WRITE;
`ifdef TN_STREAM_ROUTE
    // A 512x32 buffer gives CONCAT an independent 256-word block per
    // source. The two offsets advance only when a word is consumed. A
    // short final block cannot wrap before its stream ends. Tensor slots
    // are aligned to a 256-word boundary by tn_geometry.
    localparam [4:0] PICK=21, FETCH=22, FILL=23, TAKE=24;
    reg stream;
    reg [12:0] page[0:1];
    reg [18:0] left[0:1];
    reg [7:0] cursor[0:1], offset;
    reg [1:0] valid;
    wire [18:0] pending=left[second];
    // Register the count before FETCH so the OC4 comparison does not
    // feed the DMA command mux and APB performance adder in one clock.
    reg [10:0] block_len;
    always @(posedge clk) if (state==PICK)
        block_len<=|pending[18:8] ? 11'd256 : {3'd0,pending[7:0]};
    reg [31:0] buffer_mem[0:511];
    always @(posedge clk) begin
        if (active && state==FILL && ack) buffer_mem[{second,offset}]<=rdata;
        buffered<=buffer_mem[{second,cursor[second]}];
    end
    always @(posedge clk) begin
        if (start) begin
            stream<=op==5 || op==CAT || op==18;
            page[0]<=d[42+:13]; page[1]<=d[74+:13];
            left[0]<=input_words; left[1]<=total_words-input_words;
            cursor[0]<=0; cursor[1]<=0; valid<=0;
        end else if (active) begin
            if (state==FETCH && ready) offset<=0;
            if (state==FILL && ack) begin
                offset<=offset+1'b1;
                if (offset==block_len[7:0]-1'b1) begin
                    valid[second]<=1;
                    page[second]<=page[second]+1'b1;
                    left[second]<=pending-19'd256;
                end
            end
            if (state==TAKE) begin
                cursor[second]<=cursor[second]+1'b1;
                if (&cursor[second]) valid[second]<=0;
            end
        end
    end
    wire [31:0] clipped;
    genvar b;
    for (b=0;b<4;b=b+1) begin: clip_lane
        wire signed [7:0] v=buffered[8*b+:8];
        wire signed [7:0] low=d[352+:8], high=d[360+:8];
        assign clipped[8*b+:8]=v<low ? low : v>high ? high : v;
    end
    assign read_count=state==FETCH ? block_len :
                      lut_read ? (d[388] ? 11'd1024 : 11'd64) : 11'd1;
    wire route_req=state==READ || state==WRITE || lut_read || mul_read || state==FETCH;
    wire [20:0] route_addr=state==FETCH ? {page[second],8'd0} : state==WRITE ? dst : src;
`else
    wire route_req=state==READ || state==WRITE || lut_read || mul_read;
    wire [20:0] route_addr=route_wr ? dst : src;
`endif
`ifdef TN_P2_SOFTMAX
    // Softmax 自有归约和除法状态机，与主路由互斥。启动时锁存选择位，
    // 保持到下一描述符，避免指令译码串到 SDRAM 的请求选择路径。
    reg use_softmax;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) use_softmax<=0;
        else if (start) use_softmax<=op==20;
    end
    wire sm_req, sm_wr, sm_done;
    wire [20:0] sm_addr;
    wire [31:0] sm_data;
    tn_softmax u_softmax(.clk(clk),.rst_n(rst_n),.start(start && op==20),
        .active(active && use_softmax),.d(d),.req(sm_req),.wr(sm_wr),
        .done(sm_done),.addr(sm_addr),.data(sm_data),
        .ready(ready),.ack(ack),.rdata(rdata));
    assign done=use_softmax ? sm_done : state==FINISH;
    assign req=use_softmax ? sm_req : route_req;
    assign wr=use_softmax ? sm_wr : route_wr;
    assign addr=use_softmax ? sm_addr : route_addr;
    assign data=use_softmax ? sm_data : route_data;
`else
    assign done=state==FINISH;
    assign req=route_req;
    assign wr=route_wr;
    assign addr=route_addr;
    assign data=route_data;
`endif
`ifdef TN_DENSE_ROWS
    // If a row does not fit the dense line buffer, fetch all three
    // adjacent taps of an interior window with one DMA descriptor.
    // Border pixels retain the single-tap path and local zero padding.
    reg three_taps;
    reg [10:0] triplet;
    always @(posedge clk) begin
        if (start) triplet<={2'd0,xi}+{1'b0,xi,1'b0};
        if (active && state==PREP)
            three_taps<=!flex && kx==0 && sx>=pad_x && sx+9'd2<end_x;
    end
    assign patch_count=three_taps ? triplet : {2'd0,xi};
`endif
    // DENSE3 consumes a word per response or local padding cycle.
`ifdef TN_P2_TIMING
    assign patch_pad=state==CHECK_TAP && outside_q;
`else
    assign patch_pad=state==PREP && border;
`endif
    assign patch_valid=patch_pad || (state==WAIT_R && ack);

    // Exact round(SiLU(q/16)*16) for every signed byte. The correction
    // round(|q|/(1+exp(|q|/16))) takes only five distinct values.
    function automatic [7:0] silu(input [7:0] q);
        reg [7:0] a, correction;
        begin
            a=q[7] ? -q : q;
            if (a<2 || a>=82) correction=0;
            else if (a<4 || a>=59) correction=1;
            else if (a<7 || a>=46) correction=2;
            else if (a<11 || a>=36) correction=3;
            else correction=4;
            silu=(q[7] ? 8'd0 : q)-correction;
        end
    endfunction
`ifdef TN_FUSE_SILU
`ifdef TN_P6
    assign post_act=shared_act;
`else
    assign post_act=silu(post_byte);
`endif
`endif
`ifdef TN_POOL
    localparam [4:0] AVG_BEGIN=11, AVG_DIV=12, AVG_STORE=13;
    reg [2:0] bit_no;
    wire [7:0] avg_byte;
    tn_pool_mean u_mean(.clk(clk), .clear(state==PIXEL), .add(state==WAIT_R && ack),
        .begin_lane(state==AVG_BEGIN), .advance(state==AVG_DIV), .word_in(rdata),
        .lane(lane), .value(avg_byte));
    wire [4:0] pool_finish=op==16 ? AVG_BEGIN : WRITE;
`else
    wire [4:0] pool_finish=WRITE;
`endif
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) state<=IDLE;
        else if (start) begin
                x<=0; y<=0; g<=0;
                center<=d[34+:21]; row_start<=d[34+:21];
                rhs<=d[66+:21]; dst<=d[98+:21];
`ifdef TN_P2_SOFTMAX
                if (op==20) state<=IDLE;
                else
`endif
`ifdef TN_LUT
                begin
                    src<=d[130+:21]; lut_word<=0;
`ifdef TN_STREAM_ROUTE
                    state<=op==18 ? LUT_REQ : (op==5 || op==CAT) ? PICK : PIXEL;
`else
`ifdef TN_P6
                    // Count padding once, outside the pixel loop. Offset
                    // accumulation uses a single adder, no extra multiplier.
                    kx<={1'b0,left_pad[2:0]}; ky<={1'b0,top_pad[2:0]};
                    state<=op==18 ? LUT_REQ : PIXEL;
                    if ((op==14 || op==COL3 || op==MAX5 || local_pool) &&
                        (left_pad!=0 || top_pad!=0)) state<=ORIGIN;
`else
                    state<=op==18 ? LUT_REQ : PIXEL;
`endif
`endif
                end
`else
                state<=PIXEL;
`endif
        end else if (active && dense && patch_valid) begin
            if (g+1'b1==xi) begin
                g<=0;
`ifdef TN_DENSE_ROWS
                if (state==WAIT_R && three_taps && kx!=2) kx<=kx+1'b1;
                else
`endif
                state<=last_tap ? NEXT_PIXEL : NEXT_TAP;
            end else g<=g+1'b1;
        end else if (active) case(state)
`ifdef TN_STREAM_ROUTE
            PICK: state<=valid[second] ? TAKE : FETCH;
            FETCH: if (ready) state<=FILL;
            FILL: if (ack && offset==block_len[7:0]-1'b1) state<=PICK;
            TAKE: begin
                route_data<=op==5 ? clipped : buffered;
                lane<=0;
                state<=op==18 ? ACT : WRITE;
            end
`endif
`ifdef TN_P6
            ORIGIN: begin
                if (kx!=0) kx<=kx-1'b1;
                else ky<=ky-1'b1;
                if ((kx==1 && ky==0) || (kx==0 && ky==1)) state<=PIXEL;
            end
`endif
            PIXEL: begin
                kx<=0; ky<=0; tap<=first_tap; tap_row<=first_tap;
                route_data<=32'h80808080; lane<=0; state<=PREP;
            end
`ifdef TN_P2_TIMING
            PREP, CHECK_TAP: begin
                if (state==PREP && (pool || col)) begin
                    outside_q<=outside;
                    state<=CHECK_TAP;
                end else
`else
            PREP: begin
`endif
                if (border) begin
                    // Pool ignores padding. The unfolded patch stores real zero.
                    if (col) route_data<={4{d[320+:8]}};
                    state<=pool ? (last_tap ? pool_finish : NEXT_TAP) : WRITE;
                end else begin
                    if (second) src<=rhs;
                    else if (pool || col) src<=tap+{12'b0,g};
                    else src<=center+{12'b0,g}+(op==SLICE ? {12'b0,skip} : 21'd0);
                    state<=READ;
                end
            end
            READ: if (ready) state<=WAIT_R;
            WAIT_R: if (ack) begin
                if (pool) begin
                    for (i=0;i<4;i=i+1)
                        if ($signed(rdata[8*i+:8])>$signed(route_data[8*i+:8]))
                            route_data[8*i+:8]<=rdata[8*i+:8];
                    state<=last_tap ? pool_finish : NEXT_TAP;
                end else begin
                    route_data<=rdata; lane<=0;
`ifdef TN_ROUTE_MUL
                    if (op==19) begin src<=rhs; state<=MUL_REQ; end
                    else
`endif
`ifdef TN_LUT
                    if (op==18) state<=LUT_INDEX;
                    else
`endif
                    state<=op==SILU ? ACT : WRITE;
                end
            end
`ifdef TN_POOL
            AVG_BEGIN: begin bit_no<=0; state<=AVG_DIV; end
            AVG_DIV: begin
                bit_no<=bit_no+1'b1;
                if (bit_no==7) state<=AVG_STORE;
            end
            AVG_STORE: begin
                route_data<={avg_byte,route_data[31:8]};
                lane<=lane+1'b1;
                state<=lane==3 ? WRITE : AVG_BEGIN;
            end
`endif
`ifdef TN_LUT
            LUT_REQ: if (ready) state<=LUT_WAIT;
            LUT_WAIT: if (ack) begin
                lut_word<=lut_word+1'b1;
`ifdef TN_STREAM_ROUTE
                if (lut_word==lut_last) state<=PICK;
`else
                src<=src+1'b1;
                state<=lut_word==lut_last ? PIXEL : LUT_REQ;
`endif
            end
            LUT_INDEX: state<=ACT;
`endif
            ACT: begin
                route_data<={act_byte,route_data[31:8]}; lane<=lane+1'b1;
                if (lane==3) state<=WRITE;
`ifdef TN_LUT
`ifndef TN_STREAM_ROUTE
                else if (op==18) state<=LUT_INDEX;
`endif
`endif
            end
`ifdef TN_ROUTE_MUL
            MUL_REQ: if (ready) state<=MUL_WAIT;
            MUL_WAIT: if (ack) state<=MUL_RUN;
            MUL_RUN: if (mul_done) begin route_data<=mul_out; state<=WRITE; end
`endif
            WRITE: if (ready) begin
`ifdef TN_STREAM_ROUTE
                if (stream) begin
                    // Posted writes consume the current word on acceptance.
                    // Unary ops already have the next word on the RAM port.
                    // At page boundaries PICK separates FETCH from posted ack.
                    dst<=dst+1'b1;
                    state<=op!=CAT && valid[0] ? TAKE : PICK;
                    if (g+1'b1!=yo) g<=g+1'b1;
                    else begin
                        g<=0;
                        if (x+1'b1!=wo) x<=x+1'b1;
                        else begin
                            x<=0; y<=y+1'b1;
                            if (y+1'b1==ho) state<=FINISH;
                        end
                    end
                end else
`endif
                state<=WAIT_W;
            end
            WAIT_W: if (ack) begin
                dst<=dst+1'b1;
                if (second) rhs<=rhs+1'b1;
`ifdef TN_ROUTE_MUL
                if (op==19 && !d[449])
                    rhs<=d[448] && g+1'b1==yo ? d[66+:21] : rhs+1'b1;
`undef TN_ROUTE_MUL
`endif
                // Im2col layout is [dy,dx,C]. Pool reduces taps per OC4.
                if (g+1'b1<(col ? xi : yo)) begin
                    g<=g+1'b1; state<=pool ? PIXEL : PREP;
                end else begin
                    g<=0; state<=col && !last_tap ? NEXT_TAP : NEXT_PIXEL;
                end
            end
            NEXT_TAP: begin
                if (kx==last_x) begin
                    kx<=0; ky<=ky+1'b1; tap_row<=tap_row+tap_dy; tap<=tap_row+tap_dy;
                end else begin
                    kx<=kx+1'b1; tap<=tap+tap_dx;
                end
                state<=PREP;
            end
            // 最近邻上采样重复行和列，其余操作按 stride 推进中心地址。
            NEXT_PIXEL: begin
                state<=PIXEL;
                if (x+1'b1<wo) begin
                    x<=x+1'b1;
                    if (!up || x[0]) center<=center+(sx2 ? dx<<1 : dx);
                end else begin
                    x<=0; y<=y+1'b1;
                    if (up && !y[0]) center<=row_start;
                    else begin center<=next_row; row_start<=next_row; end
                    if (y+1'b1==ho) state<=FINISH;
                end
            end
            default: state<=IDLE;
        endcase
    end
endmodule
