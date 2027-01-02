// NHWC4 特征图路由与窗口遍历。start 初始化本层，active 允许推进。
// UP2、CONCAT、SLICE、MAX5、COL3、SiLU 和局部池化共享 OC4 字写回。
// 局部池化在窗口准备阶段判断边界，WAIT_R 仅归约有效 tap。LUT 在首像素前
// 预取常量表。MUL 走 tn_post，与 ADD、EW 共用量化通路。
// DENSE3 借用同一遍历器，只在 XWAIT 向 tn_operand_cache 喂数；MAC 计算
// 和写回时本模块暂停，x/y、tap 和通道组计数器保持在下一次取数的位置。
module tn_route (
    input wire clk, rst_n, start, active,
    input wire fused_lut,
    output wire load_lut,
    output wire patch_valid, patch_pad,
    input wire [7:0] post_byte,
    output wire [7:0] post_act,
    output wire [10:0] patch_count,
    input wire [511:0] d,
    input wire [16:0] pitch,
    output wire done, req, wr, move_fault,
    output wire [20:0] addr,
    output wire [31:0] data,
    input wire ready, ack,
    input wire [31:0] rdata,
    output wire table_we,
    output wire [9:0] table_addr,
    input wire [31:0] lut_q
);
    localparam UP2=8, CAT=9, SLICE=10, MAX5=11, COL3=12, SILU=13;
    localparam [4:0] IDLE=0, PIXEL=1, PREP=2, READ=3, WAIT_R=4, ACT=5,
        WRITE=6, WAIT_W=7, NEXT_TAP=8, NEXT_PIXEL=9, FINISH=10;
    reg [4:0] state;
    reg [31:0] route_data;
    wire [7:0] op=d[7:0];
    wire up=op==UP2;
    wire local_pool=op==15 || op==16;
    // start precedes PIXEL. Keep opcode decoding out of the coordinate
    // comparisons driving patch_valid and the engine's state enable.
    reg dense, pool, col, step2;
    always @(posedge clk) if (start) begin
        dense<=op==14;
        pool<=op==MAX5 || local_pool;
        col<=op==COL3 || op==14;
        step2<=d[17];
    end
    wire [8:0] hi=d[192+:9], wi=d[208+:9], ho=d[256+:9], wo=d[272+:9];
    wire [8:0] xi=d[226+:9], yo=d[242+:9], skip=d[386+:9];
    wire [20:0] dx={12'b0,xi}, dy={4'b0,pitch};
    reg [20:0] center, row_start, tap, tap_row, src, rhs, dst;
    reg [8:0] x,y,g;
    localparam [4:0] ORIGIN=25;
    wire flex=d[12];
    wire sx2=flex ? d[376] : step2;
    reg [3:0] kx,ky,last_x,last_y;
    wire [20:0] tap_dx=flex && d[377] ? dx<<1 : dx;
    wire [20:0] tap_dy=flex && d[378] ? dy<<1 : dy;
    reg [1:0] lane;
    wire second=op==CAT && g>=xi;
    wire last_tap=kx==last_x && ky==last_y;
    // PIXEL 先计算窗口起点，PREP 在每个 tap 对两个轴分别做边界检查。
    // D9 的 top、left 已经校验。MAX5 的补边为 2。先寄存上界，避免每拍
    // 将“尺寸 + 补边”的加法串到 patch_valid 和 tile 写使能上。
    reg [8:0] pad_x, pad_y, end_x, end_y;
    reg [20:0] origin_offset;
    wire [8:0] left_pad={6'b0,d[306:304]}, top_pad={6'b0,d[290:288]};
    always @(posedge clk) if (start) begin
        pad_x<=left_pad;
        pad_y<=top_pad;
        end_x<=wi+left_pad;
        end_y<=hi+top_pad;
        last_x<=flex ? d[371:368] : local_pool ? d[387:384]-1'b1 : op==MAX5 ? 4'd4 : 4'd2;
        last_y<=flex ? d[375:372] : local_pool ? d[395:392]-1'b1 : op==MAX5 ? 4'd4 : 4'd2;
        origin_offset<=0;
    end else if (active && state==ORIGIN) begin
        origin_offset<=origin_offset+(kx!=0 ? dx : dy);
    end
    wire [8:0] sx=(sx2 ? x<<1 : x)+(flex && d[377] ? {4'b0,kx,1'b0} : {5'b0,kx});
    wire [8:0] sy=(step2 ? y<<1 : y)+(flex && d[378] ? {4'b0,ky,1'b0} : {5'b0,ky});
    wire outside=sx<pad_x || sy<pad_y || sx>=end_x || sy>=end_y;
    // PREP 计算一次窗口边界，CHECK_TAP 只消费寄存后的结果。
    // 避免坐标加法、边界比较、填充值选择串到行缓冲 BSRAM 写端口。
    // 密集卷积无效 tap 在 CHECK_TAP 内仍可连续产生 xi 个补边字，
    // 无特殊窗口的逐点路由保持原有 PREP 至 READ 的节拍。
    localparam [4:0] CHECK_TAP=20;
    reg outside_q;
    wire border=(pool || col) && outside_q;
    // 地址可暂时落在图像外。只有非 border 的 tap 才能进入 READ。
    wire [20:0] first_tap=center-origin_offset;
    wire [20:0] next_row=row_start+(step2 ? dy<<1 : dy);
    // D4 指向按无符号字节索引排列的 256 个 INT8 输出。每层只装表一次。
    // 表中已含输入、输出的尺度及零点。同步读后再按低两位选择字节，
    // 每次将结果移入 data 高位，四次移位后 OC4 的通道顺序不变。
    localparam [4:0] LUT_REQ=14, LUT_WAIT=15, LUT_INDEX=16;
    // OC4 组号和组内字节号共同选表。单表模式始终选表 0，
    // 避免读到上一次多表模式中其余 15 个通道的残留值。
    localparam LUT_BITS=10;
    wire [9:0] lut_addr={d[388] ? {g[1:0],lane} : 4'b0,route_data[7:2]};
    wire [9:0] lut_last=d[388] && !fused_lut ? 10'd1023 : 10'd63;
    reg [LUT_BITS-1:0] lut_word;
    // LUT and Softmax borrow the even weight bank while the MAC is idle.
    // Each loads its own table before the first lookup.
    wire sm_table_we;
    wire [7:0] sm_table_addr;
    assign table_we=op==20 ? sm_table_we : op==18 && active && state==LUT_WAIT && ack;
    assign load_lut=fused_lut && active && state==LUT_WAIT && ack;
    assign table_addr=op==20 ? {2'b0,sm_table_addr} : state==LUT_WAIT ? lut_word : lut_addr;
    wire [7:0] shared_act=silu(op==SILU ? route_data[7:0] : post_byte);
    wire [7:0] act_byte=op==18 ? lut_q[route_data[1:0]*8+:8] : shared_act;
    wire lut_read=state==LUT_REQ;
    wire route_wr=state==WRITE;
    wire route_req=state==READ || state==WRITE || lut_read;
    wire [20:0] route_addr=route_wr ? dst : src;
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
    tn_softmax u_softmax(.move_fault(move_fault),.clk(clk),.rst_n(rst_n),.start(start && op==20),
        .table_we(sm_table_we),.table_addr(sm_table_addr),.table_q(lut_q),
        .active(active && use_softmax),.d(d),.req(sm_req),.wr(sm_wr),
        .done(sm_done),.addr(sm_addr),.data(sm_data),
        .ready(ready),.ack(ack),.rdata(rdata));
    assign done=use_softmax ? sm_done : state==FINISH;
    assign req=use_softmax ? sm_req : route_req;
    assign wr=use_softmax ? sm_wr : route_wr;
    assign addr=use_softmax ? sm_addr : route_addr;
    assign data=use_softmax ? sm_data : route_data;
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
    // DENSE3 consumes a word per response or local padding cycle.
    assign patch_pad=state==CHECK_TAP && outside_q;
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
    assign post_act=shared_act;
    localparam [4:0] AVG_BEGIN=11, AVG_DIV=12, AVG_STORE=13;
    reg [2:0] bit_no;
    wire [7:0] avg_byte;
    tn_pool_mean u_mean(.clk(clk), .clear(state==PIXEL), .add(state==WAIT_R && ack),
        .begin_lane(state==AVG_BEGIN), .advance(state==AVG_DIV), .word_in(rdata),
        .lane(lane), .value(avg_byte));
    wire [4:0] pool_finish=op==16 ? AVG_BEGIN : WRITE;
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) state<=IDLE;
        else if (start) begin
                x<=0; y<=0; g<=0;
                center<=d[34+:21]; row_start<=d[34+:21];
                rhs<=d[66+:21]; dst<=d[98+:21];
                if (op==20) state<=IDLE;
                else
                begin
                    src<=fused_lut ? d[66+:21] : d[130+:21]; lut_word<=0;
                    // Count padding once, outside the pixel loop. Offset
                    // accumulation uses a single adder, no extra multiplier.
                    kx<={1'b0,left_pad[2:0]}; ky<={1'b0,top_pad[2:0]};
                    state<=op==18 || fused_lut ? LUT_REQ : PIXEL;
                    if ((op==14 || op==COL3 || op==MAX5 || local_pool) &&
                        (left_pad!=0 || top_pad!=0)) state<=ORIGIN;
                end
        end else if (active && dense && patch_valid) begin
            if (g+1'b1==xi) begin
                g<=0;
                if (state==WAIT_R && three_taps && kx!=2) kx<=kx+1'b1;
                else
                state<=last_tap ? NEXT_PIXEL : NEXT_TAP;
            end else g<=g+1'b1;
        end else if (active) case(state)
            ORIGIN: begin
                if (kx!=0) kx<=kx-1'b1;
                else ky<=ky-1'b1;
                if ((kx==1 && ky==0) || (kx==0 && ky==1)) state<=PIXEL;
            end
            PIXEL: begin
                kx<=0; ky<=0; tap<=first_tap; tap_row<=first_tap;
                route_data<=32'h80808080; lane<=0; state<=PREP;
            end
            PREP, CHECK_TAP: begin
                if (state==PREP && (pool || col)) begin
                    outside_q<=outside;
                    state<=CHECK_TAP;
                end else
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
                    if (op==18) state<=LUT_INDEX;
                    else
                    state<=op==SILU ? ACT : WRITE;
                end
            end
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
            LUT_REQ: if (ready) state<=LUT_WAIT;
            LUT_WAIT: if (ack) begin
                lut_word<=lut_word+1'b1;
                src<=src+1'b1;
                state<=lut_word==lut_last ? (fused_lut ? FINISH : PIXEL) : LUT_REQ;
            end
            LUT_INDEX: state<=ACT;
            ACT: begin
                route_data<={act_byte,route_data[31:8]}; lane<=lane+1'b1;
                if (lane==3) state<=WRITE;
                else if (op==18) state<=LUT_INDEX;
            end
            WRITE: if (ready) begin
                state<=WAIT_W;
            end
            WAIT_W: if (ack) begin
                dst<=dst+1'b1;
                if (second) rhs<=rhs+1'b1;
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
