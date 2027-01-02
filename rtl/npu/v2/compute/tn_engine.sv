// TinyNPU 单描述符调度器。go 为电平，直到 finished/failed 才撤销。
// 模块只管理取数、循环次序、流水线节拍与 DMA 仲裁。状态编号供仿真探针使用。
// ready 表示请求被接受，ack 每次表示一个 32 位字已完成，读突发可有多个 ack。
// 一个请求的最后一字完成前不能换主机。所有 *_addr 和指针均为 SDRAM 字偏移。
module tn_engine (
    input wire clk, rst_n, go,
    input wire [511:0] d,
    output wire finished, failed,
    output reg req, write_en,
    output reg [20:0] word_addr,
    output reg [10:0] read_count, output reg [9:0] read_stride,
    output reg [31:0] wdata,
    input wire drained,
    output wire [18:0] vector_words,
    input wire read_ack,
    input wire read_ready, write_ready,
    input wire ready, ack,
    input wire [31:0] rdata
);
    localparam CONV=1, PW=2, DW=3, ADD=4, RELU=5, GAP=6, FC=7;
    localparam [5:0] IDLE=0, INIT=1, PITCH=2, XSIZE=3, OSIZE=4, WSIZE=5,
        YSIZE=6, LAUNCH=7, TILE=8, XREQ=9, XWAIT=10, GROUP=11,
        WREQ=12, WWAIT=13, QREQ=14, QWAIT=15, ZERO=16, DOT=17,
        PIPE1=18, PIPE2=19, POST=20, DRAIN=21, YREQ=23,
        YWAIT=24, ADV=25, PATCH=26, PATCH_WAIT=27, PATCH_STEP=28,
        VREQ=29, VWAIT=30, RREQ=31, RWAIT=32, JOIN=33, JOIN_WAIT=34,
        GINIT=35, GREQ=36, GWAIT=37, DIV_INIT=38, DIVIDE=39, DIV_END=40,
        DONE=41, ERROR=42, PRIME=43, DIV_STORE=44, PAD=45, CHECK_SIZE=46;
    reg [5:0] state;
    wire retire=drained;
    assign finished=state==DONE && retire;
    assign failed=state==ERROR && retire;
    wire [7:0] op=d[7:0];

    // 1. 静态字段在整个 EXEC 期间不变。D1..D5 是字节地址，去掉低两位。
    wire residual=d[9], step2=d[17];
    localparam [5:0] KAREA=57, KDOT=58;
    wire flex=d[12];
    wire sx2=flex ? d[376] : step2;
    wire tall=flex && d[378] && d[374];
    wire dw5=op==17;
    wire depthwise=op==DW || dw5;
    wire spatial=op==CONV || depthwise;
    wire binary_op=op==19 || op==22;
    wire one_scale=op==19 || (op==22 && d[290:288]>=2);
    // The memory DMA generates the two input address streams for vectors.
    wire vector=(op==ADD || op==RELU || binary_op);
    wire [20:0] xb=d[34+:21], rb=d[66+:21], yb=d[98+:21];
    wire [20:0] wb=d[130+:21], qb=d[162+:21];
    wire [15:0] hi=d[192+:16], wi=d[208+:16], ho=d[256+:16], wo=d[272+:16];
    wire signed [7:0] zx=d[320+:8], zy=d[344+:8];
    wire [7:0] step=step2 ? 2 : 1;
    // 行缓存物理布局固定为四边各加一格。D9 的 top/left 为 0 时，
    // 将第一个窗口在该轴前移一格，跳过首格。不改变 DMA 行距和像素次序。
    // 1, 3 or 7 guard pixels cover both sides of each explicit window.
    // These radii are masks: radius - leading_pad = radius & ~leading_pad.
    wire [1:0] pads_hi=d[290:289] | d[298:297] | d[306:305] | d[314:313];
    wire [2:0] guard_width={flex && pads_hi[1],flex && |pads_hi,1'b1};
    wire [7:0] first_x=dw5 ? {7'b0,!d[305]} : {5'b0,guard_width & ~d[306:304]};
    wire [7:0] first_y=dw5 ? {7'b0,!d[289]} : {5'b0,guard_width & ~d[290:288]};
    wire [7:0] slack={5'b0,guard_width[2:1],dw5};
    wire [7:0] last_col=wi[7:0]+{slack[6:0],1'b1};
    wire [3:0] last_x=flex ? (d[377] ? {d[370:368],1'b0} : {1'b0,d[370:368]}) : dw5 ? 4'd4 : 4'd2;
    wire [3:0] last_y=flex ? (d[378] ? {d[374:372],1'b0} : {1'b0,d[374:372]}) : dw5 ? 4'd4 : 4'd2;
    wire [7:0] last_data_col=wi[7:0]+slack;
    wire [7:0] last_data_line=hi[7:0]+slack;
    wire [15:0] ipix, opix;
    wire [16:0] pitch_words;
    // 几何计算先完成，再锁存执行阶段不变的尺寸。DMA 和循环终止判断
    // 均使用这些寄存器，减少描述符译码到状态机的高扇出组合路径。
    wire [9:0] xi_calc,yo_calc,tile_words_calc;
    wire [10:0] klen_calc;
    reg [9:0] xi,yo,tile_words;
    reg [10:0] tile_offset_limit;
    // A complete 3x3 OC4 fits two 1024-word banks through aligned Cin=224.
    // Keep all patches in X RAM while walking the output groups.
    wire share_patch=!flex && d[7:0]==14 && d[224+:16]>140 && d[224+:16]<=224;
    wire [11:0] patch_k={1'b0,d[224+:11]}+{d[224+:9],3'b0};
    reg [9:0] block_words;
    always @(posedge clk) if (state==YSIZE)
        block_words<=share_patch ? patch_k[11:2] : tile_words_calc;
    reg [11:0] klen;
    always @(posedge clk) if (state==LAUNCH) begin
        xi<=xi_calc; yo<=yo_calc;
        tile_words<=block_words;
        klen<=share_patch ? patch_k : {1'b0,klen_calc};
        // Compare before advancing to the next four-pixel stripe.
        tile_offset_limit<=11'd1024-{block_words,1'b0};
    end
    wire [18:0] output_words;
    reg [18:0] vleft;
    wire [18:0] input_words;
    // Up to sixteen OC4 partial sums in distributed RAM. The shared
    // remaining counter tracks words on this path and pixels otherwise.
    reg packed_gap;
    always @(posedge clk) if (state==LAUNCH)
        packed_gap<=(xi_calc<=16) && input_words[18:16]==0;
    wire rejected;
    // D15[5] selects Q16 accumulation on ADD only. Keep every other
    // reserved bit visible to the shared descriptor validator.
    wire add_mode=residual || op==ADD || (op==22 && d[290:288]==0);
    // Dynamic PW consumes an OC4 matrix produced by an earlier launch.
    // Present a 64 KiB window at the end of constant bank 0 to the existing
    // bounds multiplier. DMA always uses the real SCRATCH pointer in D4.
    wire dynamic_pw=op==PW && d[511:480]==32'h4d4d;
    // The descriptor is stable from go through retirement. Predecode before
    // geometry starts so the wide bias is never treated as a tensor stride.
    reg row_softmax, wide_dot;
    always @(posedge clk) begin
        wide_dot<=op==20 && d[511:480]==32'h5359;
        row_softmax<=op==20 && (d[511:480]==32'h534d ||
            (d[511:484]==28'h535 && d[480] && !d[483]) || d[511:480]==32'h5359);
    end
    wire [20:0] checked_wb=dynamic_pw ? 21'he0000 : wb;
    // The LUT validator already checks the row tensor spans, channels,
    // alignment and table pointers. Row Softmax has a larger 1 KiB table.
    wire [7:0] checked_op=row_softmax ? 8'd18 : op;
    wire [511:0] geometry_d={d[511:486],d[485] && !add_mode,d[484:416],
        wide_dot ? 32'd0 : d[415:384],d[383:151],checked_wb,d[129:8],checked_op};
    reg extension_error;
    always @(posedge clk) begin
        extension_error<=
            (dynamic_pw && (|d[12:8] || wb<21'h1d8000 || |wb[13:0] ||
                            wb[20:14]==xb[20:14] || wb[20:14]==yb[20:14])) ||
            (row_softmax && (hi!=1 || zy!=0 || wb>21'he3f00 || |d[12:8])) ||
            (row_softmax && !wide_dot && (|d[415:384] || (d[487:480]!=8'h57 &&
                (|d[479:416] || (d[487:484]==4'h5 && d[239:224]>400))))) ||
            (wide_dot && (xb!=21'he4000 || yb!=21'h134000 || wb>21'he3000 ||
                d[239:224]!=4 || |d[351:320] || |d[95:90] || ~|d[75:64] ||
                d[81:76]>47 || d[87:82]>47));
    end
    tn_geometry u_geometry(
        .calc_kernel(state==KAREA), .calc_dot(state==KDOT), .calc_init(state==INIT),
        .clk(clk), .d(geometry_d), .calc_pitch(state==PITCH), .calc_xsize(state==XSIZE),
        .calc_opix(state==OSIZE), .calc_wsize(state==WSIZE), .calc_ysize(state==YSIZE),
        .ipix(ipix), .opix(opix), .pitch_words(pitch_words),
        .xi(xi_calc), .yo(yo_calc), .tile_words(tile_words_calc), .klen(klen_calc),
        .input_words(input_words),
        .output_words(output_words), .rejected(rejected));

    // 2. 路由算子拥有独立 DMA 时隙。DENSE3 只借用路由器生成窗口，
    // 在 XWAIT 向操作数缓存送数据，避免将展开后的卷积矩阵写回 SDRAM。
    localparam [5:0] ROUTE_START=48, ROUTE_WAIT=49;
    wire dense=op==14;
    wire route=op>=8 && !dense && !dw5 && !binary_op;
    wire route_req,route_wr,route_done;
    wire move_fault;
    reg route_finished;
    always @(posedge clk)
        route_finished<=state==ROUTE_WAIT && route_done;
    wire patch_valid,patch_pad,route_valid,route_pad;
    reg cached_patch;
    wire row_req,row_valid,row_pad;
    wire [10:0] patch_count;
    wire [20:0] row_addr;
    wire [31:0] row_data;
    wire [7:0] post_act, packed_byte;
    wire [9:0] table_addr;
    wire load_lut;
    reg fused_lut;
    always @(posedge clk) if (state==LAUNCH)
        fused_lut<=(op==PW || op==DW) && d[10] && !d[9] && !d[11] &&
                   d[511:480]==32'h004c5554;
    reg [1:0] lut_lane;
    always @(posedge clk) lut_lane<=packed_byte[1:0];
    always @(posedge clk) if (state==LAUNCH)
        cached_patch<=dense && !flex && pitch_words<=17'd128;
    tn_dense_rows u_dense_rows(
        .lookup(fused_lut), .load_lut(load_lut),
        .lut_word(table_addr[5:0]), .lut_index(packed_byte[7:2]),
        .clk(clk), .start(state==ROUTE_START && cached_patch),
        .active(state==XWAIT && cached_patch), .ready(read_ready), .read_ack(read_ack),
        .d(d), .pitch(pitch_words[7:0]), .rdata(rdata), .req(row_req), .addr(row_addr),
        .valid(row_valid), .pad(row_pad), .data(row_data));
    assign patch_valid=cached_patch ? row_valid : route_valid;
    assign patch_pad=cached_patch ? row_pad && row_valid : route_pad;
    wire [20:0] route_addr;
    wire [31:0] route_data;
    // Share the scalar route for pools and nearest-neighbour upsampling
    // to leave placement space for the two wide lanes on the 20K.
    reg window;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) window<=0;
        else if (state==LAUNCH)
            window<=op==21;
    end
    wire table_we;
    wire [31:0] wreg;
    tn_route u_route(.clk(clk),.rst_n(rst_n),.start(state==ROUTE_START && !window && !cached_patch),
        .fused_lut(fused_lut), .load_lut(load_lut),
        .table_we(table_we), .table_addr(table_addr), .lut_q(wreg),
        .active((state==ROUTE_WAIT && !window) || (dense && !cached_patch && state==XWAIT)),
        .patch_valid(route_valid),.patch_pad(route_pad),
        .patch_count(patch_count),
        .post_byte(packed_byte),.post_act(post_act),
        .d(d),.pitch(pitch_words),.move_fault(move_fault),.done(route_done),.req(route_req),
        .wr(route_wr),.addr(route_addr),.data(route_data),
        .ready(route_wr ? write_ready : read_ready),
        .ack(ack),.rdata(rdata));

    // 3. 循环变量。og 是输出四通道组，row 是并行的四个像素中的一个，
    // chunk 为当前行/块剩余像素数，k 为点积内积序号，qi 为参数字序号。
    reg [20:0] xp,yp,wp,qp,ybase;
    reg [9:0] og;
    reg [15:0] remaining;
    // Skip interleaved channels at the end of each PW pixel. DW can use
    // the existing strided SDRAM reader directly, including long rows.
    wire [9:0] xstride=d[11] ? {1'b0,d[394:386]} : xi;
    wire pw_skip=d[11] && op==PW && xstride!=xi;
    reg [9:0] pw_step;
    always @(posedge clk) if (state==LAUNCH)
        pw_step<={1'b0,d[394:386]}-xi_calc+10'd1;
    assign vector_words=vleft;
    reg [12:0] loaded, chunk;
    reg [10:0] offset, inner;
    reg [11:0] k;
    reg [10:0] gap_left;
    // Long reductions continue at a 1024-word boundary. Group indexing
    // spans requests even when the number of groups does not divide 1024.
    wire [10:0] gap_len=|remaining[15:11] ? 11'd1024 : remaining[10:0];
    reg [1:0] row, rgb;
    wire merge_x=row==0 && remaining>=4 && !pw_skip;
    // Eight four-pixel stripes fit in the second half of each X bank
    // for fewer than 256 channels. Never cross a PW view gap or a tile boundary.
    wire burst32=merge_x && op==PW && remaining>=32 && xi<64 && offset<512;
    reg [4:0] merged_left;
    always @(posedge clk) begin
        if (state==XREQ && ready) merged_left<=burst32 ? 31 : merge_x ? 3 : 0;
        else if (state==XWAIT && ack && inner+1'b1=={1'b0,tile_words})
            merged_left<=merged_left-1'b1;
    end
    reg [3:0] qi, issue_no;
    reg bad_q;
    wire q_error = ((qi==1 || qi==4 || qi==7 || qi==10) && rdata[31]) ||
                   ((qi==2 || qi==5 || qi==8 || qi==11) && |rdata[31:6]);
    wire [10:0] next_offset=offset+{1'b0,tile_words};
    wire tile_full=offset>tile_offset_limit;
    // A 4x256, 8x128 or 16x64 ring normally fits in each X bank.
    // Larger receptive fields split the ring over two pairs of banks,
    // delivering two pixels at a time with identical external reads.
    reg half_rows, wide_line, narrow_tall;
    always @(posedge clk) if (state==LAUNCH) begin
        wide_line<=last_col[7];
        narrow_tall<=tall && !last_col[6];
        half_rows<=depthwise && ((last_col[7] && |last_y[3:2]) || (tall && last_col[6]));
    end
    wire [1:0] last_row=half_rows ? {1'b0,chunk>1} : chunk>=4 ? 2'd3 : chunk[1:0]-1'b1;
    wire [20:0] ystep=d[11] ? {12'b0,d[426:418]} : {11'b0,yo};
    // Residual tensors occupy whole slots. Their low 14 word address
    // bits match Y, including at the last row of a partial tile.
    wire [20:0] rptr={yp[20:14]+(rb[20:14]-yb[20:14]),yp[13:0]};
    wire [20:0] next_rptr=rptr+{11'd0,yo};
    // POST can overlap the first skip read. In JOIN the last lane
    // consumes rhs_word at issue 7, before its replacement can arrive.
    wire skip_issue=residual && ((state==POST && issue_no==0) ||
                    (state==JOIN && issue_no==7 && row!=last_row));
    reg skip_sent,skip_arrived;
    always @(posedge clk) begin
        if (skip_issue) begin
            skip_sent<=read_ready;
            skip_arrived<=0;
        end else if (read_ack) skip_arrived<=1;
    end
    wire [5:0] skip_state=!skip_sent ? RREQ : (skip_arrived || read_ack) ? JOIN : RWAIT;
    wire load_rhs=residual ? read_ack && (state==POST || state==DRAIN || state==JOIN_WAIT ||
                  state==YREQ || state==RWAIT) : (state==RWAIT && ack);
    wire [20:0] og_ext={11'b0,og};

    // 大通道普通卷积：OC4 外循环 -> 水平最多 4 像素 -> 九个 tap。
    // 每段填四个 RAM bank，最多各 Ci/4 个字，然后加载 Ci 个 OC4 权重字。
    // DOT 复用 PW 的双 K 路径，累加器只在 WIDE_TILE 清一次，最后一个
    // tap 排空后才进入 POST。权重仍按原 ABI 的 [OC4][tap][Cin][lane] 排列。
    localparam [5:0] WIDE_TILE=50, WIDE_TAP=51, WIDE_BOUNDS=52,
        WIDE_XREQ=53, WIDE_XWAIT=54, WIDE_FILL=55, WIDE_NEXT=56;
    reg wide_dense;
    reg [1:0] wide_tx,wide_ty;
    reg [7:0] wide_x,wide_y;
    reg [7:0] wide_end_x,wide_end_y;
    reg [20:0] wide_center,wide_row_start,wide_tap_ptr,wide_tap_row;
    reg [20:0] wide_group_weight;
    reg [20:0] wide_origin,wide_dx,wide_dy;
    wire wide_last_tap=wide_tx==2 && wide_ty==2;
    wire wide_first_pixel=state==WIDE_TILE;
    wire wide_local_fill=state==WIDE_FILL;
    wire wide_input_valid=state==WIDE_XWAIT && ack;
    // 地址在补边 tap 可暂时下溢；WIDE_BOUNDS 必须先检查坐标才准许 DMA。
    wire wide_border=(wide_x<{7'b0,d[304]}) ||
                     (wide_y<{7'b0,d[288]}) ||
                     wide_x>=wide_end_x || wide_y>=wide_end_y;
    always @(posedge clk) if (state==LAUNCH) begin
        wide_dense<=dense && !flex && d[224+:16]>140 && !share_patch;
        wide_end_x<=wi[7:0]+{7'b0,d[304]};
        wide_end_y<=hi[7:0]+{7'b0,d[288]};
        wide_origin<=(d[304] ? {11'b0,xi_calc} : 21'd0)+
                     (d[288] ? {4'b0,pitch_words} : 21'd0);
        wide_dx<=step2 ? {10'b0,xi_calc,1'b0} : {11'b0,xi_calc};
        wide_dy<=step2 ? {3'b0,pitch_words,1'b0} : {4'b0,pitch_words};
    end

    // Each spatial bank holds 1024 words with a per-layer line pitch.
    // cy selects the first row of the next window.
    reg [7:0] cx,cy,line_no,col;
    reg [3:0] ty,tx;
    // The last group no longer needs the oldest row after CAPTURE.
    // Start the next real row during POST. At ADV the foreground takes
    // over any outstanding beats. Never consume a posted write as data.
    localparam [5:0] REDUCE=47, CAPTURE=59;
    reg stream_row, row_sent, row_pending;
    always @(posedge clk) if (state==LAUNCH)
        // A unit-stride, unpadded 1x1 DW uses the same one-row DMA.
        stream_row<=(op==DW || op==CONV) && !residual &&
                    (!flex || (d[383:368]==0 && d[319:288]==0));
    // PATCH_STEP precedes DOT. Register the source row predicate off
    // the DMA critical path. Keep chunk live as YREQ can enter CAPTURE
    // while advancing to the final stripe.
    reg source_row;
    always @(posedge clk)
        source_row<=remaining>1 && line_no!=0 && line_no<=hi[7:0];
    wire offer_row=stream_row && chunk<=4 && source_row;
    wire take_row=state==CAPTURE && offer_row && read_ready;
    wire row_beat=row_pending && read_ack;
    wire row_last=row_beat && col==last_data_col;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin row_sent<=0; row_pending<=0; end
        else if (state==ADV) begin row_sent<=0; row_pending<=0; end
        else if (take_row) begin row_sent<=1; row_pending<=1; end
        else if (row_last) row_pending<=0;
    wire tile_valid=dense ? patch_valid : ack;
    wire xfill=(state==XWAIT && tile_valid) || (state==PATCH_WAIT && read_ack) ||
               take_row || row_beat ||
               state==PAD || wide_local_fill || wide_input_valid;
    wire [31:0] fill_word=(state==PAD || take_row || (dense && patch_pad && !wide_dense) ||
                           wide_local_fill) ? {4{zx}} :
                           cached_patch && state==XWAIT ? row_data :
                           rdata;

    // 4. BSRAM 同步读一拍。空间卷积每次取 1 个 tap，PW/FC/DENSE3
    // 在 32 MAC 配置下每次取相邻两项，使用成对累加和额外 REDUCE 拍。
    wire [127:0] pixels;
    wire [31:0] w_odd;
    // Keep 27 packed OC4 words in SDRAM. Insert a hole after B locally
    // so R/G share the two weight ports and B issues with its mate masked.
    wire [10:0] kstep=depthwise || (op==CONV && rgb[1]) ? 11'd1 : 11'd2;
    reg ahead;
    reg [5:0] rgb_slot;
    always @(posedge clk) begin
        if (state==GROUP || state==ZERO || state==CAPTURE) rgb_slot<=0;
        else if (state==WWAIT && ack) rgb_slot<=rgb_slot+(rgb_slot[1] ? 6'd2 : 6'd1);
        else if (state==DOT || ahead) rgb_slot<=rgb_slot+6'd2;
    end
    // Only K>2048 uses the wide path. It streams one tap at a time.
    wire [11:0] cache_weight_index=(op==18 || op==20) ? {1'b0,table_addr,1'b0} :
                                    op==CONV ? {6'd0,rgb_slot} : k;
    // Two 1024-word weight slots share the existing even/odd RAMs. Start
    // the next OC4 while up to three four-pixel groups remain. Stores
    // obey FIFO backpressure until the read releases the physical port.
    // A bad Q record never triggers speculation past its group.
    reg double_weights, loading, prefetched;
    reg [9:0] fill_index;
    reg fill_page;
    always @(posedge clk) if (state==TILE)
        double_weights<=(op==PW || dense) && !residual && !wide_dense && klen<=1024;
    wire next_weights=double_weights && !prefetched && chunk<=8 && og+1'b1<yo;
    // The first group uses ZERO. Later groups can start in CAPTURE while
    // the previous sums move into POST. Keep the same two-group lead.
    wire next_at_capture=double_weights && !prefetched && chunk>4 &&
                         chunk<=12 && og+1'b1<yo;
    wire begin_weights=((state==ZERO && next_weights) ||
                        (state==CAPTURE && next_at_capture)) && ready;
    wire weight_beat=loading && read_ack;
    // GROUP can advance og before the last weight arrives.
    always @(posedge clk) if (begin_weights) fill_page<=!og[0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            loading<=0; prefetched<=0;
        end else if (begin_weights) begin
            loading<=1; prefetched<=1;
            fill_index<=0;
        end else if (weight_beat) begin
            fill_index<=fill_index+1'b1;
            if (fill_index+1'b1==klen[9:0]) loading<=0;
        end else if (state==GROUP && !loading) prefetched<=0;
    end
    wire [11:0] read_index=double_weights && !route ? {1'b0,og[0],k[9:0]} : cache_weight_index;
    wire [11:0] write_index=loading ? {1'b0,fill_page,fill_index} : read_index;
    wire fill_weight=(state==WWAIT && ack) || weight_beat || table_we;
    wire win_req, win_wr, win_done, win_fill;
    wire [1:0] win_bank;
    wire [20:0] win_addr;
    wire [10:0] win_index, win_length;
    wire [31:0] win_data;
    tn_window u_window(.clk(clk),.rst_n(rst_n),.start(state==ROUTE_START && window),
        .active(state==ROUTE_WAIT && window),.read_ack(read_ack),
        .ready(win_wr ? write_ready : read_ready),
        .d({d[511:8],8'd21}),.pitch(pitch_words[10:0]),.pixels(pixels),.req(win_req),.wr(win_wr),
        .done(win_done),.addr(win_addr),.length(win_length),.data(win_data),
        .fill(win_fill),.bank(win_bank),.index(win_index));
    tn_operand_cache u_operands(
        .window(window),.window_fill(win_fill),.window_index(win_index),
        .window_bank(win_bank),.window_word(rdata),
        .wide_line(wide_line), .narrow_tall(narrow_tall), .half_rows(half_rows), .line_hi(line_no[3]),
        .clk(clk), .spatial(spatial), .step2(sx2), .xfill(xfill),
        .wfill(fill_weight), .fill_word(fill_word), .weight_word(rdata),
        .cx(cx), .col(col), .line_bank(line_no[2:0]), .tx(tx), .ty(ty), .row(row),
        .offset(offset), .inner(inner), .k(k), .pixels(pixels), .wreg(wreg)
        , .weight_k(read_index), .write_k(write_index)
        , .w_odd(w_odd)
    );
    reg [1:0] channel;
    reg mac_valid;
    // Only advance the operand address. The current group's Q context,
    // chunk, output index and DMA state belong to POST through ADV.
    wire ahead_eligible=!wide_dense && !half_rows && chunk>4;
    wire dot_last=k+kstep==klen;
    reg [2:0] ahead_tail;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ahead<=0; ahead_tail<=0;
        end else begin
            ahead_tail<={ahead_tail[1:0],ahead};
            if (state==CAPTURE) ahead<=ahead_eligible;
            else if (state==ADV || dot_last) ahead<=0;
        end
    end
    always @(posedge clk) begin
        channel<=spatial ? rgb : k[1:0];
        mac_valid<=state==DOT || ahead;
    end
    wire signed [31:0] acc;
    tn_mac u_mac(.clk(clk), .clear(state==ZERO || wide_first_pixel || state==CAPTURE),
        .capture(state==CAPTURE), .valid(mac_valid),
        .weights_odd(depthwise || (op==CONV && channel[1]) ? 32'd0 : w_odd),
        .dw(depthwise), .channel(channel), .zx(zx), .pixels(pixels), .weights(wreg),
        .sel(issue_no), .result(acc));


    // 5. GAP 的四路结果也进入同一 OC4 写回口。状态机只关心除法最后一拍。
    wire [1:0] lane=issue_no[1:0];
    wire [7:0] gap_byte;
    wire div_last;
    tn_gap u_gap(
        .reduction(d[403:384]),
        .extended(d[511:480]==32'h00524544 && |d[399:384]),
        .last_group(packed_gap ? yo[3:0]-1'b1 : 4'd0),
        .read_group(packed_gap ? og[3:0] : 4'd0),
        .clk(clk), .clear(state==GINIT), .accumulate(state==GWAIT && ack),
        .div_start(state==DIV_INIT), .div_step(state==DIVIDE), .div_finish(state==DIV_END),
        .rdata(rdata), .ipix(ipix), .zx(zx), .zy(zy), .lane(lane),
        .div_last(div_last), .gap_byte(gap_byte));

    // 6. 发射号 issue_no 与 DMA 握手分离。提前写回需等所选行四个字节有效。
    wire can_write, early_write, start_tail, post_tail, tile_done, join_done;
    // Reuse the snapshot after POST sampled its last lane. Old words still
    // draining through the output port keep exclusive ownership of their row.
    reg carry, chain;
    always @(posedge clk) begin
        if (state==LAUNCH) chain<=0;
        else if (state==CAPTURE) chain<=ahead_eligible && !residual;
    end
    wire carry_issue=!carry || (row>{1'b0,issue_no[2]} && !(issue_no[1:0]==3 && (issue_no[2] || last_row==0)));
    wire carry_pop=state==POST && carry && can_write && ready;
    wire early_capture=chain && (!post_tail || issue_no==15) &&
                       !ahead && !(|ahead_tail[1:0]) && row!=3;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) carry<=0;
        else if (state==YREQ && early_capture) carry<=1;
        else if (carry_pop && row==3) carry<=0;
    end
    wire [31:0] word_data;
    tn_post u_post(
        .fused_lut(fused_lut), .lut_byte(row_data[lut_lane*8+:8]),
        .clk(clk), .rst_n(rst_n), .d(d), .issue_no(issue_no), .qi(qi), .og(og),
        .row(row), .last_row(last_row), .acc(acc), .rdata(rdata),
        .load_param(state==QWAIT && ack), .load_vector(state==VWAIT && ack),
        .load_rhs(load_rhs), .store_gap(state==DIV_STORE), .gap_byte(gap_byte),
        .launch(state==LAUNCH), .clear_tile(state==CAPTURE && !carry), .post_issue(state==POST && carry_issue),
        .pop((state==YREQ && can_write && ready && !vector && op!=GAP) || carry_pop),
        .join_issue(state==JOIN), .join_mode(state==JOIN || state==JOIN_WAIT),
        .can_write(can_write), .early_write(early_write), .start_tail(start_tail),
        .post_tail(post_tail), .tile_done(tile_done), .join_done(join_done), .word_data(word_data)
        , .packed_byte(packed_byte), .post_act(post_act)
    );

    // 7. 仅请求态驱动 DMA。PATCH 每像素跨 xi 个字，WREQ/QREQ 为连续突发。
    always @* begin
        req=1; write_en=0;
        read_count=1; read_stride=1;
        word_addr=xp;
        wdata=word_data;
        case (state)
            // Four consecutive pixels fill one location across all banks.
            // A tile can only end at row 3 or at the last pixel.
            XREQ: read_count=burst32 ? {xi[5:0],5'b0} : merge_x ? {xi[8:0],2'b0} : {1'b0,xi};
            WIDE_XREQ: read_count={1'b0,xi};
            GREQ: begin read_count=gap_len; read_stride=packed_gap ? 10'd1 : yo; end
            VREQ: word_addr=xp;
            PATCH: begin read_count=wi[10:0]; read_stride=xstride; end
            ZERO: begin req=next_weights; word_addr=wp; read_count=klen[10:0]; end
            CAPTURE: begin
                if (stream_row) begin req=offer_row; read_count=wi[10:0]; read_stride=xstride; end
                else begin req=next_at_capture; word_addr=wp; read_count=klen[10:0]; end
            end
            WREQ: begin
                word_addr=wp; read_count=klen[10:0];
            end
            QREQ: begin word_addr=qp; read_count=12; end
            POST, JOIN: begin
                if (carry) begin req=can_write; word_addr=yp; write_en=1; end
                else begin req=skip_issue; word_addr=state==JOIN ? next_rptr : rptr; end
            end
            RREQ: word_addr=rptr;
            YREQ: begin req=can_write; word_addr=yp; write_en=1; end
            ROUTE_WAIT: begin
                if (window) begin
                    req=win_req; write_en=win_wr; word_addr=win_addr; wdata=win_data;
                    read_count=win_length;
                end else
                begin
                    req=route_req; write_en=route_wr; word_addr=route_addr; wdata=route_data;
                end
            end
            XWAIT: begin
                if (cached_patch) begin
                    req=row_req; word_addr=row_addr; read_count=pitch_words[10:0];
                end else
                begin
                    req=dense && route_req; word_addr=route_addr;
                    read_count=patch_count;
                end
            end
            default: req=0;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) state<=IDLE;
        else begin
            if (post_tail) issue_no<=issue_no+1'b1;
            if (weight_beat) wp<=wp+1'b1;
            if (take_row) col<=1;
            if (row_beat) begin xp<=xp+{11'b0,xstride}; col<=col+1'b1; end
            // These counters have exactly one owner per cycle. Background
            // issuance never crosses a line or starts a new DMA request.
            if (state==DOT || ahead) begin
                k<=k+kstep;
                if (depthwise || rgb==2) begin
                    if (tx==last_x) begin tx<=0; ty<=ty+(flex && d[378] ? 4'd2 : 4'd1); end
                    else tx<=tx+(flex && d[377] ? 4'd2 : 4'd1);
                    rgb<=0;
                end
                else rgb<=2;
            end
            case (state)
                // 初始化几何管线。CHECK_SIZE 之前绝不发出张量请求。
                IDLE: if (go) state<=flex ? KAREA : INIT;
                KAREA: state<=KDOT;
                KDOT: state<=INIT;
                INIT: state<=PITCH;
                PITCH: state<=XSIZE;
                XSIZE: state<=OSIZE;
                OSIZE: state<=WSIZE;
                WSIZE: state<=YSIZE;
                YSIZE: state<=LAUNCH;
                LAUNCH: begin
                    xp<=xb; yp<=yb; ybase<=yb; remaining<=opix;
                    vleft<=output_words; og<=0; row<=0;
                    state<=CHECK_SIZE;
                end
                CHECK_SIZE: begin
                    if (rejected || extension_error || (fused_lut && (d[95:87]!=9'h060 || d[95:64]>32'h3038ff00 || |d[65:64]))) state<=ERROR;
                    else if (route || fused_lut || (dense && !wide_dense)) state<=ROUTE_START;
                    else if (vector) state<=VREQ;
                    else if (op==GAP) state<=GINIT;
                    else state<=TILE;
                end
                // 先加载一块像素，再遍历所有 OC4 权重；行缓存路径改为按输出组扫描整图。
                TILE: begin
                    wp<=wb; qp<=qb; og<=0; row<=0; inner<=0; offset<=0; loaded<=0;
                    state<=(spatial || wide_dense) ? GROUP : dense ? XWAIT : XREQ;
                end
                XREQ: if (ready) state<=XWAIT;
                XWAIT: if (tile_valid) begin
                    xp<=xp+((pw_skip && inner+1'b1=={1'b0,tile_words}) ? {11'b0,pw_step} : 21'd1);
                    if (inner+1'b1=={1'b0,tile_words}) begin
                        state<=(dense || merged_left!=0) ? XWAIT : XREQ;
                        inner<=0; loaded<=loaded+1'b1;
                        remaining<=remaining-1'b1; row<=row+1'b1;
                        if (row==3) offset<=next_offset;
                        if (remaining==1 || (row==3 && tile_full))
                            state<=GROUP;
                    end else inner<=inner+1'b1;
                end
                // 每个输出组读取 K 个权重字和 4 组 bias / mul / shift。
                GROUP: begin
                    k<=0; qi<=0; row<=0; offset<=0; chunk<=loaded;
                    yp<=ybase+og_ext;
                    if (spatial) begin
                        remaining<=ho; cx<=first_x; cy<=first_y; line_no<=0; col<=0;
                        chunk<=wo[12:0];
                        xp<=xb+(depthwise ? og_ext : 21'd0);
                    end
                    if (wide_dense) begin
                        wide_group_weight<=wp;
                        wide_center<=xb; wide_row_start<=xb;
                        cx<=0; cy<=0; remaining<=ho; chunk<=wo[12:0];
                        state<=QREQ;
                    end else
                    if (prefetched) state<=loading ? GROUP : QREQ;
                    else
                    state<=WREQ;
                end
                WREQ: if (ready) state<=WWAIT;
                WWAIT: if (ack) begin
                    wp<=wp+1'b1; k<=k+1'b1;
                    if (k+1'b1==klen) begin
                        if (wide_dense) begin k<=0; state<=PRIME; end
                        else state<=QREQ;
                    end
                end
                QREQ: if (ready) begin bad_q<=0; state<=QWAIT; end
                QWAIT: if (ack) begin
                    qi<=qi+1'b1; qp<=qp+1'b1;
                    if (q_error) bad_q<=1;
                    if (qi==11) begin
                        if (bad_q || q_error) state<=ERROR;
                        else if (wide_dense) state<=WIDE_TILE;
                        else state<=spatial ? PAD : ZERO;
                    end
                end
                // 组参数只装一次；未驻留时，后续像素块从组权重首址重读。
                WIDE_TILE: begin
                    wp<=wide_group_weight;
                    wide_tx<=0; wide_ty<=0;
                    wide_tap_ptr<=wide_center-wide_origin;
                    wide_tap_row<=wide_center-wide_origin;
                    issue_no<=0; state<=WIDE_TAP;
                end
                // 注册坐标和首地址，把加法与补边判断拆成两个拍。
                WIDE_TAP: begin
                    wide_x<=cx+{6'b0,wide_tx}; wide_y<=cy+{6'b0,wide_ty};
                    xp<=wide_tap_ptr;
                    row<=0; inner<=0; offset<=0; state<=WIDE_BOUNDS;
                end
                WIDE_BOUNDS: state<=wide_border ? WIDE_FILL : WIDE_XREQ;
                WIDE_XREQ: if (ready) state<=WIDE_XWAIT;
                WIDE_XWAIT: if (ack) begin
                    if (inner+1'b1=={1'b0,xi}) state<=WIDE_NEXT;
                    else inner<=inner+1'b1;
                end
                WIDE_FILL: begin
                    if (inner+1'b1=={1'b0,xi}) state<=WIDE_NEXT;
                    else inner<=inner+1'b1;
                end
                WIDE_NEXT: begin
                    if (row==last_row) begin
                        row<=0; k<=0;
                        state<=WREQ;
                    end else begin
                        row<=row+1'b1; inner<=0;
                        wide_x<=wide_x+step; xp<=xp+wide_dx;
                        state<=WIDE_BOUNDS;
                    end
                end
                // 每侧写入 radius 个 zx，只有真实行在左边界末拍切入 PATCH。
                PAD: begin
                    col<=col+1'b1;
                    if (col==last_col) state<=PATCH_STEP;
                    else if (col==slack && line_no>slack && line_no<=last_data_line) state<=PATCH;
                end
                PATCH: if (ready) state<=PATCH_WAIT;
                PATCH_WAIT: if (read_ack) begin
                    xp<=xp+{11'b0,xstride}; col<=col+1'b1;
                    if (col==last_data_col) state<=PAD;
                end
                PATCH_STEP: begin
                    col<=0; line_no<=line_no+1'b1;
                    state<=line_no==cy+8'(last_y) ? ZERO : PAD;
                end
                // 清累加器，等待 BSRAM 对齐，发射 K 项，排空 DSP 后开始量化。
                ZERO: begin
                    tx<=0; ty<=cy[$bits(ty)-1:0];
                    k<=0; rgb<=0; row<=0; issue_no<=0;
                    if (!next_weights || ready) state<=DOT;
                end
                PRIME: state<=DOT; // align a wide tap after WWAIT or WIDE_NEXT
                DOT: if (dot_last) state<=PIPE1;
                PIPE1: state<=PIPE2;
                PIPE2: state<=REDUCE;
                REDUCE: begin
                    if (wide_dense && !wide_last_tap) begin
                        // 保留全部 30 位部分和。访存期间 MAC 暂停，下一段
                        // PRIME 重新对齐同步 BSRAM，不触发 ZERO 或重量化。
                        if (wide_tx==2) begin
                            wide_tx<=0; wide_ty<=wide_ty+1'b1;
                            wide_tap_row<=wide_tap_row+{4'b0,pitch_words};
                            wide_tap_ptr<=wide_tap_row+{4'b0,pitch_words};
                        end else begin
                            wide_tx<=wide_tx+1'b1;
                            wide_tap_ptr<=wide_tap_ptr+{11'b0,xi};
                        end
                        state<=WIDE_TAP;
                    end else
                    state<=CAPTURE;
                end
                CAPTURE: begin
                    issue_no<=0;
                    if (!carry) row<=0;
                    if (ahead_eligible) begin
                        k<=0; rgb<=0; tx<=0; ty<=cy[$bits(ty)-1:0];
                        if (spatial) cx<=cx+(sx2 ? 8'd8 : 8'd4);
                        else offset<=next_offset;
                    end
                    state<=POST;
                end
                // 普通路径等待最后一个输出标签；早写模式将部分发射与 DMA 重叠。
                POST: begin
                    if (carry_issue) begin
                        issue_no<=issue_no+1'b1;
                        if (start_tail) state<=YREQ;
                        else if (issue_no=={last_row,2'b11}) begin
                            // Row 0 has already emerged from POST by issue 15.
                            // Its four JOIN scales can follow the last POST lane.
                            if (residual && last_row==3 && skip_sent && (skip_arrived || read_ack))
                                state<=JOIN;
                            else state<=early_write ? YREQ : DRAIN;
                        end
                    end
                    if (carry_pop) begin
                        yp<=yp+ystep;
                        row<=row+1'b1;
                    end
                end
                DRAIN: if (tile_done) begin
                    state<=residual ? skip_state : YREQ;
                    issue_no<=0;
                end
                // 逐元素裁剪直接写回；ADD 和融合残差再读右侧输入，先后发射两路缩放。
                VREQ: if (ready) state<=VWAIT;
                VWAIT: if (ack) begin
                    xp<=xp+1'b1; state<=op==RELU ? YREQ : RREQ;
                end
                RREQ: if (ready) state<=RWAIT;
                RWAIT: if (read_ack) begin
                    issue_no<=one_scale ? 4'd4 : 4'd0; state<=JOIN;
                end
                JOIN: begin
                    issue_no<=issue_no+1'b1;
                    if (issue_no==7) state<=JOIN_WAIT;
                end
                JOIN_WAIT: if (join_done) state<=YREQ;
                // GAP 依通道组跨像素累加，按顺序完成四次除法。
                GINIT: begin
                    xp<=xb+og_ext; state<=GREQ;
                    remaining<=packed_gap ? input_words[15:0] : ipix;
                end
                GREQ: if (ready) begin
                    gap_left<=gap_len;
                    state<=GWAIT;
                end
                GWAIT: if (ack) begin
                    xp<=xp+(packed_gap ? 21'd1 : ystep);
                    remaining<=remaining-1'b1; issue_no<=0;
                    gap_left<=gap_left-1'b1;
                    state<=remaining==1 ? DIV_INIT : gap_left==1 ? GREQ : GWAIT;
                end
                DIV_INIT: state<=DIVIDE;
                DIVIDE: if (div_last) state<=DIV_END;
                DIV_END: state<=DIV_STORE;
                DIV_STORE: begin
                    issue_no<=issue_no+1'b1;
                    state<=lane==3 ? YREQ : DIV_INIT;
                end
                // With a FIFO, the enqueue edge owns both address and data.
                // Reads and retirement are fenced until the last physical ack.
                YREQ: if (early_capture) begin
                    chunk<=chunk-13'd4;
                    state<=CAPTURE;
                    if (can_write && ready) begin
                        yp<=yp+ystep;
                        row<=row+1'b1;
                    end
                end else if (can_write && ready) begin
                    if (vector) begin
                        yp<=yp+1'b1; vleft<=vleft-1'b1;
                        state<=vleft==1 ? DONE : VREQ;
                    end else if (op==GAP) begin
                        yp<=yp+1'b1; og<=og+1'b1;
                        issue_no<=0;
                        state<=og+1'b1==yo ? DONE : packed_gap ? DIV_INIT : GINIT;
                    end else begin
                        yp<=yp+ystep;
                        if (row!=last_row) begin
                            row<=row+1'b1; state<=residual ? skip_state : YREQ;
                            if (residual) issue_no<=0;
                        end
                        else begin row<=0; state<=ADV; end
                    end
                end
                ADV: begin
                    if (wide_dense) begin
                        if (chunk>4) begin
                            cx<=cx+(sx2 ? 8'd8 : 8'd4);
                            wide_center<=wide_center+(wide_dx<<2);
                            chunk<=chunk-13'd4; state<=WIDE_TILE;
                        end else if (remaining>1) begin
                            cx<=0; cy<=cy+step;
                            wide_row_start<=wide_row_start+wide_dy;
                            wide_center<=wide_row_start+wide_dy;
                            remaining<=remaining-1'b1; chunk<=wo[12:0];
                            state<=WIDE_TILE;
                        end else if (og+1'b1<yo) begin
                            og<=og+1'b1; state<=GROUP;
                        end else state<=DONE;
                    end else
                    if (ahead_eligible) begin
                        chunk<=chunk-13'd4;
                        // Long K continues issuing in DOT. A completed
                        // short K can publish as soon as the DSP drained.
                        if (ahead && !dot_last) state<=DOT;
                        else if (ahead) state<=PIPE1;
                        else if (ahead_tail[0]) state<=PIPE2;
                        else if (ahead_tail[1]) state<=REDUCE;
                        else state<=CAPTURE;
                    end else if (half_rows && chunk>2) begin
                        chunk<=chunk-13'd2;
                        cx<=cx+(sx2 ? 8'd4 : 8'd2);
                        state<=ZERO;
                    end else if (spatial && remaining>1) begin
                        cx<=first_x; cy<=cy+step; remaining<=remaining-1'b1;
                        chunk<=wo[12:0];
                        state<=row_sent && row_pending && !row_last ? PATCH_WAIT : PAD;
                    end else if (!spatial && chunk>4) begin
                        chunk<=chunk-13'd4; offset<=next_offset; state<=ZERO;
                    end else if (og+1'b1<yo) begin og<=og+1'b1; state<=GROUP; end
                    else if (!spatial && remaining!=0) begin
                        ybase<=yp-og_ext; state<=TILE;
                    end else state<=DONE;
                end
                ROUTE_START: state<=dense ? TILE : ROUTE_WAIT;
                ROUTE_WAIT:
                    if (op==20 && move_fault) state<=ERROR; else if (window ? win_done : route_finished) state<=fused_lut ? TILE : DONE;
                DONE, ERROR: if (retire) state<=IDLE;
                default: state<=ERROR;
            endcase
        end
    end
endmodule
