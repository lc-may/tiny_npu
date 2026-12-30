// 描述符几何与越界检查。所有地址均为 SDRAM 区内的 32 位字偏移。
// 前端检查 64 B 对齐、版本、操作码和标志。这里在第一次张量 DMA 之前
// 检查访问跨度；跨指令张量的生存期与量化尺度仍由软件负责。
// 初始化节拍由 tn_engine 发出，使用同一个 16x16 乘法器顺序求面积、行距与跨度。
// 组合输入 -> geom -> 结果寄存器，因此每个阶段取到的是上一拍的乘积。
module tn_geometry (
    input wire clk,
    input wire [511:0] d,
`ifdef TN_P6
    input wire calc_kernel, calc_dot, calc_init,
`endif
    input wire calc_pitch, calc_xsize, calc_opix, calc_wsize, calc_ysize,
    output reg [15:0] ipix, opix,
    output reg [16:0] pitch_words,
    output wire [9:0] xi, yo, tile_words,
    output wire [10:0] klen,
`ifdef TN_STREAM_OPS
    output wire [18:0] input_words,
`endif
    output wire [18:0] output_words,
    output wire rejected
);
    localparam CONV=1, PW=2, DW=3, ADD=4, RELU=5, GAP=6, FC=7;
    // D1..D5 为字节地址；取 [22:2]。D6..D9 为 H/W/C 与四边填充。
    wire [7:0] op=d[7:0];
    wire relu=d[8], residual=d[9];
    wire step2=d[17];
    wire spatial=(op==CONV || op==DW);
`ifdef TN_DW5
    wire dw5=op==17;
`else
    wire dw5=0;
`endif
`ifdef TN_P5
    wire ew=op==22, view_en=d[11];
`else
    wire ew=0;
`endif
    wire vector=(op==ADD || op==RELU || ew);
    wire [20:0] xb=d[34+:21], rb=d[66+:21], yb=d[98+:21];
    wire [20:0] wb=d[130+:21], qb=d[162+:21];
    wire [15:0] hi=d[192+:16], wi=d[208+:16], ci=d[224+:16], co=d[240+:16];
    wire [15:0] ho=d[256+:16], wo=d[272+:16];
    wire [31:0] pad=d[288+:32];
    wire signed [7:0] zx=d[320+:8], zm=d[328+:8], zr=d[336+:8], zy=d[344+:8];
    wire signed [7:0] lo=d[352+:8], high=d[360+:8];
`ifdef TN_P2_SOFTMAX
    wire softmax=op==20;
`else
    wire softmax=0;
`endif
    // Softmax 允许非 OC4 对齐的最后一字，分母只统计真实通道。
    assign xi=op==CONV ? 10'd1 : ci[11:2]+{9'd0,softmax && (|ci[1:0])};
    assign yo=co[11:2]+{9'd0,|co[1:0]};
`ifdef TN_YOLO
    wire dense=op==14;
`else
    wire dense=0;
`endif
`ifdef TN_P2_DENSE
    // 大通道 DENSE3 每次只加载一个 tap 的 Ci 项。DMA 段长仍为 11 位，
    // 校验整层权重时使用完整 K（9*Ci），避免超过 2047 时截断。
`ifdef TN_P6
    wire flex=d[12];
    wire [4:0] kw={1'b0,d[371:368]}+1'b1, kh={1'b0,d[375:372]}+1'b1;
    wire [4:0] eff_x=d[377] ? {d[371:368],1'b1} : kw;
    wire [4:0] eff_y=d[378] ? {d[375:372],1'b1} : kh;
    reg [10:0] flex_k;
    reg overflow_k;
    wire wide_dense=dense && !flex && ci>140;
`else
    wire wide_dense=dense && ci>140;
`endif
    wire [13:0] dense_k={3'b0,ci[10:0]}+({3'b0,ci[10:0]}<<3);
`else
    wire wide_dense=0;
`endif
    assign klen=
`ifdef TN_P6
                     flex ? flex_k :
`endif
                     dw5 ? 11'd25 : op==DW ? 11'd9 : op==CONV ? 11'd27 :
                     dense && !wide_dense ? ci[10:0]+(ci[10:0]<<3) : ci[10:0];
    assign tile_words=dense && !wide_dense ? {1'b0,klen[10:2]} : xi;
    function automatic slot(input [20:0] a);
        slot=a==21'he4000 || a==21'h134000 || a==21'h184000;
`ifdef TN_YOLO
        if (a>=21'h1d8000 && a[13:0]==0) slot=1;
`endif
    endfunction

    // 默认 INIT 计算输入像素数；寄存后的最终乘积在 LAUNCH 拍作为输出字数。
    reg [15:0] ma, mb;
    reg [31:0] geom, xsize, wsize;
`ifdef TN_P6
    // Reuse the area multiplier before INIT. At most 2044 packed K
    // terms fit the unsplit DMA path. Ordinary kernels have aligned Ci.
    always @(posedge clk) if (calc_init) begin
        flex_k<=geom[10:0];
        overflow_k<=|geom[31:11];
    end
`endif
`ifdef TN_P5
    // Check the entire parent from its slot base, then the lane range.
    wire [20:0] xslot=view_en ? {xb[20:9],9'd0} : xb;
    wire [20:0] yslot=view_en ? {yb[20:9],9'd0} : yb;
    wire [9:0] xphysical=view_en ? {1'b0,d[394:386]} : xi;
    wire [9:0] yphysical=view_en ? {1'b0,d[426:418]} : yo;
    wire bad_view=view_en && ((dense && xphysical!=xi) || |d[511:448] || d[415:384]>1280 || d[447:416]>1280 ||
        |d[385:384] || |d[417:416] || {1'b0,xb[8:0]}+xi>xphysical ||
        {1'b0,yb[8:0]}+yo>yphysical);
    // EW reuses the weight-size multiply to validate its reduced RHS.
    wire [2:0] ew_mode=d[290:288];
    wire bad_ew=ew && (|d[319:294] || ew_mode>4 || !slot(rb) || rb==yb ||
        (rb>=21'h1d8000 && wsize>32'h4000) ||
        d[415] || |d[447:421] ||
        (ew_mode<2 ? (zx!=zm || d[479] || |d[511:485]) :
        (|d[511:448] || (ew_mode!=2 && (zx!=zr || zx!=zy || d[447:384]!=1)))));
`else
    wire [20:0] xslot=xb, yslot=yb;
    wire [9:0] xphysical=xi, yphysical=yo;
    wire bad_view=0, bad_ew=0;
`endif
    always @* begin
        ma=hi;
        mb=wi;
`ifdef TN_P6
        if (calc_kernel) begin ma={11'd0,kh}; mb={11'd0,kw}; end
        else if (calc_dot) begin ma={7'd0,geom[8:0]}; mb=dense ? ci : 16'd1; end
        else
`endif
        if (calc_pitch)      begin ma=wi;   mb={6'b0,xi}; end
        else if (calc_xsize) begin ma=ipix; mb={6'b0,xphysical}; end
        else if (calc_opix)  begin ma=ho;   mb=wo;        end
        else if (calc_wsize) begin
`ifdef TN_P2_DENSE
`ifdef TN_P6
            ma=dense && !flex ? {2'b0,dense_k} : {5'b0,klen};
`else
            ma=dense ? {2'b0,dense_k} : {5'b0,klen};
`endif
`else
            ma={5'b0,klen};
`endif
            mb={6'b0,yo};
`ifdef TN_P5
            if (ew) begin
                ma=d[291] ? (d[292] ? 16'd1 : wi) : (d[292] ? hi : ipix);
                mb=d[293] ? 16'd1 : {6'b0,xi};
            end
`endif
        end
`ifdef TN_WINDOW_FAST
        // A 2x resize can exceed 65535 output pixels. Use the full input area.
        else if (calc_ysize && (op==8 || op==21)) begin ma=ipix; mb={4'b0,yo,2'b0}; end
`endif
        else if (calc_ysize) begin ma=opix; mb={6'b0,yphysical}; end
    end
    always @(posedge clk) begin
        geom<=ma*mb;
        if (calc_pitch) ipix<=geom[15:0];
        if (calc_xsize) pitch_words<=geom[16:0];
        if (calc_opix)  xsize<=geom;
        if (calc_wsize) opix<=geom[15:0];
        if (calc_ysize) wsize<=geom;
    end
    assign output_words=geom[18:0];
`ifdef TN_STREAM_OPS
    assign input_words=xsize[18:0];
`endif

    // D9 小端字节顺序 top, bottom, left, right。旧对称 p1 始终合法。
    // SAME_UPPER 在 s2 且该轴为偶数时，仅尾端补 1。两轴独立，
    // 允许 95x96、96x95；用完整字节比较，拒绝高位夹带的非法值。
    wire pad_y_ok = (pad[15:0]==16'h0101) ||
                    (step2 && !hi[0] && pad[15:0]==16'h0100);
    wire pad_x_ok = (pad[31:16]==16'h0101) ||
                    (step2 && !wi[0] && pad[31:16]==16'h0100);
`ifdef TN_YOLO
    localparam UP2=8, CAT=9, SLICE=10, MAX5=11, COL3=12, SILU=13;
    wire route=op>=UP2 && !dense && !dw5 && !ew;
`ifdef TN_WINDOW_FAST
    wire upsample=op==UP2 || op==21;
    wire bad_resize=op==21 && (|d[511:384] || |pitch_words[16:11]);
`else
    wire upsample=op==UP2;
    wire bad_resize=0;
`endif
    wire window3=spatial || dense || op==COL3;
`ifdef TN_POOL
    // D12 两个低字节给出 Kw、Kh。验证 (out-1)*stride <= N+pad-K < out*stride。
    // 每侧小于核长，保证首尾窗口至少有一个有效像素。拒绝截断的高位。
`ifdef TN_P6
    wire local_pool=op==15 || op==16;
    // Reuse pool geometry for both axes. Effective lengths include dilation.
    function automatic axis_ok(input [15:0] n, out_size,
        input [7:0] before_pad, after_pad, input [4:0] kernel, input stride2);
        reg [9:0] available, used;
        begin
            available={2'b0,n[7:0]}+{7'b0,before_pad[2:0]}+{7'b0,after_pad[2:0]};
            used=(({2'b0,out_size[7:0]}-10'd1)<<stride2)+{5'd0,kernel};
            axis_ok=before_pad<8 && after_pad<8 && before_pad<{3'b0,kernel} && after_pad<{3'b0,kernel} &&
                out_size>0 && out_size<=224 &&
                (available==used || (stride2 && available==used+1'b1));
        end
    endfunction
    reg pool_bad;
    always @(posedge clk) pool_bad<=
        (local_pool && (ci!=co || |d[415:400] || d[391:384]>5 || d[399:392]>5 ||
                       pad[7:0]>2 || pad[15:8]>2 || pad[23:16]>2 || pad[31:24]>2)) ||
        (flex && (|d[383:379] || overflow_k ||
                (op==DW && (d[371] || d[375] || (eff_y>8 && wi>114))))) ||
        !axis_ok(hi,ho,pad[7:0],pad[15:8],flex ? eff_y : d[396:392],step2) ||
        !axis_ok(wi,wo,pad[23:16],pad[31:24],flex ? eff_x : d[388:384],flex ? d[376] : step2);
`else
    function automatic pool_axis_ok(input [15:0] n, out_size,
        input [7:0] before_pad, after_pad, kernel, input stride2);
        reg [9:0] available, used;
        begin
            available={2'b0,n[7:0]}+{8'b0,before_pad[1:0]}+{8'b0,after_pad[1:0]};
            used=({2'b0,out_size[7:0]}-10'd1) << stride2;
            used=used+{7'b0,kernel[2:0]};
            pool_axis_ok=kernel>=1 && kernel<=5 && before_pad<=2 && after_pad<=2 &&
                before_pad<kernel && after_pad<kernel && out_size>0 && out_size<=224 &&
                (available==used || (stride2 && available==used+1'b1));
        end
    endfunction
    wire local_pool=op==15 || op==16;
    reg pool_bad;
    always @(posedge clk) pool_bad<=ci!=co || |d[415:400] ||
        !pool_axis_ok(hi,ho,pad[7:0],pad[15:8],d[399:392],step2) ||
        !pool_axis_ok(wi,wo,pad[23:16],pad[31:24],d[391:384],step2);
`endif
`else
    wire local_pool=0, pool_bad=0;
`endif
    // DW5 与 DW3 的几何关系相同，半径变为 2，偶数轴 s2 可选 1/2。
    wire dw5_y=pad[15:0]==16'h0202 || (step2 && !hi[0] && pad[15:0]==16'h0201);
    wire dw5_x=pad[31:16]==16'h0202 || (step2 && !wi[0] && pad[31:16]==16'h0201);
    wire bad_pad=
`ifdef TN_P6
                 flex ? 1'b0 :
`endif
                 dw5 ? !(dw5_y && dw5_x) : window3 ? !(pad_y_ok && pad_x_ok) :
                 (op==MAX5 ? pad!=32'h02020202 : (!local_pool && !ew && pad!=0));
    reg [31:0] cat_limit;
    always @(posedge clk) if (calc_wsize) cat_limit<=xsize+32'h4000;
    // 三个主槽各 1.25 MiB；扩展槽各 64 KiB。双输入拼接的第二路
    // 长度为 output_words - input_words，所以改写为比较加法上界。
    wire bad_span=(xb>=21'h1d8000 && xsize>32'h4000) ||
        (yb>=21'h1d8000 && geom>32'h4000) ||
        (rb>=21'h1d8000 && ((op==CAT && geom>cat_limit) ||
         ((op==ADD || residual || (op==19 && d[449:448]==0)) && geom>32'h4000)));
    // D4、D5 同址。D12=0 为共享的 64 字表。D12=16 时要求 16 个
    // 通道各有 64 字，整组 1024 字都在第一段常量区内。
`ifdef TN_LUT16
    wire channel_lut=d[415:384]==16 && ci==16 && wb<=21'he3c00;
`else
    wire channel_lut=0;
`endif
    wire bad_route=route && ((zx!=zy && op!=18 && op!=19 && !softmax) ||
        (softmax && (hi!=1 || wi!=1 || ho!=1 || wo!=1 || ci!=co ||
                     zy!=8'sh80 || wb>21'he3f00 || qb!=wb || |d[511:384])) ||
        (op==19 && (ci!=co || !slot(rb) || rb==yb || d[415] ||
                    |d[447:421] || d[479:448]>2 || |d[511:480])) ||
        (op==18 && (ci!=co || qb!=wb || (!channel_lut && (|d[415:384] || wb>21'he3fc0)))) ||
        (op==CAT && (!slot(rb) || rb==yb || zr!=zx || co<=ci)) ||
        (op==SLICE && (|d[415:395] || |d[385:384] || ({5'b0,d[394:384]}+co)>ci)) ||
        (op==COL3 && co!=ci+(ci<<3)) || (op==SILU && zx!=0) ||
        bad_resize || ((upsample || op==MAX5 || op==SILU) && ci!=co));
`else
    wire route=0, upsample=0, bad_span=0, bad_route=0;
    wire local_pool=0, pool_bad=0;
    wire bad_pad=spatial ? !(pad_y_ok && pad_x_ok) : pad!=0;
`endif
    // 仅 LAUNCH 后的 CHECK_SIZE 消费这四个寄存器。早期各拍的
    // geom 尚未指向输出长度，不能把未完成的比较结果用于状态跳转。
    reg reject_header, reject_stride, reject_output, reject_params;
    // 权重和量化记录必须完整落在同一个区间。P1 最终版允许在 C 槽尾部
    // 放第二段常量。使用扩展区的图由分配器保证 C 槽的所有活跃张量
    // 只占前 128 KiB。当前指令也检查 C 的读写跨度，禁止越过指令表。
`ifdef TN_P5
    // 9*1280*320 + 21-bit base < 2^23. Input axes have already
    // been limited to 224, so ceil(n/2) needs only an 8-bit adder.
    wire [31:0] weight_end={9'd0,({2'd0,wb}+wsize[22:0])};
    wire [15:0] expected_h={8'd0,step2 ? {1'b0,hi[7:1]}+{7'd0,hi[0]} : hi[7:0]};
    wire [15:0] expected_w={8'd0,step2 ? {1'b0,wi[7:1]}+{7'd0,wi[0]} : wi[7:0]};
`else
    wire [31:0] weight_end={11'b0,wb}+wsize;
    wire [15:0] expected_h=step2 ? ((hi+1)>>1) : hi;
    wire [15:0] expected_w=step2 ? ((wi+1)>>1) : wi;
`endif
    wire [31:0] quant_end={11'b0,qb}+({22'b0,yo}<<3)+({22'b0,yo}<<2);
`ifdef TN_MUL
    wire bank2=wb>=21'h18c000 && qb>=21'h18c000 &&
        weight_end<=32'h1d4000 && quant_end<=32'h1d4000 &&
        (xslot!=21'h184000 || xsize<=32'h8000) &&
        (yslot!=21'h184000 || geom<=32'h8000) &&
        (!residual || rb!=21'h184000 || geom<=32'h8000);
`else
    wire bank2=0;
`endif
    always @(posedge clk) begin
        reject_header<= bad_route || bad_view || bad_ew || !slot(xslot) || !slot(yslot) || xslot==yslot ||
        hi==0 || wi==0 || hi>224 || wi>224 || ci==0 || co==0 || ci>1280 || co>1280 ||
        (op==CONV ? ci!=3 : (!softmax && ci[1:0]!=0)) ||
        (op!=FC && !softmax && co[1:0]!=0) ||
        (op==FC && (wi!=1 || hi!=1)) ||
`ifndef TN_P6
        (dense && ci>140 && !wide_dense) ||
`endif
        ((vector || op==DW || dw5 || op==GAP) && ci!=co);
        reject_stride<=
`ifdef TN_P6
        ((local_pool || flex) ? pool_bad : upsample ? (ho!=(hi<<1) || wo!=(wi<<1)) :
`else
        (local_pool ? pool_bad : upsample ? (ho!=(hi<<1) || wo!=(wi<<1)) :
`endif
          op==GAP ? (ho!=1 || wo!=1 || zx!=zy) :
          (ho!=expected_h || wo!=expected_w)) ||
        bad_pad || (relu && lo>high);
        reject_output<=
        ((op==ADD || residual) && (!slot(rb) || rb==yb || d[415] || d[479] ||
         |d[447:421] || |d[511:485])) ||
        (op==ADD && zx!=zm) || (op==RELU && (lo>high || zx!=zy)) ||
        bad_span || xsize>32'h50000 || geom>32'h50000;
        reject_params<=!route && !vector && op!=GAP && !bank2 &&
                       (weight_end>32'he4000 || quant_end>32'he4000);
    end

    assign rejected=reject_header || reject_stride || reject_output || reject_params;
endmodule
