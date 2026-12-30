// 指令前端和 CPU 邮箱。软件先写 0x08 表基址、0x0c 数量，再向 0x00 写 1。
// IDLE → FETCH → DATA 取满 16 个小端字 → CHECK → EXEC。忙时忽略写入，
// 读寄存器仍可轮询。EXEC 期间 op_valid 与 descriptor 保持稳定，
// 执行器只启动一次，直到最后一次写确认才允许 op_done。
// 0x04 状态的 [15:8] 为错误码，1 表范围、2 指令头、3 地址、4 执行器。
module op_dispatch (
    input wire clk, rst_n, sel, en, wr,
    input wire [11:0] addr,
    input wire [31:0] wd,
    input wire [3:0] strb,
    output reg [31:0] rd,
    output wire dma_valid,
    output wire [20:0] dma_word,
    input wire dma_ready, dma_done,
    input wire [31:0] dma_rdata,
    output wire op_valid, list_start,
    output wire [511:0] descriptor,
    input wire op_done, op_error
);
    localparam IDLE=3'd0, FETCH=3'd1, DATA=3'd2, CHECK=3'd3, EXEC=3'd4;
    reg [2:0] state;
    reg [31:0] base, count, cycles, mem_wait, exec_wait;
    reg [15:0] index;
    reg [3:0] word_no;
    reg [7:0] error_code;
    reg finished;
    reg [31:0] d[0:15];
    wire busy = state != IDLE;
    wire put = sel && en && wr && (&strb) && !busy;
    wire [7:0] opcode = d[0][7:0];
    // D0[31:24] ABI 版本，[17:16] 步长，[10:8] SiLU、残差、裁剪，[7:0] 操作码。
    wire [1:0] flags = d[0][9:8];
    wire [1:0] step = d[0][17:16];
`ifdef TN_YOLO
    localparam LIST_LIMIT=33'h030760000;
`ifdef TN_POOL
`ifdef TN_DW5
`ifdef TN_LUT
`ifdef TN_MUL
`ifdef TN_P2_SOFTMAX
`ifdef TN_WINDOW_FAST
`ifdef TN_P5
    localparam MAX_OP=22;
`else
    localparam MAX_OP=21;
`endif
`else
    localparam MAX_OP=20;
`endif
`else
    localparam MAX_OP=19;
`endif
`else
    localparam MAX_OP=18;
`endif
`else
    localparam MAX_OP=17;
`endif
    wire wide_dw=opcode==17;
`else
    localparam MAX_OP=16;
    wire wide_dw=0;
`endif
    wire local_pool=opcode==15 || opcode==16;
`else
    localparam MAX_OP=14;
    wire local_pool=0, wide_dw=0;
`endif
`ifdef TN_P5
    wire extra_rhs=opcode==9 || opcode==19 || opcode==22;
`else
    wire extra_rhs=opcode==9 || opcode==19;
`endif
    wire extra_step=opcode==12 || opcode==14 || local_pool || wide_dw;
    wire has_weights=opcode<=3 || opcode==7 || opcode==14 || wide_dw || opcode==18 || opcode==20;
`else
    wire wide_dw=0;
    wire has_weights=opcode<=3 || opcode==7;
    localparam MAX_OP=7, LIST_LIMIT=33'h030800000;
    wire extra_rhs=0, extra_step=0;
`endif
    wire needs_rhs = opcode==4 || flags[1] || extra_rhs;
    wire [32:0] list_end = {1'b0,base} + {11'b0,count[15:0],6'b0};
    wire bad_list = base[5:0]!=0 || base<32'h30750000 || base[31:23]!=9'h060 ||
                    count==0 || |count[31:16] || list_end>LIST_LIMIT;

    function automatic valid_address(input [31:0] a);
        valid_address = a[31:23]==9'h060 && a[1:0]==0;
    endfunction
    // 此处只检查指令头和基址。tn_geometry 检查形状、补边与访问长度；
    // 编译器必须保证分支数据仍然存活，且权重和各张量采用相容的量化参数。
`ifdef TN_P6
    // One post-processing order: requantize, optional ADD, clip, SiLU.
    wire conv_op=opcode==1 || opcode==2 || opcode==3 || opcode==14 || wide_dw;
    wire binary_op=opcode==4 || opcode==19 || opcode==22;
    wire bad_header=d[0][31:24]!=1 || (d[0]&32'h00fc_e000)!=0 ||
        opcode<1 || opcode>MAX_OP ||
        (d[0][12] && opcode!=3 && opcode!=14) ||
        (d[0][11] && (!conv_op || opcode==1 || flags[1])) ||
        (flags[1] && !conv_op) ||
        ((flags[0] || d[0][10]) && !(conv_op || binary_op || opcode==7)) ||
        (d[0][10] && (d[10][31:24]!=0 || (!binary_op && !flags[1] && d[10][15:8]!=0))) ||
        (step!=1 && !(step==2 && (opcode==1 || opcode==3 || extra_step)));
`else
`ifdef TN_FUSE_SILU
    // SiLU uses signed Q4.4 on both sides of the activation.
`ifdef TN_P5
    // Channel views are supported on PW/DW/DW5 and DENSE3 outputs. The residual operand
    // always uses the tightly packed result layout and cannot use a view.
    wire bad_flags = (d[0] & 32'h00fc_f000)!=0 ||
        (d[0][11] && ((opcode!=2 && opcode!=3 && opcode!=14 && !wide_dw) || flags[1])) ||
`else
    wire bad_flags = (d[0] & 32'h00fc_f800)!=0 ||
`endif
        (d[0][10] && (flags!=0 || (opcode!=2 && opcode!=3 && opcode!=14 && !wide_dw) ||
                      d[10][15:8]!=0 || d[10][31:24]!=0));
`else
    wire bad_flags = (d[0] & 32'h00fc_fc00)!=0;
`endif
    // P2 普通卷积可以在所有 K 分段累加结束后执行一次量化及裁剪。
`ifdef TN_P2_DENSE
    wire dense_clip=opcode==14;
`else
    wire dense_clip=0;
`endif
    wire bad_header = d[0][31:24]!=1 || bad_flags ||
        opcode<1 || opcode>MAX_OP || flags==3 ||
        (flags[0] && opcode>3 && !wide_dw && !dense_clip) || (flags[1] && opcode!=2) ||
        (step!=1 && !(step==2 && (opcode==1 || opcode==3 || extra_step)));
`endif
    wire bad_addr = !valid_address(d[1]) || !valid_address(d[3]) ||
        (needs_rhs && !valid_address(d[2])) ||
        (has_weights && (!valid_address(d[4]) || !valid_address(d[5])));

    assign list_start = put && addr==0 && wd[0];
    assign dma_valid = state==FETCH;
    // index * 16 + word_no 按字寻址，CPU 程序提交的 base 按字节寻址。
    assign dma_word = base[22:2] + {1'b0,index,word_no};
    assign op_valid = state==EXEC;
    genvar j;
    generate for(j=0;j<16;j=j+1) begin: pack
        assign descriptor[32*j+:32] = d[j];
    end endgenerate
    always @(posedge clk) begin
        if (state==DATA && dma_done) d[word_no] <= dma_rdata;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=IDLE; base<=0; count<=0; index<=0; word_no<=0;
            finished<=0; error_code<=0; cycles<=0; mem_wait<=0; exec_wait<=0;
        end else begin
            // 正常完成时 cycles = mem_wait + exec_wait + count，每条指令多一拍 CHECK。
            if (busy) cycles<=cycles+1'b1;
            if (state==FETCH || state==DATA) mem_wait<=mem_wait+1'b1;
            if (state==EXEC) exec_wait<=exec_wait+1'b1;
            case (state)
                IDLE: if (put) case (addr)
                    0: begin
                        if (wd[1]) begin finished<=0; error_code<=0; end
                        if (wd[0]) begin
                            word_no<=0; index<=0; cycles<=0; mem_wait<=0;
                            exec_wait<=0; finished<=0;
                            if (bad_list) error_code<=1;
                            else begin error_code<=0; state<=FETCH; end
                        end
                    end
                    8: base<=wd;
                    12: count<=wd;
                    default: ;
                endcase
                FETCH: if (dma_ready) state<=DATA;
                DATA: if (dma_done) begin
                    word_no<=word_no+1'b1;
`ifdef TN_P0_FAST
                    // One aligned 16-word DMA request for the entire descriptor.
                    state<=word_no==15 ? CHECK : DATA;
`else
                    state<=word_no==15 ? CHECK : FETCH;
`endif
                end
                CHECK: begin
                    if (bad_header || bad_addr) begin
                        error_code<=bad_header ? 2 : 3;
                        state<=IDLE;
                    end else state<=EXEC;
                end
                EXEC: if (op_error || op_done) begin
                    if (op_error) begin error_code<=4; state<=IDLE; end
                    else if (index+1'b1==count[15:0]) begin finished<=1; state<=IDLE; end
                    else begin index<=index+1'b1; state<=FETCH; end
                end
                default: state<=IDLE;
            endcase
        end
    end
    always @* begin
        case(addr)
            4: rd={16'd0,error_code,4'd0,op_valid,|error_code,finished,busy};
            8: rd=base;
            12: rd=count;
            16: rd={16'd0,index};
            24: rd=cycles;
            28: rd=mem_wait;
            32: rd=exec_wait;
            default: rd=(addr[11:6]==1 && addr[1:0]==0) ? d[addr[5:2]] : 0;
        endcase
    end
endmodule
