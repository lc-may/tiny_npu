// TinyNPU command stream v2.0. CSR 0x0c is a length in 32-bit words.
// Each new submission has empty configuration. SETs persist across launches.
// The shared SDRAM port is returned to the engine only after a complete burst.
module op_dispatch (
    input wire clk, rst_n, sel, en, wr,
    input wire [11:0] addr,
    input wire [31:0] wd,
    input wire [3:0] strb,
    output reg [31:0] rd,
    output wire [10:0] fetch_count,
    output wire dma_valid,
    output wire [20:0] dma_word,
    input wire dma_ready, dma_done,
    input wire [31:0] dma_rdata,
    output wire op_valid, list_start,
    output wire [511:0] descriptor,
    input wire op_done, op_error
);
    localparam [2:0] IDLE=0, FETCH=1, DATA=2, NEXT_WORD=3, ISSUE=4, CHECK=5, EXEC=6;
    reg [2:0] state;
    reg [31:0] base, count, cycles, mem_wait, exec_wait;
    reg [14:0] pc;
    reg [10:0] completed;
    reg [3:0] fill, pending;
    reg [7:0] error_code;
    reg finished;
    reg [31:0] d[0:15];
    reg [31:0] line[0:15];
    reg [31:0] insn;
    wire busy = state != IDLE;
    wire put = sel && en && wr && (&strb) && !busy;
    wire [7:0] opcode = d[0][7:0];
    // D0[31:24] LAUNCH 版本，[17:16] 步长，[12:11] 自定义窗口、通道视图，[10:8] SiLU、残差、裁剪，[7:0] 操作码。
    wire [1:0] flags = d[0][9:8];
    wire [1:0] step = d[0][17:16];
    localparam MAX_OP=22;
    wire wide_dw=opcode==17;
    wire local_pool=opcode==15 || opcode==16;
    wire extra_rhs=opcode==9 || opcode==19 || opcode==22;
    wire extra_step=opcode==12 || opcode==14 || local_pool || wide_dw;
    wire has_weights=opcode<=3 || opcode==7 || opcode==14 || wide_dw || opcode==18 || opcode==20;
    wire needs_rhs = opcode==4 || flags[1] || extra_rhs;
    // The list occupies [0x30750000,0x30760000). Avoid wrapping on large counts.
    wire [15:0] end_word = {2'b0,base[15:2]} + {1'b0,count[14:0]};
    wire bad_list = base[31:16]!=16'h3075 || |base[5:0] || count==0 ||
                    |count[31:15] || end_word>16'd16384;
    function automatic valid_address(input [31:0] a);
        valid_address = a[31:23]==9'h060 && a[1:0]==0;
    endfunction
    // 此处只检查指令头和基址。tn_geometry 检查形状、补边与访问长度；
    // 编译器必须保证分支数据仍然存活，且权重和各张量采用相容的量化参数。
    // One post-processing order: requantize, optional ADD, clip, SiLU.
    wire conv_op=opcode==1 || opcode==2 || opcode==3 || opcode==14 || wide_dw;
    wire binary_op=opcode==4 || opcode==19 || opcode==22;
    wire bad_header=d[0][31:24]!=2 || (d[0]&32'h00fc_e000)!=0 ||
        opcode<1 || opcode>MAX_OP ||
        (d[0][12] && opcode!=3 && opcode!=14) ||
        (d[0][11] && (!conv_op || opcode==1 || flags[1])) ||
        (flags[1] && !conv_op) ||
        ((flags[0] || d[0][10]) && !(conv_op || binary_op || opcode==7)) ||
        (d[0][10] && (d[10][31:24]!=0 || (!binary_op && !flags[1] && d[10][15:8]!=0))) ||
        (step!=1 && !(step==2 && (opcode==1 || opcode==3 || extra_step)));
    wire bad_addr = !valid_address(d[1]) || !valid_address(d[3]) ||
        (needs_rhs && !valid_address(d[2])) ||
        (has_weights && (!valid_address(d[4]) || !valid_address(d[5])));

    wire [14:0] remaining=count[14:0]-pc;
    assign fetch_count=|remaining[14:4] ? 11'd16 : {7'd0,remaining[3:0]};
    assign list_start=put && addr==0 && wd[0];
    assign dma_valid=state==FETCH;
    assign dma_word=base[22:2]+{6'd0,pc};
    assign op_valid=state==EXEC;

    wire [3:0] field=insn[27:24];
    wire short_set=insn[31:28]==8 && field!=0;
    wire long_set=insn[31:28]==9 && field!=0 && insn[23:0]==0;
    wire launch=insn[31:24]==2;
    wire [31:0] value24={field<=5 ? 8'h30 : 8'h00,insn[23:0]};
    genvar j;
    generate for(j=0;j<16;j=j+1) begin: pack
        assign descriptor[32*j+:32]=d[j];
    end endgenerate

    integer k;
    always @(posedge clk) begin
        if (state==DATA && dma_done) line[fill]<=dma_rdata;
        // The NEXT_WORD cycle also covers the boundary between SET32 and its payload.
        if (state==NEXT_WORD) insn<=line[pc[3:0]];
        if (list_start) begin
            for (k=0;k<16;k=k+1) d[k]<=0;
        end else if (state==ISSUE) begin
            if (pending!=0) d[pending]<=insn;
            else if (short_set) d[field]<=value24;
            else if (launch) d[0]<=insn;
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=IDLE; base<=0; count<=0; pc<=0; completed<=0;
            fill<=0; pending<=0; finished<=0; error_code<=0;
            cycles<=0; mem_wait<=0; exec_wait<=0;
        end else begin
            if (busy) cycles<=cycles+1'b1;
            if (busy && state!=EXEC && state!=CHECK) mem_wait<=mem_wait+1'b1;
            if (state==EXEC) exec_wait<=exec_wait+1'b1;
            case (state)
                IDLE: if (put) case (addr)
                    0: begin
                        if (wd[1]) begin finished<=0; error_code<=0; end
                        if (wd[0]) begin
                            pc<=0; completed<=0; pending<=0; finished<=0;
                            cycles<=0; mem_wait<=0; exec_wait<=0;
                            if (bad_list) error_code<=1;
                            else begin error_code<=0; state<=FETCH; end
                        end
                    end
                    8: base<=wd;
                    12: count<=wd;
                    default: ;
                endcase
                FETCH: if (dma_ready) begin fill<=0; state<=DATA; end
                DATA: if (dma_done) begin
                    fill<=fill+1'b1;
                    if ({7'd0,fill}+11'd1==fetch_count) state<=NEXT_WORD;
                end
                NEXT_WORD: begin
                    if (pc==count[14:0]) begin state<=IDLE; error_code<=2; end
                    else state<=ISSUE;
                end
                ISSUE: begin
                    pc<=pc+1'b1;
                    state<=pc[3:0]==15 && remaining>1 ? FETCH : NEXT_WORD;
                    if (pending!=0) pending<=0;
                    else if (long_set) pending<=field;
                    else if (launch && !completed[10]) state<=CHECK;
                    else if (!short_set) begin
                        state<=IDLE;
                        if (insn==32'hf0000000 && remaining==1 && completed!=0)
                            finished<=1;
                        else error_code<=2;
                    end
                end
                CHECK: begin
                    if (bad_header || bad_addr) begin
                        error_code<=bad_header ? 2 : 3;
                        state<=IDLE;
                    end else state<=EXEC;
                end
                EXEC: if (op_error || op_done) begin
                    if (op_error) begin error_code<=4; state<=IDLE; end
                    else begin
                        completed<=completed+1'b1;
                        state<=pc[3:0]==0 && remaining!=0 ? FETCH : NEXT_WORD;
                    end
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
            16: rd={21'd0,completed}-{31'd0,finished};
            20: rd={17'd0,pc};
            24: rd=cycles;
            28: rd=mem_wait;
            32: rd=exec_wait;
            default: rd=(addr[11:6]==1 && addr[1:0]==0) ? d[addr[5:2]] : 0;
        endcase
    end
endmodule
