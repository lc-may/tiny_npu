// Command fetch through the real SDRAM wrapper and BL4 controller.
// Only the external memory contents and the downstream completion are modeled.
`timescale 1ns/1ps
module tb_dispatch;
    localparam [31:0] LIST = 32'h30750000;
    reg clk=0, rst_n=0;
    always #(500.0/54) clk=~clk;
    reg sel=0, en=0, wr=0, op_done=0, op_error=0;
    reg [11:0] addr=0;
    reg [31:0] wd=0;
    wire [3:0] strb=4'hf;
    wire [31:0] rd,dma_rdata;
    wire [20:0] dma_word;
    wire dma_ready,dma_valid,dma_done,op_valid,list_start;
    wire [511:0] descriptor;
    op_dispatch dut(.*);
    wire [31:0] dq;
    wire [10:0] a;
    wire [1:0] ba;
    wire [3:0] dqm;
    wire sc,cke,cs,ras,cas,we;
    ahb_sdram mem (
        .clk(clk), .rst_n(rst_n), .clk_sdram(~clk), .hsel(1'b0), .hready(1'b1),
        .htrans(2'd0), .hwrite(1'b0), .hsize(3'd2), .haddr(23'd0), .hwdata(32'd0),
        .hrdata(), .hreadyout(), .hresp(),
        .dma_valid(dma_valid), .dma_write(1'b0), .dma_word(dma_word), .dma_wdata(32'd0),
        .dma_count(11'd16), .dma_stride(10'd1),
        .dma_ready(dma_ready), .dma_done(dma_done), .dma_rdata(dma_rdata),
        .O_sdram_clk(sc), .O_sdram_cke(cke), .O_sdram_cs_n(cs), .O_sdram_ras_n(ras),
        .O_sdram_cas_n(cas), .O_sdram_wen_n(we), .O_sdram_addr(a), .O_sdram_ba(ba),
        .O_sdram_dqm(dqm), .IO_sdram_dq(dq)
    );
    reg [31:0] words[0:1583];
    reg [12:0] row;
    reg [20:0] col, col_q, burst;
    reg [1:0] q=0;
    integer requests=0,refreshes=0,beats=0;
    // Read-only CAS=2 model. Descriptors cover four aligned BL4 bursts.
    assign #5.4 dq=q[1]?words[col_q-LIST[22:2]]:32'bz;
    always @(posedge sc) begin
        col_q<=col;
        q<={q[0],1'b0};
        if (rst_n && cke && !cs) case ({ras,cas,we})
            3'b011: row<={ba,a};
            3'b101: begin
                if (beats || ba!==row[12:11] || a[10] || a[1:0]!=0) $fatal(1,"bad BL4 read");
                burst={row,a[7:0]};
                beats=4;
            end
            3'b100: $fatal(1,"unexpected SDRAM write");
            3'b001: refreshes=refreshes+1;
            default: ;
        endcase
        if (beats!=0) begin
            if (dqm!=0) $fatal(1,"masked descriptor word");
            col<=burst;
            q[0]<=1;
            burst[1:0]=burst[1:0]+1'b1;
            beats=beats-1;
        end
    end
    always @(posedge clk) if (dma_valid && dma_ready) begin
        if (dma_word!==LIST[22:2]+requests || op_valid) $fatal(1,"out-of-order fetch");
        requests=requests+16;
    end

    task put(input [11:0] offset, input [31:0] value);
        begin
            @(negedge clk); sel=1; wr=1; addr=offset; wd=value;
            @(negedge clk); en=1;
            @(negedge clk); sel=0; wr=0; en=0;
        end
    endtask
    task start(input [31:0] base, input [31:0] count);
        begin
            requests=0;
            put(8,base); put(12,count); put(0,1);
        end
    endtask
    task failure(input integer expected);
        begin
            addr=4; #1;
            while (rd[0]) @(negedge clk);
            if (rd!==((expected<<8)|4)) $fatal(1,"wanted fault %d, got %h",expected,rd);
            put(0,2); addr=4; #1;
            if (rd!==0) $fatal(1,"clear failed");
        end
    endtask
    integer count,i,j,delay,exec_cycles;
    reg [511:0] held;
    reg [31:0] original;
    string filename;
    initial begin
        if (!$value$plusargs("file=%s",filename) || !$value$plusargs("n=%d",count))
            $fatal(1,"missing test vector");
        $readmemh(filename,words,0,count*16-1);
        repeat(6) @(negedge clk); rst_n=1;
        repeat(11000) @(negedge clk);
        start(LIST,count);
        exec_cycles=0;
        for (i=0;i<count;i=i+1) begin
            while (!op_valid) @(negedge clk);
            if (requests!=(i+1)*16) $fatal(1,"fetch count");
            held=descriptor;
            for (j=0;j<16;j=j+1)
                if (descriptor[j*32+:32]!==words[16*i+j]) $fatal(1,"descriptor %d word %d",i,j);
            addr=16; #1;
            if (rd!==i) $fatal(1,"index");
            delay=1+i%9;
            if (i==0) begin
                put(0,1); put(8,32'hdeadbeef);
                exec_cycles=exec_cycles+6;
            end
            repeat(delay) begin
                @(negedge clk);
                if (!op_valid || held!==descriptor || dma_valid) $fatal(1,"unstable while executing");
            end
            exec_cycles=exec_cycles+delay+1;
            op_done=1; @(negedge clk); op_done=0;
        end
        addr=4; #1;
        if (rd!==2 || requests!=count*16 || refreshes<3) $fatal(1,"bad completion");
        addr=32; #1;
        if (rd!==exec_cycles) $fatal(1,"exec counter %d / %d",rd,exec_cycles);
        addr=24; #1;
        $display("PASS %s n=%0d reads=%0d fetch+check=%0d clocks",filename,count,requests,rd-exec_cycles);
        if ($test$plusargs("faults")) begin
            start(LIST+4,1); failure(1);
            start(LIST,0); failure(1);
            start(32'h307fffc0,2); failure(1);
            original=words[0];
            words[0]=32'h010100ff; start(LIST,1); failure(2);
            words[0]=32'h01011002; start(LIST,1); failure(2);
            words[0]=original;
            words[3]=32'h30800000; start(LIST,1); failure(3);
            words[3]=32'h304d0000;
            start(LIST,1); while (!op_valid) @(negedge clk);
            op_error=1; @(negedge clk); op_error=0; failure(4);
            $display("PASS 7 fault cases and sticky status clear");
        end
        $finish;
    end
    initial #2000000 $fatal(1,"timeout");
endmodule
