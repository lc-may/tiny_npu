// Functional x32 CAS=2 model for NESTang single beats and open-row reads.
// Checks commands at the SDRAM pins. This is not a timing sign-off model.
`timescale 1ns/1ps
module tb_sdram;
    reg clk=0, rst_n=0;
`ifdef TANG_NPU
    localparam MHZ=54, REF_LIMIT=445;
    reg [10:0] dma_count=1;
    reg [9:0] dma_stride=1;
`else
    localparam MHZ=27, REF_LIMIT=405;
`endif
    always #(500.0/MHZ) clk=~clk;
    reg [31:0] addr=0, wd=0;
    reg [1:0] trans=0;
    reg [2:0] size=2;
    reg wr=0, valid=0, dma_wr=0;
    reg [20:0] index=0;
    reg [31:0] data=0;
    wire [31:0] rd, sd_data, dma_data;
    wire ready, resp, hit, sd_ready, sd_err, grant, done;
    ahb_interconnect bus (
        .hclk(clk), .hreset_n(rst_n), .s_haddr(addr), .s_hwrite(wr),
        .s_htrans(trans), .s_hsize(size), .s_hwdata(wd), .s_hburst(3'b0), .s_hprot(4'b0),
        .s_hrdata(rd), .s_hready(ready), .s_hresp(resp),
        .m0_hrdata(32'd0), .m0_hready(1'b1), .m0_hresp(1'b0),
        .m1_hrdata(32'd0), .m1_hready(1'b1), .m1_hresp(1'b0),
        .m2_hrdata(32'd0), .m2_hready(1'b1), .m2_hresp(1'b0),
        .m3_hsel(hit), .m3_hrdata(sd_data), .m3_hready(sd_ready), .m3_hresp(sd_err)
    );
    wire [31:0] dq;
    wire [10:0] a;
    wire [1:0] ba;
    wire [3:0] dqm;
    wire sc,cke,cs,ras,cas,we;
    ahb_sdram dut (
        .clk(clk), .rst_n(rst_n), .clk_sdram(~clk), .hsel(hit), .hready(ready),
        .htrans(trans), .hwrite(wr), .hsize(size), .haddr(addr[22:0]), .hwdata(wd),
        .hrdata(sd_data), .hreadyout(sd_ready), .hresp(sd_err),
        .dma_valid(valid), .dma_write(dma_wr), .dma_word(index), .dma_wdata(data),
`ifdef TANG_NPU
        .dma_count(dma_count), .dma_stride(dma_stride),
`endif
        .dma_ready(grant), .dma_done(done), .dma_rdata(dma_data),
        .O_sdram_clk(sc), .O_sdram_cke(cke), .O_sdram_cs_n(cs), .O_sdram_ras_n(ras),
        .O_sdram_cas_n(cas), .O_sdram_wen_n(we), .O_sdram_addr(a), .O_sdram_ba(ba),
        .O_sdram_dqm(dqm), .IO_sdram_dq(dq)
    );
    reg [31:0] mem[0:2097151];
    reg [12:0] row;
    reg [20:0] col,col1,col2;
    reg [2:0] q=0;
    reg opened=0, init=0;
    integer n=0, last_ref=0, maxgap=0, refs=0, lane;
`ifdef TN_P0_CHAIN
    integer chained=0, last_write=-10, row_writes=0;
`endif
`ifdef TN_MEM_BL4
    integer beats=0, implicit_reads=0, implicit_writes=0;
    integer last_cmd=-10, last_act=-10, last_wr=-10, last_pre=-10;
    reg writing;
    reg [20:0] burst_addr;
    wire [2:0] command={ras,cas,we};
`endif
`ifdef TN_MEM_BL4
    // Provide the CL2 word before the second SDRAM sampling edge, then
    // change DQ after that edge. Consecutive words must not be held over.
    assign #5.4 dq=q[1] ? mem[col1] : 32'bz;
`else
    assign dq=q[2] ? mem[col2] : 32'bz;
`endif
    always @(posedge sc) begin
        n=n+1;
        if (n>85000) $fatal(1,"timeout");
        if (init && n-last_ref > REF_LIMIT) $fatal(1,"late refresh");
        col1<=col; col2<=col1;
        q <= {q[1:0],1'b0};
        if (rst_n && cke && !cs) case ({ras,cas,we})
            3'b010: begin
`ifdef TN_MEM_BL4
                if (beats || n-last_wr<2 || (init && (ba!=row[12:11] || !opened)))
                    $fatal(1,"early/incorrect precharge");
                last_pre=n;
`endif
                opened=0;
            end
            3'b001: begin
                if (opened) $fatal(1,"refresh with open row");
                if (init && n-last_ref>maxgap) maxgap=n-last_ref;
                last_ref=n; refs=refs+1;
            end
            3'b000: begin
`ifdef TN_MEM_BL4
                if (a!==11'h22 || refs<2 || n<200*MHZ) $fatal(1,"bad BL4 init");
`else
                if (a!==11'h20 || refs<2 || n<200*MHZ) $fatal(1,"bad init");
`endif
                init=1;
            end
            3'b011: begin
                if (opened || !init) $fatal(1,"bad activate");
                row={ba,a}; opened=1;
`ifdef TN_MEM_BL4
                if (n-last_pre<1 || n-last_ref<4) $fatal(1,"bad tRP/tRFC");
                last_act=n;
`endif
`ifdef TN_P0_CHAIN
                row_writes=0;
`endif
            end
            3'b100, 3'b101: begin
                if (!opened || ba!==row[12:11]) $fatal(1,"bad row/bank");
`ifdef TN_MEM_BL4
                if (n-last_cmd<2 || n-last_act<1 || a[10]) $fatal(1,"bad BL4 command");
                last_cmd=n; beats=4; writing=!we; burst_addr={row,a[7:0]};
`else
`ifdef TN_P0_CHAIN
                if (!we) begin
                    if (n-last_write<2) $fatal(1,"adjacent write commands");
                    last_write=n;
                    row_writes=row_writes+1;
                    if (row_writes>32) $fatal(1,"write series too long");
                    if (!a[10]) chained=chained+1;
                end
`else
                if (!we && !a[10]) $fatal(1,"write without auto-precharge");
`endif
                opened=!a[10];
                if (we) begin
                    col <= {row,a[7:0]};
                    q[0] <= 1'b1;
                end else for (lane=0;lane<4;lane=lane+1)
                    if (!dqm[lane]) mem[{row,a[7:0]}][8*lane+:8] <= dq[8*lane+:8];
`endif
            end
            3'b111: ;
            default: $fatal(1,"unknown command");
        endcase
`ifdef TN_MEM_BL4
        if (beats!=0) begin
            if (writing) begin
                if (q[1]) $fatal(1,"bus contention");
                if (command==7 && !dqm) implicit_writes=implicit_writes+1;
                last_wr=n;
                for (lane=0;lane<4;lane=lane+1)
                    if (!dqm[lane]) mem[burst_addr][8*lane+:8] <= dq[8*lane+:8];
            end else if (!dqm) begin
                if (command==7) implicit_reads=implicit_reads+1;
                col<=burst_addr;
                q[0]<=1;
            end
            beats=beats-1;
            burst_addr[1:0]=burst_addr[1:0]+1'b1;
        end
`endif
    end
    task access(input bit write_en, input [31:0] p, input [2:0] bytes_log,
                input [31:0] value, input bit error);
        integer errors;
        begin
            @(negedge clk); addr=p; wr=write_en; size=bytes_log; trans=2;
            @(negedge clk); trans=0; addr=0; wd=value; errors=0;
            while (!ready) begin
                if (resp) errors=errors+1;
                @(negedge clk);
            end
            if (resp!==error || errors!=error) $fatal(1,"bad AHB response %h",p);
            if (!write_en && !error && rd!==value)
                $fatal(1,"at %h got %h expected %h",p,rd,value);
        end
    endtask
    task stream(input bit write_en, input integer count);
        integer sent, received, t;
        begin
            sent=0; received=0;
            @(negedge clk); valid=1; dma_wr=write_en; index=1024; data=77; t=n;
            while (received<count) begin
                @(posedge clk);
                if (done) begin
                    if (!write_en && dma_data!==received+77) $fatal(1,"DMA %d",received);
                    received=received+1;
                end
                if (valid && grant) begin
                    sent=sent+1;
                    index<=1024+sent; data<=sent+77;
                    if (sent==count) valid<=0;
                end
            end
            $display("DMA write=%b words=%0d cycles=%0d MB/s=%0.3f",write_en,count,n-t,count*4.0*MHZ/(n-t));
        end
    endtask
`ifdef TANG_NPU
    task automatic read_run(input integer base, count, stride);
        integer got,t;
        begin
            got=0;
            @(negedge clk); valid=1; dma_wr=0; index=1024+base;
            dma_count=count; dma_stride=stride;
            @(posedge clk); while (!grant) @(posedge clk);
            valid<=0; t=n;
            while (got<count) begin
                @(posedge clk);
                if (done) begin
                    if (dma_data!==base+got*stride+77) $fatal(1,"run %d data=%h",got,dma_data);
                    got=got+1;
                end
            end
            $display("PASS DMA run %0d words stride %0d in %0d clocks",count,stride,n-t);
        end
    endtask
`endif
    integer i;
    initial begin
        repeat(6) @(negedge clk); rst_n=1;
        access(1,'h30000000,2,'h12345678,0);
        access(1,'h30000003,0,'hab000000,0);
        access(1,'h30000000,1,'h0000cdef,0);
        access(1,'h307ffffc,2,'hfedcba98,0);
        access(0,'h307ffffc,2,'hfedcba98,0);
        access(0,'h30000000,2,'hab34cdef,0);
        access(1,'h30000001,1,0,1);
        access(1,'h30000002,2,0,1);
        access(1,'h30000000,3,0,1);
        access(0,'h30800000,2,0,1);
        stream(1,2048); stream(0,2048);
        fork
            stream(0,256);
            for (i=0;i<250;i=i+1) access(0,'h30000000,2,'hab34cdef,0);
        join
`ifdef TANG_NPU
`ifdef TN_P0_CHAIN
`ifndef TN_MEM_BL4
        if (chained<1900) $fatal(1,"same-page write chain did not run");
`endif
        // CPU traffic must be serviced between bursts even with a full queue.
        fork
            stream(1,1024);
            for (i=0;i<128;i=i+1) access(0,'h30000000,2,'hab34cdef,0);
        join
`ifndef TN_MEM_BL4
        $display("PASS chained writes: %0d open-row WRITE commands",chained);
`endif
`endif
        read_run(251,1280,1);
        read_run(99,7,320);
`ifdef TN_MEM_BL4
        read_run(1,2047,1);
        read_run(255,13,0);
        for (i=1;i<=17;i=i+1) read_run(252+i%4,i,1);
        if (implicit_writes<1400 || implicit_reads<2200) $fatal(1,"missing BL4 beats");
        $display("PASS native BL4 data beats with NOP: writes=%0d reads=%0d",implicit_writes,implicit_reads);
`endif
        fork
            begin
                read_run(234,571,3);
                read_run(32,1280,1);
            end
            for (i=0;i<128;i=i+1) access(0,'h30000000,2,'hab34cdef,0);
        join
`endif
        if (refs<60) $fatal(1,"too few refreshes");
        $display("PASS SDRAM arbitration, masks, decode, refresh. max interval %d clocks",maxgap);
        $finish;
    end
endmodule
