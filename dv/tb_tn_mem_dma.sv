// Stress the DMA queues independently of SDRAM timing. A delayed target
// provides backpressure on both command and response channels.
`timescale 1ns/1ps
module tb_tn_mem_dma;
    reg clk=0, rst_n=0, go=0;
    always #5 clk=~clk;
    reg [511:0] desc=0;
    reg [18:0] vector_words=0;
    reg request_valid=0, request_write=0;
    reg [20:0] request_word;
    reg [10:0] request_count=1;
    reg [9:0] request_stride=1;
    reg [31:0] data_wdata;
    wire request_ready, drained, posted_ack, response_done, read_ready, write_ready;
    wire [31:0] response_data;
    wire dma_valid, dma_write;
    wire [20:0] dma_word;
    wire [10:0] dma_count;
    wire [9:0] dma_stride;
    wire [31:0] dma_wdata;
    reg dma_ready=0, dma_done=0, block_target=1;
    reg [31:0] dma_rdata;
    tn_mem_dma dut(.*);

    integer count=0, n=0, writes=0, reads=0, requests=0;
    integer ptr, step;
    reg write_active=0, stalled=0, overlap=0;
    reg [74:0] held;
    wire [74:0] command={dma_write,dma_word,dma_count,dma_stride,dma_write ? dma_wdata : 32'd0};
    reg [15:0] lfsr=16'h3581;
    always @(negedge clk) begin
        lfsr={lfsr[14:0],lfsr[15]^lfsr[13]^lfsr[12]^lfsr[10]};
        dma_ready=!block_target && !count && lfsr[0];
        dma_done=count!=0 && lfsr[2];
        dma_rdata=ptr;
    end
    always @(posedge clk) if (rst_n) begin
        n=n+1;
        if (n>10000) $fatal(1,"DMA timeout");
        if (stalled && (!dma_valid || held!==command)) $fatal(1,"unstable command");
        stalled=dma_valid && !dma_ready;
        held=command;
        if (count && drained) $fatal(1,"early retirement");
        if (dma_valid && dma_ready) begin
            if (count || dma_count==0) $fatal(1,"bad command");
            ptr=dma_word; step=dma_stride; count=dma_count; write_active=dma_write;
            if (dma_write) begin
                if (ptr!=4096+writes || dma_wdata!==32'hface0000+writes || count!=1)
                    $fatal(1,"reordered write");
                writes=writes+1;
            end else begin
                requests=requests+1;
                reads=reads+count;
            end
        end
        if (dma_done) begin
            count=count-1;
            ptr=ptr+step;
        end
        if (dut.take && !write_active && count && dut.tag[1]!=dut.consumer) overlap=1;
    end
    task automatic transfer(input bit wr, input integer addr);
        begin
            request_valid=1; request_write=wr; request_word=addr;
            data_wdata=32'hface0000+addr-4096;
            @(posedge clk);
            while (!request_ready) @(posedge clk);
            @(negedge clk);
            request_valid=0;
            if (wr) begin
                if (!posted_ack) $fatal(1,"missing posted ack");
            end else begin
                while (!response_done) @(negedge clk);
                if (response_data!==addr) $fatal(1,"expected %d, got %d",addr,response_data);
            end
        end
    endtask
    integer i;
    initial begin
        repeat(3) @(negedge clk);
        rst_n=1; go=1;
        // Fill the entire posted FIFO. A subsequent ordinary read must
        // remain behind all eight stores, including their physical acks.
        for (i=0;i<8;i=i+1) transfer(1,4096+i);
        if (request_ready || drained) $fatal(1,"write FIFO did not fill");
        block_target=0;
        transfer(0,123);
        if (writes!=8 || !drained) $fatal(1,"ordinary read fence");
        go=0;
        @(negedge clk);
        // Block grants until both ping-pong banks are reserved. 35 words
        // require four full pairs of bursts and a three-word tail.
        go=1; desc[7:0]=4; desc[34+:21]=128; desc[66+:21]=2048;
        vector_words=35; block_target=1;
        fork
            begin
                repeat (12) @(negedge clk);
                if (!dut.read_full || dut.reserved!=3) $fatal(1,"read queue did not fill");
                block_target=0;
            end
            begin
                for (i=0;i<35;i=i+1) begin
                    transfer(0,128+i);
                    transfer(0,2048+i);
                    repeat(3) @(negedge clk);
                    transfer(1,4096+8+i);
                end
            end
        join
        while (!drained) @(negedge clk);
        if (!overlap || reads!=71 || requests!=11 || writes!=43 || dut.reserved!=0)
            $fatal(1,"incorrect prefetch or traffic");
        $display("PASS P1 read/write FIFO backpressure, fencing, ping-pong overlap and tail");
        $finish;
    end
endmodule
