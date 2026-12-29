// AHB address/data phases and APB wait states across a 2:1 clock boundary.
`timescale 1ns/1ps
module tb_tn_bridge;
    reg clk=0, fast=0, rst_n=0;
    always #18 clk=~clk;
    always #9 fast=~fast;
    reg hsel=0,hwrite=0,psel=0,penable=0,pwrite=0;
    reg [1:0] htrans=0;
    reg [2:0] hsize=2;
    reg [22:0] haddr=0;
    reg [31:0] hwdata=0,pwdata=0;
    reg [3:0] pstrb=15;
    reg [11:0] paddr=0;
    wire hreadyout,hresp,pready,start_mem,start_apb,wr;
    wire [31:0] cpu_data,data;
    wire [22:0] addr;
    wire [3:0] strb;
    wire [2:0] size;
    reg [31:0] mem_data,csr_data;
    reg [4:0] delay_count=0;
    wire mem_ready=delay_count==0;
    reg mem_err=0;
    tn_bridge dut(.fast_rst_n(rst_n), .hready(hreadyout), .*);
    integer requests=0;
    always @(posedge fast) begin
        if (start_mem) begin
            delay_count<=1+requests%19;
            mem_err<=size>2;
            requests<=requests+1;
            if (wr) mem_data<=data;
        end else if (delay_count) delay_count<=delay_count-1;
        if (start_apb) begin
            requests<=requests+1;
            if (wr) csr_data<=data;
            if (addr!=12'h028 || strb!=15) $fatal(1,"APB payload");
        end
    end
    task automatic transfer(input integer p, input integer w, input integer bad, input [31:0] value);
        integer before_req,errors;
        begin
            before_req=requests; errors=0;
            @(negedge clk); hsel=!p; htrans=2; hwrite=w; hsize=bad ? 4 : 2;
            psel=p; paddr=12'h028; pwrite=w;
            @(negedge clk); hsel=0; htrans=0; penable=p;
            hwdata=value; pwdata=value;
            while (!(p ? pready : hreadyout)) begin
                if (hresp) errors=errors+1;
                @(negedge clk);
            end
            if (errors!=bad || hresp!=bad || requests!=before_req+1) $fatal(1,"handshake");
            if (!w && !bad && cpu_data!==value) $fatal(1,"readback");
            @(negedge clk); psel=0; penable=0;
        end
    endtask
    integer i;
    initial begin
        repeat(5) @(negedge clk); rst_n=1;
        for (i=0;i<40;i=i+1) begin
            transfer(0,1,0,i+10); transfer(1,1,0,~i);
            transfer(0,0,0,i+10); transfer(1,0,0,~i);
            transfer(0,0,1,0);
        end
        $display("PASS dual-clock bridge: %0d transactions",requests);
        $finish;
    end
    initial #500000 $fatal(1,"bridge timeout");
endmodule
