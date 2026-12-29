module tb;
    reg clk=0, rst_n=0, sel=0, en=0, wr=0;
    reg [11:0] addr=0;
    reg [31:0] wd=0;
    wire [3:0] strb=15;
    wire [31:0] rd;
    apb_mac_probe dut (.*);
    always #5 clk=~clk;
    integer gold[0:15];
    task put(input [11:0] offset, input [31:0] data);
        begin
            @(negedge clk); sel=1; en=0; wr=1; addr=offset; wd=data;
            @(negedge clk); en=1;
            @(negedge clk); sel=0; en=0; wr=0;
        end
    endtask
    function integer aval(input integer k, r);
        aval = (17*k+83*r)%256 - 128;
    endfunction
    function integer bval(input integer k, c);
        bval = 127 - (31*k+97*c)%256;
    endfunction
    task test(input integer bank, count);
        integer k,r,c;
        reg [31:0] d;
        begin
            for(k=0;k<16;k=k+1) gold[k]=0;
            put(4,bank<<11);
            for(k=0;k<count;k=k+1) begin
                for(r=0;r<4;r=r+1) d[r*8+:8]=aval(k,r);
                put(8,d);
                for(r=0;r<4;r=r+1)
                    for(c=0;c<4;c=c+1)
                        gold[4*r+c]=gold[4*r+c]+aval(k,r)*bval(k,c);
            end
            put(4,bank<<11);
            for(k=0;k<count;k=k+1) begin
                for(c=0;c<4;c=c+1) d[c*8+:8]=bval(k,c);
                put(12,d);
            end
            put(0,(bank<<11)|(count-1));
            if (rd!==1) $fatal(1,"No busy");
            while (rd==1) @(negedge clk);
            for(k=0;k<16;k=k+1) begin
                addr=64+4*k; #1;
                if ($signed(rd)!==gold[k]) $fatal(1,"Mismatch K=%0d element=%0d",count,k);
            end
            $display("PASS 4x4 bank=%0d K=%0d",bank,count);
        end
    endtask
    initial begin
        repeat(4) @(negedge clk);
        rst_n=1;
        test(0,1); test(1,2048); test(0,27); test(1,1280);
        $finish;
    end
    initial #1000000 $fatal(1,"timeout");
endmodule
