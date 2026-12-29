// Exercise hardware and portable multiplier implementations with the same
// clear, valid and final drain cycles. No packed-byte zero point wraparound.
`timescale 1ns/1ps
module tb_tn_mac;
`ifdef SYNTHESIS
    GSR GSR(.GSRI(1'b1));
`endif
    reg clk=0, clear=0, valid=0, dw=0;
    reg [1:0] channel=0;
    reg signed [7:0] zx=0;
    reg [127:0] pixels=0;
    reg [31:0] weights=0;
`ifdef TN_MAC32
    reg [31:0] weights_odd=0;
`endif
    reg [3:0] sel=0;
    wire signed [31:0] result;
    tn_mac dut(.*);
    always #10 clk=~clk;
    integer gold[0:15];
    integer i,j,k,pass,vec;
    initial begin
        repeat(12) @(negedge clk);
        for(pass=0;pass<6;pass=pass+1) begin
            dw=(pass>=4);
            zx=(pass%2==0)?-128:127;
            clear=1;
            for(i=0;i<16;i=i+1) gold[i]=0;
            @(negedge clk); clear=0;
            @(negedge clk);
            for(k=0;k<8;k=k+1) begin
                channel=k%4; valid=1;
`ifdef TN_MAC32
                // PW reads (0,1) and (2,3), spatial kernels disable tap 2.
                channel=(k%2)*2;
`endif
                for(i=0;i<16;i=i+1)
                    pixels[i*8+:8]=(pass==0)?127:(pass==1)?-128:$random;
                for(j=0;j<4;j=j+1) begin
                    weights[j*8+:8]=(pass<2)?((k==0)?127:0):$random;
`ifdef TN_MAC32
                    weights_odd[j*8+:8]=dw ? 0 : (pass<2 ? (k==0 ? 127:0) : $random);
`endif
                    for(i=0;i<4;i=i+1) begin
                        vec=$signed(pixels[(i*4+(dw?j:channel))*8+:8]);
                        gold[i*4+j]=gold[i*4+j]+(vec-$signed(zx))*$signed(weights[j*8+:8]);
`ifdef TN_MAC32
                        vec=$signed(pixels[(i*4+channel+1)*8+:8]);
                        gold[i*4+j]=gold[i*4+j]+(vec-$signed(zx))*$signed(weights_odd[j*8+:8]);
`endif
                    end
                end
                @(negedge clk);
            end
            valid=0;
            @(negedge clk);
`ifdef TN_MAC32
            @(negedge clk);
`endif
            for(i=0;i<16;i=i+1) begin
                sel=i; #1;
                if (result!==gold[i]) $fatal(1,"pass=%0d cell=%0d got=%0d want=%0d",pass,i,result,gold[i]);
            end
            @(negedge clk);
        end
        $display("PASS first product, signed extremes, PW and DW: 96 sums");
        $finish;
    end
endmodule
