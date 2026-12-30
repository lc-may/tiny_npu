// Standalone integer oracles for the narrowed P6 datapaths.
module tb_p6_math;
    reg qclk=0, rst_n=0, issue=0, bypass;
    reg signed [31:0] value, bias, vector_value;
    reg [30:0] mul;
    reg [4:0] shift;
    reg [3:0] tag;
    wire valid;
    wire [3:0] out_tag;
    wire signed [31:0] scaled;
    tn_quant quant(.clk(qclk), .rst_n(rst_n), .issue(issue), .tag(tag),
        .value(value), .bias(bias), .bypass_bias(bypass), .vector_value(vector_value),
        .multiplier(mul), .shift(shift), .valid(valid), .out_tag(out_tag), .scaled(scaled));

    // Back-to-back requests with occasional bubbles. Check latency as well as
    // data so no missing or duplicated result can slip through a tag wrap.
    integer sent=0, received=0, expected[0:15];
    reg [4:0] pending=0;
    task qtick;
        begin
            pending={pending[3:0],issue};
            #1 qclk=1; #1 qclk=0;
            if (valid!==pending[4]) $fatal(1,"quant valid at %0d",sent);
            if (valid) begin
                if (scaled!==expected[received%16] || out_tag!==received[3:0])
                    $fatal(1,"quant %0d expected %0d got %0d tag %0d",
                           received,expected[received%16],scaled,out_tag);
                received=received+1;
            end
        end
    endtask

    task quant_case(input integer x,m,s);
        reg signed [63:0] product, divisor, magnitude, rounded;
        begin
            product=x*m;
            divisor=64'sd1<<<s;
            magnitude=product<0 ? -product : product;
            rounded=(magnitude+divisor/2)/divisor;
            if (product<0) rounded=-rounded;
            if (rounded>2147483647) rounded=2147483647;
            if (rounded< -64'sd2147483648) rounded=-64'sd2147483648;
            expected[sent%16]=rounded;
            bypass=sent[0]; vector_value=x;
            bias=bypass ? 31 : (x>0 ? 1 : 0);
            value=bypass ? 10 : x-bias;
            tag=sent; mul=m; shift=s; issue=1; qtick();
            sent=sent+1;
            if (sent%13==0) begin issue=0; qtick(); end
        end
    endtask

    reg gclk=0, clear=0, accumulate=0, div_start=0, div_step=0, div_finish=0;
    reg [3:0] last_group, read_group;
    reg [31:0] rdata;
    reg [15:0] ipix;
    reg [1:0] lane;
    reg signed [7:0] zx;
    wire div_last;
    wire [7:0] gap_byte;
    tn_gap gap(.clk(gclk), .clear(clear), .accumulate(accumulate), .div_start(div_start),
        .div_step(div_step), .div_finish(div_finish), .last_group(last_group),
        .read_group(read_group), .rdata(rdata), .ipix(ipix), .zx(zx), .zy(zx),
        .lane(lane), .div_last(div_last), .gap_byte(gap_byte));

    task gtick;
        begin #1 gclk=1; #1 gclk=0; end
    endtask

    integer seed=616, gap_count=0;
    localparam HIGH=-1, LOW=-2, RANDOM=-3;
    task gap_case(input integer groups,pixels,z,pattern);
        integer p,g,l,sums[0:15][0:3],result;
        reg signed [7:0] sample;
        begin
            last_group=groups-1; ipix=pixels; zx=z; clear=1; gtick(); clear=0;
            accumulate=1;
            for (p=0;p<pixels;p=p+1)
                for (g=0;g<groups;g=g+1) begin
                    for (l=0;l<4;l=l+1) begin
                        case (pattern)
                            HIGH: sample=127;
                            LOW: sample=-128;
                            RANDOM: sample=$random(seed);
                            default: sample=pattern+l+p;
                        endcase
                        rdata[l*8+:8]=sample;
                        sums[g][l]=(p==0 ? 0 : sums[g][l])+sample-z;
                    end
                    gtick();
                end
            accumulate=0;
            for (g=0;g<groups;g=g+1)
                for (l=0;l<4;l=l+1) begin
                    read_group=g; lane=l; div_start=1; gtick(); div_start=0;
                    div_step=1;
                    repeat (7) begin
                        if (div_last!==0) $fatal(1,"early GAP div_last");
                        gtick();
                    end
                    if (div_last!==1) $fatal(1,"missing GAP div_last");
                    gtick(); div_step=0; div_finish=1; gtick(); div_finish=0;
                    result=sums[g][l];
                    if (result<0) result=z-((-result+pixels/2)/pixels);
                    else result=z+((result+pixels/2)/pixels);
                    if (gap_byte!==result[7:0])
                        $fatal(1,"GAP %0d:%0d n=%0d zx=%0d expected %0d got %0d",
                               g,l,pixels,z,result,$signed(gap_byte));
                    gap_count=gap_count+1;
                end
        end
    endtask

    reg mclk=0, mac_clear=0, mac_valid=0;
    reg [127:0] px;
    reg [31:0] weights;
    reg [3:0] sel;
    wire signed [31:0] acc;
    tn_mac mac(.clk(mclk), .clear(mac_clear), .valid(mac_valid), .dw(1'b0),
        .channel(2'b0), .zx(zx), .pixels(px), .weights(weights), .weights_odd(weights),
        .sel(sel), .result(acc));

    task mac_case(input integer sample,z,w);
        integer k,result;
        begin
            zx=z; px={16{sample[7:0]}}; weights={4{w[7:0]}};
            mac_clear=1; #1 mclk=1; #1 mclk=0; mac_clear=0;
            mac_valid=1;
            repeat (5760) begin #1 mclk=1; #1 mclk=0; end
            mac_valid=0;
            repeat (3) begin #1 mclk=1; #1 mclk=0; end
            result=(sample-z)*w*11520;
            for (k=0;k<16;k=k+1) begin
                sel=k; #1;
                if (acc!==result) $fatal(1,"MAC %0d expected %0d got %0d",k,result,acc);
            end
        end
    endtask

    localparam [19*32-1:0] X={32'h80000000,32'h80000001,-32'd65536,-32'd32767,
        -32'd255,-32'd128,-32'd3,-32'd2,-32'd1,32'd0,32'd1,32'd2,32'd3,
        32'd127,32'd255,32'd32767,32'd65536,32'h7ffffffe,32'h7fffffff};
    localparam [10*32-1:0] M={32'd0,32'd1,32'd2,32'd3,32'd7,32'd1048576,
        32'd65537,32'h40000000,32'h7ffffffe,32'h7fffffff};
    integer i,j,s,x,m;
    initial begin
        qtick(); rst_n=1;
        for (s=0;s<32;s=s+1)
            for (i=0;i<19;i=i+1)
                for (j=0;j<10;j=j+1) quant_case(X[i*32+:32],M[j*32+:32],s);
        for (i=0;i<15000;i=i+1) begin
            x=$random(seed); m=$random(seed)&32'h7fffffff;
            s=$random(seed)&31; m=m>>($random(seed)&31);
            quant_case(x,m,s);
        end
        issue=0; repeat (5) qtick();
        if (received!=sent) $fatal(1,"missing quant results");
        $display("PASS quant: %0d outputs",received);

        gap_case(1,224*224,-128,HIGH);
        gap_case(1,224*224,127,LOW);
        gap_case(1,224*224,5,RANDOM);
        for (j=1;j<=16;j=j+1) gap_case(j,j*7,j*10-64,RANDOM);
        // All adjacent signed INT8 pairs and all input zero points.
        for (j=-128;j<128;j=j+1)
            for (i=0;i<256;i=i+4) gap_case(1,2,j,i);
        $display("PASS GAP: %0d outputs",gap_count);
        mac_case(127,-128,-128); mac_case(-128,127,-128);
        mac_case(127,-128,127); mac_case(-128,127,127);
        $display("PASS MAC: 64 outputs at K=11520");
        $finish;
    end
endmodule
