// Shared GAP / spatial SUM / scaled MEAN. Keep the legacy GAP interface
// timing (8 divide iterations) unless the reduction needs fractional bits.
module tn_gap (
    input wire clk, clear, accumulate, div_start, div_step, div_finish,
    input wire [3:0] last_group, read_group,
    input wire [31:0] rdata,
    input wire [15:0] ipix,
    input wire signed [7:0] zx, zy,
    input wire [19:0] reduction,
    input wire extended,
    input wire [1:0] lane,
    output wire div_last,
    output reg [7:0] gap_byte
);
    // Accumulate raw two's complement samples. 224*224*128 < 2^23.
    reg first;
    reg [3:0] group_no;
    wire [3:0] at=div_start ? read_group : group_no;
    wire [23:0] sums[0:3];
    always @(posedge clk) begin
        if (clear) begin first<=1; group_no<=0; end
        else if (accumulate) begin
            if (group_no==last_group) begin group_no<=0; first<=0; end
            else group_no<=group_no+1'b1;
        end
    end
    genvar i;
    for (i=0;i<4;i=i+1) begin: partial
        reg [23:0] memory[0:15];
        wire [7:0] sample=rdata[8*i+:8];
        assign sums[i]=memory[at];
        always @(posedge clk) if (accumulate)
            memory[group_no]<=(first ? 24'd0 : sums[i])+{{16{sample[7]}},sample};
    end

    // Load once before the first ACK. D12[15:0]=divisor, [18:16]=left
    // shift, [19]=ties toward +infinity. Legacy GAP rounds away from zx.
    reg [15:0] divisor;
    reg [2:0] shift;
    reg [7:0] zero;
    always @(posedge clk) if (clear) begin
        divisor<=extended ? reduction[15:0] : ipix;
        shift<=extended ? reduction[18:16] : 3'd0;
        zero<=extended && reduction[19] ? 8'd0 : zx^8'h80;
    end

    // Divide S if nonnegative, ~S otherwise. For S<0 the true floor
    // quotient is ~q and its remainder is D-1-r. Appending ones instead
    // of zeros computes ~(S<<shift) exactly without a barrel shifter.
    reg sign_bit, overflow;
    reg [7:0] quotient;
    reg [3:0] div_left;
    reg [15:0] remainder;
    wire [23:0] sum=sums[lane];
    wire append_sign=div_finish || div_left<={1'b0,shift};
    wire [16:0] trial={remainder,append_sign ? sign_bit : quotient[7]};
    wire [17:0] delta={1'b0,trial}-{2'd0,divisor};
    wire take=!delta[17];
    wire [7:0] floor_code=quotient^{8{sign_bit}};
    // At finish delta is 2*r-D for nonnegative S, 2*r+1-D otherwise.
    // A negative exact tie thus has delta==-1; a positive tie has delta==0.
    wire non_tie=sign_bit ? !(&delta[16:0]) : |delta[16:0];
    wire round_up=(take ^ sign_bit) && (non_tie || (floor_code^8'h80)>=zero);
    assign div_last=div_left==1;
    always @(posedge clk) begin
        if (div_start) begin
            sign_bit<=sum[23];
            {remainder,quotient}<=sum^{24{sum[23]}};
            div_left<={1'b1,shift};
            overflow<=0;
        end else if (div_step) begin
            remainder<=take ? delta[15:0] : trial[15:0];
            quotient<={quotient[6:0],take};
            div_left<=div_left-1'b1;
            if (div_left[3] && take) overflow<=1;
        end
        if (div_finish) begin
            if (overflow) gap_byte<=sign_bit ? 8'h80 : 8'h7f;
            else if (floor_code==8'h7f && round_up) gap_byte<=8'h7f;
            else gap_byte<=floor_code+{7'd0,round_up};
        end
    end
endmodule
