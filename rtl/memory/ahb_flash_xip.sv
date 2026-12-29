// Read-only AHB-Lite slave. SPI mode 0, opcode 03h, 24 address bits.
// CPU 0x10000000..0x103fffff maps to U2 0x400000..0x7fffff.
module ahb_flash_xip (
    input  wire hclk, hreset_n, hsel, hwrite, hready,
    input  wire [31:0] haddr,
    input  wire [1:0] htrans,
    output wire [31:0] hrdata,
    output wire hreadyout, hresp,
    output logic flash_clk, flash_cs_n,
    output wire flash_mosi,
    input  wire flash_miso
);
    logic [31:0] shift;
    logic [5:0] bit_num;
    logic err_first, err_last;
    wire accept = hsel && htrans[1] && hready;
    assign hreadyout = flash_cs_n && !err_first;
    assign hresp = err_first || err_last;
    assign flash_mosi = !bit_num[5] && !flash_cs_n && shift[31];
    // Lowest address byte arrives first, MSB first within each byte.
    assign hrdata = {shift[7:0], shift[15:8], shift[23:16], shift[31:24]};

    always_ff @(posedge hclk or negedge hreset_n) begin
        if (!hreset_n) begin
            flash_cs_n <= 1;
            flash_clk <= 0;
            shift <= 0;
            bit_num <= 0;
            err_first <= 0;
            err_last <= 0;
        end else begin
            // Two-cycle ERROR for writes, without asserting chip select.
            err_first <= accept && hwrite;
            err_last <= err_first;
            if (accept && !hwrite) begin
                shift <= {8'h03, 2'b01, haddr[21:2], 2'b00};
                bit_num <= 0;
                flash_cs_n <= 0;
            end else if (!flash_cs_n) begin
                flash_clk <= !flash_clk;
                if (flash_clk) begin
                    // Change MOSI on falling edges during the command.
                    if (!bit_num[5]) shift <= {shift[30:0], 1'b0};
                    if (bit_num == 63) flash_cs_n <= 1;
                    bit_num <= bit_num + 1'b1;
                end else if (bit_num[5]) begin
                    // Sample data on rising edges during the response.
                    shift <= {shift[30:0], flash_miso};
                end
            end
        end
    end
endmodule
