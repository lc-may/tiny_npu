// ==============================================================================
// Module: fpga_top
// Description: Tang Nano 20K board wrapper around soc_top. The bus master is Ibex,
//              or ahb_selftest_master when USE_IBEX is 0. The self-test also needs
//              BOOT_HEX_FILE set to "../selftest_rom.hex".
//
// Buttons S1 and S2 are active high on this board: each connects 3V3 to a net with
// a 1 k pull-down, so an unpressed button reads 0 (schematic rev 3921).
// ==============================================================================

module fpga_top #(
    // Gowin resolves this path from the project folder, fpga/build/. A wrong path is
    // only a warning (EX3988) and leaves the ROM empty, so check the build log.
`ifdef TANG_XIP
    parameter BOOT_HEX_FILE = "../../sdk/out/boot.hex",
`elsif TANG_NPU
    parameter BOOT_HEX_FILE = "../../sdk/out/boot_uart.hex",
`else
    parameter BOOT_HEX_FILE = "../../sdk/out/firmware.hex",
`endif
    parameter USE_IBEX      = 1,
    parameter POR_BITS      = 16, // Power-on reset lasts 2^POR_BITS cycles
    parameter HEARTBEAT_BIT = 23
)(
    input  wire       clk_27m,
    input  wire       btn_s1,   // Reset
    input  wire       btn_s2,

    output wire       uart_tx,
    input  wire       uart_rx,
`ifdef TANG_XIP
    output wire flash_clk, flash_cs_n, flash_mosi,
    input  wire flash_miso,
    output wire flash_wp_n, flash_hold_n,
`endif

`ifdef TANG_SDRAM
    output wire O_sdram_clk, O_sdram_cke, O_sdram_cs_n,
    output wire O_sdram_cas_n, O_sdram_ras_n, O_sdram_wen_n,
    output wire [10:0] O_sdram_addr,
    output wire [1:0] O_sdram_ba,
    output wire [3:0] O_sdram_dqm,
    inout wire [31:0] IO_sdram_dq,
`endif
    output wire       spi_sck,
    output wire       spi_mosi,
    input  wire       spi_miso,
    output wire       spi_cs_n, // Only CS0 has a pin

    output wire [5:0] led
);

`ifdef TANG_SDRAM
    wire sys_clk, clk_sdram, pll_lock;
`ifdef TANG_NPU
    wire npu_clk;
    Gowin_rPLL_nes u_pll (.clkin(clk_27m), .reset(1'b0), .lock(pll_lock),
                          .clkout(npu_clk), .clkcpu(sys_clk), .clkoutp(clk_sdram));
`else
    Gowin_rPLL_nes u_pll (.clkin(clk_27m), .reset(1'b0), .lock(pll_lock),
                          .clkout(sys_clk), .clkoutp(clk_sdram));
`endif
`else
    wire sys_clk = clk_27m;
    wire pll_lock = 1'b1;
`endif
    // The board has no dedicated reset pin, so a counter provides the first reset.
    reg [POR_BITS:0] por_cnt = {(POR_BITS + 1){1'b0}};
    wire             por_done = por_cnt[POR_BITS];

    always @(posedge sys_clk) begin
        if (!pll_lock) por_cnt <= 0;
        else if (!por_done) begin
            por_cnt <= por_cnt + 1'b1;
        end
    end

    // Assert reset asynchronously, release it synchronously.
    wire      reset_req_n = por_done && pll_lock && !btn_s1;
    reg [1:0] rst_sync = 2'b00;

    always @(posedge sys_clk or negedge reset_req_n) begin
        if (!reset_req_n) begin
            rst_sync <= 2'b00;
        end else begin
            rst_sync <= {rst_sync[0], 1'b1};
        end
    end

    // S2 is asynchronous to the bus clock.
    reg [1:0] s2_sync = 2'b00;

    always @(posedge sys_clk) begin
        s2_sync <= {s2_sync[0], btn_s2};
    end

    wire [7:0] spi_cs_n_all;
    assign spi_cs_n = spi_cs_n_all[0];
`ifdef TANG_XIP
    assign flash_wp_n = 1'b1;
    assign flash_hold_n = 1'b1;
`endif

    soc_top #(
        .BOOT_HEX_FILE       (BOOT_HEX_FILE),
        .USE_SELFTEST_MASTER (USE_IBEX == 0),
        .USE_IBEX            (USE_IBEX),
        .HEARTBEAT_BIT       (HEARTBEAT_BIT)
    ) u_soc (
        .clk_27m  (sys_clk),
`ifdef TANG_NPU
        .npu_clk(npu_clk),
`endif
`ifdef TANG_SDRAM
        .clk_sdram(clk_sdram),
        .O_sdram_clk(O_sdram_clk), .O_sdram_cke(O_sdram_cke),
        .O_sdram_cs_n(O_sdram_cs_n), .O_sdram_cas_n(O_sdram_cas_n),
        .O_sdram_ras_n(O_sdram_ras_n), .O_sdram_wen_n(O_sdram_wen_n),
        .O_sdram_addr(O_sdram_addr), .O_sdram_ba(O_sdram_ba),
        .O_sdram_dqm(O_sdram_dqm), .IO_sdram_dq(IO_sdram_dq),
`endif
        .rst_n    (rst_sync[1]),
        .ext_haddr  (32'h0),
        .ext_htrans (2'b00),
        .ext_hwrite (1'b0),
        .ext_hsize  (3'b000),
        .ext_hwdata (32'h0),
        .btn_s2   (s2_sync[1]),
        .uart_tx  (uart_tx),
        .uart_rx  (uart_rx),
`ifdef TANG_XIP
        .flash_clk  (flash_clk),
        .flash_cs_n (flash_cs_n),
        .flash_mosi (flash_mosi),
        .flash_miso (flash_miso),
`endif
        .spi_sck  (spi_sck),
        .spi_mosi (spi_mosi),
        .spi_miso (spi_miso),
        .spi_cs_n (spi_cs_n_all),
        .led      (led)
    );

endmodule
