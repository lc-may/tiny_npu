// ==============================================================================
// Module: soc_top
// Description: Tang Nano 20K RISC-V SoC Top-Level
// ==============================================================================

module soc_top #(
    parameter BOOT_HEX_FILE = "",
    // Drives the cpu_* master port from ahb_selftest_master until the CPU is integrated.
    parameter USE_SELFTEST_MASTER = 0,
    // Drives the cpu_* master port from Ibex. Leave both at 0 for a test that forces cpu_*.
    parameter USE_IBEX = 0,
    parameter HEARTBEAT_BIT = 23
)(
    input  wire        clk_27m,
`ifdef TANG_NPU
    input wire npu_clk,
`endif
    input  wire        rst_n,

    // External AHB master, used only when neither Ibex nor the self-test master is
    // selected. Tests drive it through ports instead of force, which Verilator ignores.
    input  wire [31:0] ext_haddr,
    input  wire [1:0]  ext_htrans,
    input  wire        ext_hwrite,
    input  wire [2:0]  ext_hsize,
    input  wire [31:0] ext_hwdata,

    // Pushbutton input
    input  wire        btn_s2,

    // UART Serial
    output wire        uart_tx,
    input  wire        uart_rx,
`ifdef TANG_XIP
    output wire flash_clk, flash_cs_n, flash_mosi,
    input  wire flash_miso,
`endif

`ifdef TANG_SDRAM
    input  wire clk_sdram,
    output wire O_sdram_clk, O_sdram_cke, O_sdram_cs_n,
    output wire O_sdram_cas_n, O_sdram_ras_n, O_sdram_wen_n,
    output wire [10:0] O_sdram_addr,
    output wire [1:0] O_sdram_ba,
    output wire [3:0] O_sdram_dqm,
    inout wire [31:0] IO_sdram_dq,
`endif
    // SPI Master
    output wire        spi_sck,
    output wire        spi_mosi,
    input  wire        spi_miso,
    output wire [7:0]  spi_cs_n,

    // On-board LEDs
    output wire [5:0]  led
);

    wire clk = clk_27m;
    wire rst_sys_n = rst_n;

    // --------------------------------------------------------------------------
    // AHB Master Interface (From CPU)
    // --------------------------------------------------------------------------
    wire [31:0] cpu_haddr;
    wire [1:0]  cpu_htrans;
    wire        cpu_hwrite;
    wire [2:0]  cpu_hsize;
    wire [2:0]  cpu_hburst;
    wire [3:0]  cpu_hprot;
    wire [31:0] cpu_hwdata;
    wire [31:0] cpu_hrdata;
    wire        cpu_hready;
    wire        cpu_hresp;

    // Interrupts to the CPU: both are levels that their source clears.
    wire        irq_timer;  // apb_timer: mtime >= mtimecmp while enabled
    wire        uart_irq;   // apb_uart: RX_VALID or TX_EMPTY, each with its enable

    generate
        if (USE_SELFTEST_MASTER != 0) begin : g_selftest
            ahb_selftest_master #(
                .HEARTBEAT_BIT (HEARTBEAT_BIT)
            ) u_selftest (
                .hclk     (clk),
                .hreset_n (rst_sys_n),
                .haddr    (cpu_haddr),
                .htrans   (cpu_htrans),
                .hwrite   (cpu_hwrite),
                .hsize    (cpu_hsize),
                .hwdata   (cpu_hwdata),
                .hrdata   (cpu_hrdata),
                .hready   (cpu_hready),
                .hresp    (cpu_hresp)
            );
        end else if (USE_IBEX != 0) begin : g_ibex
            ibex_ahb_cpu u_cpu (
                .clk_i    (clk),
                .rst_ni   (rst_sys_n),
                .haddr    (cpu_haddr),
                .htrans   (cpu_htrans),
                .hwrite   (cpu_hwrite),
                .hsize    (cpu_hsize),
                .hwdata   (cpu_hwdata),
                .hrdata   (cpu_hrdata),
                .hready   (cpu_hready),
                .hresp    (cpu_hresp),
                .irq_timer (irq_timer),
                .irq_uart  (uart_irq)
            );
        end else begin : g_ext
            assign cpu_haddr  = ext_haddr;
            assign cpu_htrans = ext_htrans;
            assign cpu_hwrite = ext_hwrite;
            assign cpu_hsize  = ext_hsize;
            assign cpu_hwdata = ext_hwdata;
        end
    endgenerate

    // --------------------------------------------------------------------------
    // AHB Slaves
    // --------------------------------------------------------------------------
    // Slave 0: Instruction ROM
    wire        imem_hsel;
    wire [31:0] imem_haddr;
    wire [1:0]  imem_htrans;
    wire        imem_hwrite;
    wire [2:0]  imem_hsize;
    wire [31:0] imem_hwdata;
    wire [31:0] imem_hrdata;
    wire        imem_hready;
    wire        imem_hresp;

    // Slave 1: Data SRAM
    wire        dmem_hsel;
    wire [31:0] dmem_haddr;
    wire [1:0]  dmem_htrans;
    wire        dmem_hwrite;
    wire [2:0]  dmem_hsize;
    wire [31:0] dmem_hwdata;
    wire [31:0] dmem_hrdata;
    wire        dmem_hready;
    wire        dmem_hresp;

    // Slave 2: AHB-to-APB Bridge
    wire        bridge_hsel;
    wire [31:0] bridge_haddr;
    wire [1:0]  bridge_htrans;
    wire        bridge_hwrite;
    wire [2:0]  bridge_hsize;
    wire [31:0] bridge_hwdata;
    wire [31:0] bridge_hrdata;
    wire        bridge_hready;
    wire        bridge_hresp;

    // --------------------------------------------------------------------------
    // AHB Interconnect Decoder
    // --------------------------------------------------------------------------
`ifdef TANG_SDRAM
    wire sd_sel, sd_ready, sd_err;
    wire [31:0] sd_rdata;
`ifdef TANG_NPU
    wire npu_req, npu_wr, npu_ready, npu_done, psel_npu;
    wire [20:0] npu_word;
    wire [31:0] npu_wdata, npu_rdata, prdata_npu;
    reg [1:0] fast_reset;
    always @(posedge npu_clk or negedge rst_sys_n)
        if (!rst_sys_n) fast_reset<=0;
        else fast_reset<={fast_reset[0],1'b1};
    wire fast_rst_n=fast_reset[1];
    wire start_mem, start_apb, mem_ready, mem_err, fast_wr, pready_npu;
    wire [22:0] fast_addr;
    wire [31:0] fast_data, mem_data;
    wire [3:0] fast_strb;
    wire [2:0] fast_size;
    wire [10:0] npu_count;
    wire [9:0] npu_stride;
`endif
    ahb_sdram u_sdram (
`ifdef TANG_NPU
        .clk(npu_clk), .rst_n(fast_rst_n), .clk_sdram(clk_sdram),
        .hsel(start_mem), .hready(1'b1), .hwrite(fast_wr), .htrans(2'b10),
        .hsize(fast_size), .haddr(fast_addr), .hwdata(fast_data),
        .hrdata(mem_data), .hreadyout(mem_ready), .hresp(mem_err),
        .dma_count(npu_count), .dma_stride(npu_stride),
`else
        .clk(clk), .rst_n(rst_sys_n), .clk_sdram(clk_sdram),
        .hsel(sd_sel), .hready(cpu_hready), .htrans(cpu_htrans),
        .hwrite(cpu_hwrite), .hsize(cpu_hsize), .haddr(cpu_haddr[22:0]),
        .hwdata(cpu_hwdata), .hrdata(sd_rdata), .hreadyout(sd_ready), .hresp(sd_err),
`endif
`ifdef TANG_NPU
        .dma_valid(npu_req), .dma_write(npu_wr), .dma_word(npu_word),
        .dma_wdata(npu_wdata), .dma_ready(npu_ready), .dma_done(npu_done),
        .dma_rdata(npu_rdata),
`else
        // No DMA master in the CPU build. The port accepts one word at a time.
        .dma_valid(1'b0), .dma_write(1'b0), .dma_word(21'd0), .dma_wdata(32'd0),
        .dma_ready(), .dma_done(), .dma_rdata(),
`endif
        .O_sdram_clk(O_sdram_clk), .O_sdram_cke(O_sdram_cke),
        .O_sdram_cs_n(O_sdram_cs_n), .O_sdram_cas_n(O_sdram_cas_n),
        .O_sdram_ras_n(O_sdram_ras_n), .O_sdram_wen_n(O_sdram_wen_n),
        .O_sdram_addr(O_sdram_addr), .O_sdram_ba(O_sdram_ba),
        .O_sdram_dqm(O_sdram_dqm), .IO_sdram_dq(IO_sdram_dq)
    );
`endif
    ahb_interconnect u_ahb_interconnect (
        .hclk       (clk),
        .hreset_n   (rst_sys_n),

        // CPU Master
        .s_haddr    (cpu_haddr),
        .s_htrans   (cpu_htrans),
        .s_hwrite   (cpu_hwrite),
        .s_hsize    (cpu_hsize),
        .s_hburst   (cpu_hburst),
        .s_hprot    (cpu_hprot),
        .s_hwdata   (cpu_hwdata),
        .s_hrdata   (cpu_hrdata),
        .s_hready   (cpu_hready),
        .s_hresp    (cpu_hresp),

        // Slave 0: IMEM
        .m0_hsel    (imem_hsel),
        .m0_haddr   (imem_haddr),
        .m0_htrans  (imem_htrans),
        .m0_hwrite  (imem_hwrite),
        .m0_hsize   (imem_hsize),
        .m0_hwdata  (imem_hwdata),
        .m0_hrdata  (imem_hrdata),
        .m0_hready  (imem_hready),
        .m0_hresp   (imem_hresp),

        // Slave 1: DMEM
        .m1_hsel    (dmem_hsel),
        .m1_haddr   (dmem_haddr),
        .m1_htrans  (dmem_htrans),
        .m1_hwrite  (dmem_hwrite),
        .m1_hsize   (dmem_hsize),
        .m1_hwdata  (dmem_hwdata),
        .m1_hrdata  (dmem_hrdata),
        .m1_hready  (dmem_hready),
        .m1_hresp   (dmem_hresp),

`ifdef TANG_SDRAM
        .m3_hsel(sd_sel), .m3_hrdata(sd_rdata), .m3_hready(sd_ready), .m3_hresp(sd_err),
`endif
        // Slave 2: Bridge
        .m2_hsel    (bridge_hsel),
        .m2_haddr   (bridge_haddr),
        .m2_htrans  (bridge_htrans),
        .m2_hwrite  (bridge_hwrite),
        .m2_hsize   (bridge_hsize),
        .m2_hwdata  (bridge_hwdata),
        .m2_hrdata  (bridge_hrdata),
        .m2_hready  (bridge_hready),
        .m2_hresp   (bridge_hresp)
    );

    // --------------------------------------------------------------------------
    // Instruction ROM (32 KB = 8192 words x 32-bit)
    // --------------------------------------------------------------------------
    wire [31:0] rom_data;
    wire rom_ready, rom_error;
`ifdef TANG_XIP
    // Slave 0 covers both the on-chip loader and the XIP window. Hold
    // the selected response throughout wait states, including pipelined reads.
    wire use_xip = imem_haddr[28];
    logic xip_q;
    always_ff @(posedge clk or negedge rst_sys_n) begin
        if (!rst_sys_n) xip_q <= 0;
        else if (cpu_hready) xip_q <= imem_hsel && use_xip;
    end
    wire [31:0] xip_data;
    wire xip_ready, xip_error;
    ahb_flash_xip u_xip (
        .flash_clk(flash_clk), .flash_cs_n(flash_cs_n),
        .flash_mosi(flash_mosi), .flash_miso(flash_miso),
        .hclk(clk), .hreset_n(rst_sys_n), .hsel(imem_hsel && use_xip),
        .haddr(imem_haddr), .htrans(imem_htrans), .hwrite(imem_hwrite),
        .hready(cpu_hready), .hrdata(xip_data),
        .hreadyout(xip_ready), .hresp(xip_error)
    );
    assign imem_hrdata = xip_q ? xip_data : rom_data;
    assign imem_hready = xip_q ? xip_ready : rom_ready;
    assign imem_hresp = xip_q ? xip_error : rom_error;
`else
    wire use_xip = 1'b0;
    assign imem_hrdata = rom_data;
    assign imem_hready = rom_ready;
    assign imem_hresp = rom_error;
`endif
    ahb_rom #(
        .ADDR_WIDTH (15),
        .HEX_FILE   (BOOT_HEX_FILE)
    ) u_rom (
        .hclk       (clk),
        .hreset_n   (rst_sys_n),
        .hsel       (imem_hsel && !use_xip),
        .haddr      (imem_haddr),
        .htrans     (imem_htrans),
        .hwrite     (imem_hwrite),
        .hready     (cpu_hready),
        .hrdata     (rom_data),
        .hreadyout  (rom_ready),
        .hresp      (rom_error)
    );

    // --------------------------------------------------------------------------
    // Data SRAM (32 KB = 8192 words x 32-bit)
    // --------------------------------------------------------------------------
    ahb_sram #(
        .ADDR_WIDTH (15)
    ) u_sram (
        .hclk       (clk),
        .hreset_n   (rst_sys_n),
        .hsel       (dmem_hsel),
        .haddr      (dmem_haddr),
        .htrans     (dmem_htrans),
        .hwrite     (dmem_hwrite),
        .hsize      (dmem_hsize),
        .hwdata     (dmem_hwdata),
        .hready     (cpu_hready),
        .hrdata     (dmem_hrdata),
        .hreadyout  (dmem_hready),
        .hresp      (dmem_hresp)
    );

    // --------------------------------------------------------------------------
    // APB Interconnect & Peripherals
    // --------------------------------------------------------------------------
    wire [31:0] apb_paddr;
    wire [31:0] apb_pwdata;
    wire        apb_pwrite;
    // The APB protection output is not used by any peripheral here.
    // verilator lint_off UNUSEDSIGNAL
    wire [2:0]  apb_pprot;
    // verilator lint_on UNUSEDSIGNAL
    wire [3:0]  apb_pstrb;
    wire        apb_penable;

    wire        psel_uart, pready_uart, pslverr_uart;
    wire [31:0] prdata_uart;

    wire        psel_spi, pready_spi, pslverr_spi;
    wire [31:0] prdata_spi;

    wire        psel_gpio, pready_gpio, pslverr_gpio;
    wire [31:0] prdata_gpio;

    wire        psel_timer, pready_timer, pslverr_timer;
    wire [31:0] prdata_timer;

`ifdef TANG_NPU
    tn_bridge u_fast_bridge (
        .clk(clk), .rst_n(rst_sys_n), .fast(npu_clk), .fast_rst_n(fast_rst_n),
        .hsel(sd_sel), .hready(cpu_hready), .hwrite(cpu_hwrite), .htrans(cpu_htrans),
        .hsize(cpu_hsize), .haddr(cpu_haddr[22:0]), .hwdata(cpu_hwdata),
        .hreadyout(sd_ready), .hresp(sd_err), .cpu_data(sd_rdata),
        .psel(psel_npu), .penable(apb_penable), .pwrite(apb_pwrite),
        .paddr(apb_paddr[11:0]), .pwdata(apb_pwdata), .pstrb(apb_pstrb),
        .pready(pready_npu), .start_mem(start_mem), .start_apb(start_apb),
        .addr(fast_addr), .wr(fast_wr), .data(fast_data), .strb(fast_strb),
        .size(fast_size), .mem_ready(mem_ready), .mem_err(mem_err),
        .mem_data(mem_data), .csr_data(prdata_npu)
    );
    apb_tiny_npu u_npu (
        .clk(npu_clk), .rst_n(fast_rst_n), .sel(start_apb), .en(start_apb),
        .wr(fast_wr), .addr(fast_addr[11:0]), .wd(fast_data), .strb(fast_strb),
        .dma_count(npu_count), .dma_stride(npu_stride),
        .rd(prdata_npu), .dma_valid(npu_req), .dma_write(npu_wr), .dma_word(npu_word),
        .dma_wdata(npu_wdata), .dma_ready(npu_ready), .dma_done(npu_done),
        .dma_rdata(npu_rdata)
    );
`endif
    ahb_to_apb_bridge u_bridge (
`ifdef TANG_NPU
        .psel_npu(psel_npu), .prdata_npu(sd_rdata), .pready_npu(pready_npu),
`endif
        .hclk         (clk),
        .hreset_n     (rst_sys_n),

        .hsel         (bridge_hsel),
        .haddr        (bridge_haddr),
        .htrans       (bridge_htrans),
        .hwrite       (bridge_hwrite),
        .hsize        (bridge_hsize),
        .hwdata       (bridge_hwdata),
        .hready_in    (cpu_hready),
        .hrdata       (bridge_hrdata),
        .hready       (bridge_hready),
        .hresp        (bridge_hresp),

        .paddr        (apb_paddr),
        .pwdata       (apb_pwdata),
        .pwrite       (apb_pwrite),
        .pprot        (apb_pprot),
        .pstrb        (apb_pstrb),
        .penable      (apb_penable),

        .psel_uart    (psel_uart),
        .prdata_uart  (prdata_uart),
        .pready_uart  (pready_uart),
        .pslverr_uart (pslverr_uart),

        .psel_spi     (psel_spi),
        .prdata_spi   (prdata_spi),
        .pready_spi   (pready_spi),
        .pslverr_spi  (pslverr_spi),

        .psel_gpio    (psel_gpio),
        .prdata_gpio  (prdata_gpio),
        .pready_gpio  (pready_gpio),
        .pslverr_gpio (pslverr_gpio),

        .psel_timer    (psel_timer),
        .prdata_timer  (prdata_timer),
        .pready_timer  (pready_timer),
        .pslverr_timer (pslverr_timer)
    );

    // Peripherals
    apb_uart #(
        .DEFAULT_BAUD_DIV(16'd234) // 27 MHz / 115200
    ) u_uart (
        .pclk         (clk),
        .preset_n     (rst_sys_n),
        .psel         (psel_uart),
        .penable      (apb_penable),
        .pwrite       (apb_pwrite),
        .paddr        (apb_paddr),
        .pwdata       (apb_pwdata),
        .pstrb        (apb_pstrb),
        .prdata       (prdata_uart),
        .pready       (pready_uart),
        .pslverr      (pslverr_uart),
        .uart_tx      (uart_tx),
        .uart_rx      (uart_rx),
        .uart_irq     (uart_irq)
    );

    apb_spi u_spi (
        .pclk         (clk),
        .preset_n     (rst_sys_n),
        .psel         (psel_spi),
        .penable      (apb_penable),
        .pwrite       (apb_pwrite),
        .paddr        (apb_paddr),
        .pwdata       (apb_pwdata),
        .pstrb        (apb_pstrb),
        .prdata       (prdata_spi),
        .pready       (pready_spi),
        .pslverr      (pslverr_spi),
        .spi_sck      (spi_sck),
        .spi_mosi     (spi_mosi),
        .spi_miso     (spi_miso),
        .spi_cs_n     (spi_cs_n)
    );

    apb_gpio u_gpio (
        .pclk         (clk),
        .preset_n     (rst_sys_n),
        .psel         (psel_gpio),
        .penable      (apb_penable),
        .pwrite       (apb_pwrite),
        .paddr        (apb_paddr),
        .pwdata       (apb_pwdata),
        .pstrb        (apb_pstrb),
        .prdata       (prdata_gpio),
        .pready       (pready_gpio),
        .pslverr      (pslverr_gpio),
        .gpio_out     (led),
        .gpio_in      ({btn_s2, rst_n})
    );

    apb_timer u_timer (
        .pclk         (clk),
        .preset_n     (rst_sys_n),
        .psel         (psel_timer),
        .penable      (apb_penable),
        .pwrite       (apb_pwrite),
        .paddr        (apb_paddr),
        .pwdata       (apb_pwdata),
        .pstrb        (apb_pstrb),
        .prdata       (prdata_timer),
        .pready       (pready_timer),
        .pslverr      (pslverr_timer),
        .irq_timer    (irq_timer)
    );

    assign cpu_hburst = 3'b000;
    assign cpu_hprot  = 4'b0011;

endmodule
