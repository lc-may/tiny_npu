`timescale 1ns/1ps
// Pin-level test. The only path to the FreeRTOS application is U2's SPI bus.
module tb_xip;
    logic clk = 0;
    always #18.519 clk = ~clk;
    wire cs, sck, mosi, wp, hold_n, tx;
    logic miso = 1;
    wire [5:0] led;
    fpga_top #(.POR_BITS(6), .BOOT_HEX_FILE("sdk/out/boot.hex")) dut (
        .clk_27m(clk), .btn_s1(1'b0), .btn_s2(1'b0),
        .uart_rx(1'b1), .uart_tx(tx), .led(led),
        .spi_miso(1'b1), .spi_sck(), .spi_mosi(), .spi_cs_n(),
        .flash_cs_n(cs), .flash_clk(sck), .flash_mosi(mosi),
        .flash_miso(miso), .flash_wp_n(wp), .flash_hold_n(hold_n)
    );
    reg [7:0] img [0:4194303];
    integer fd, size, requests = 0;
    logic [31:0] cmd;
    integer addr;
    bit bad;
    initial begin
        fd = $fopen("sdk/out/xip.img", "rb");
        if (!fd) $fatal(1,"no XIP image");
        size = $fread(img,fd);
        $fclose(fd);
        bad = $test$plusargs("corrupt");
        if (bad) img[256] ^= 1;
        forever begin
            @(negedge cs);
            if (!wp || !hold_n || sck) $fatal(1,"bad mode");
            repeat (32) begin
                @(posedge sck);
                cmd = {cmd[30:0],mosi};
            end
            if (cmd[31:22] != {8'h03,2'b01} || cmd[1:0] != 0)
                $fatal(1,"bad command/address %08x",cmd);
            addr = int'(cmd[21:0]);
            requests++;
            for (int n=0; n<32; n++) begin
                @(negedge sck);
                #6;
                if (cs) $fatal(1,"CS released during read");
                miso = (addr + n/8 < size) ? img[addr+n/8][7-(n%8)] : 1'b1;
                @(posedge sck);
            end
            @(posedge cs);
            miso = 1;
        end
    end
    int app_fetches = 0;
    always @(posedge clk) begin
        if (dut.u_soc.cpu_hready && dut.u_soc.cpu_htrans[1] &&
            dut.u_soc.cpu_haddr[31:22] == 10'h040 &&
            !dut.u_soc.g_ibex.u_cpu.u_adapter.owner_data)
            app_fetches++;
    end
    string line;
    byte ch;
    initial begin
        repeat (200) @(posedge clk);
        forever begin
            @(negedge tx);
            repeat (117) @(posedge clk);
            if (tx) $fatal(1,"false start");
            for (int k=0;k<8;k++) begin
                repeat (234) @(posedge clk);
                ch[k]=tx;
            end
            repeat (234) @(posedge clk);
            if (!tx) $fatal(1,"bad stop bit");
            $write("%c",ch);
            if (ch == 10) begin
                if (bad) begin
                    if (line!="BOOT" || app_fetches!=0) $fatal(1,"CRC fallback failed");
                end else if (line!="FreeRTOS V11.3.3 xip" || app_fetches<100) begin
                    $fatal(1,"failed XIP boot: %s",line);
                end else begin
                    if (led !== 6'b111110) $fatal(1,"unexpected initial LED");
                    wait (led == 6'b111101);
                    $display("PASS: timer woke the LED task");
                end
                $display("PASS: corrupt=%0d SPI reads=%0d XIP fetches=%0d",bad,requests,app_fetches);
                $finish;
            end else if (ch!=13) line={line,ch};
        end
    end
    initial begin
        repeat(16000000) @(posedge clk);
        $fatal(1,"timeout reads=%d fetches=%d uart=%s",requests,app_fetches,line);
    end
endmodule
