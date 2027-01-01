// Compare the board register file against default RV32I Ibex flip-flops
// and a separate word model. The read ports are asynchronous and unforwarded.
module tb_ibex_rf;
    import ibex_pkg::*;
    import ibex_cheriot_pkg::REGCAP_W;
    bit clk_i, rst_ni, we_a_i;
    wire test_en_i = 0, dummy_instr_id_i = 0, dummy_instr_wb_i = 0;
    wire ibex_mubi_t cheriot_enable_i = IbexMuBiOff;
    bit [4:0] raddr_a_i, raddr_b_i, waddr_a_i;
    bit [31:0] wdata_a_i;
    wire [REGCAP_W-1:0] wcap_a_i = '0;
    wire [31:0] ff_a, ff_b, fpga_a, fpga_b;
    wire [REGCAP_W-1:0] ff_ca, ff_cb, fpga_ca, fpga_cb;
    ibex_register_file_ff ff(.rdata_a_o(ff_a), .rdata_b_o(ff_b),
        .rcap_a_o(ff_ca), .rcap_b_o(ff_cb), .*);
    ibex_register_file_fpga fpga(.rdata_a_o(fpga_a), .rdata_b_o(fpga_b),
        .rcap_a_o(fpga_ca), .rcap_b_o(fpga_cb), .*);

    bit [31:0] words[32];
    int checks, writes, resets;
    task automatic check_reads;
        #1;
        checks++;
        if ({ff_a, ff_b} !== {words[raddr_a_i], words[raddr_b_i]} ||
            {fpga_a, fpga_b} !== {ff_a, ff_b} ||
            {ff_ca, ff_cb, fpga_ca, fpga_cb} !== '0)
            $fatal(1, "sample %0d reset_n=%b clk=%b read x%0d,x%0d model=%h,%h ff=%h,%h fpga=%h,%h",
                checks, rst_ni, clk_i, raddr_a_i, raddr_b_i,
                words[raddr_a_i], words[raddr_b_i], ff_a, ff_b, fpga_a, fpga_b);
    endtask

    task automatic reset_now(input bit hold);
        rst_ni = 0;
        resets++;
        foreach (words[i]) words[i] = 0;
        check_reads(); // Check before any further clock edge.
        if (hold) begin
            clk_i = 0;
            check_reads();
            clk_i = 1;
            check_reads();
        end
        rst_ni = 1;
        check_reads(); // Stale RAM words must remain invisible.
    endtask

    task automatic step(input bit en, input bit [4:0] wa, ra, rb, input bit [31:0] value);
        clk_i = 0;
        we_a_i = en;
        waddr_a_i = wa;
        wdata_a_i = value;
        raddr_a_i = ra;
        raddr_b_i = rb;
        check_reads();
        clk_i = 1;
        if (en && wa != 0) begin
            words[wa] = value;
            writes++;
        end
        check_reads();
        raddr_a_i = rb;
        raddr_b_i = ra;
        check_reads();
    endtask

    function automatic bit [31:0] advance(input bit [31:0] x);
        x ^= x << 13;
        x ^= x >> 17;
        return x ^ (x << 5);
    endfunction
    bit [31:0] seed = 32'h5ed0a11e, data;
    initial begin
        rst_ni = 1;
        #1;
        reset_now(1);
        // Directed 2R1W collisions, including nonzero writes to x0.
        for (int i = 0; i < 32; ++i)
            step(1, i[4:0], i[4:0], i[4:0], 32'h81fe0017 ^ (32'h01010101 * i));
        for (int pair = 0; pair < 1024; ++pair) begin
            raddr_a_i = pair[9:5];
            raddr_b_i = pair[4:0];
            check_reads();
        end
        reset_now(0);
        for (int i = 0; i < 8192; ++i) begin
            seed = advance(seed);
            data = advance(seed);
            step(seed[15], seed[4:0], seed[16] ? seed[4:0] : seed[9:5],
                 seed[17] ? seed[4:0] : seed[14:10], data);
            if (seed[26:20] == 0) begin
                if (seed[19]) begin
                    clk_i = 0;
                    check_reads();
                end
                reset_now(seed[18]);
            end
            seed = data;
        end
        $display("PASS ibex 2R1W samples=%0d writes=%0d asynchronous resets=%0d", checks, writes, resets);
        $finish;
    end
endmodule
