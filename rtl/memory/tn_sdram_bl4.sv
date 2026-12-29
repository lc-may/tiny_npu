// GW2AR x32 SDRAM at 54 MHz, 180 degree shifted SDRAM clock.
// A column pulse denotes a useful word, including implicit BL4 beats.
// Keep the bank open until the last useful word. Mask write tails and
// ignore read tails, even when the burst wraps back within a four-word block.
module tn_sdram_bl4 (
    input wire clk, clk_sdram, resetn, rd, wr, refresh,
    input wire [22:0] addr,
    input wire [31:0] din,
    input wire [3:0] wstrb,
    input wire more_columns, more_writes, linear_read, linear_write,
    output wire read_column, write_column,
    output wire [31:0] dout32,
    output reg data_ready, busy,
    output wire SDRAM_CLK, SDRAM_CKE, SDRAM_nCS,
    output reg SDRAM_nRAS, SDRAM_nCAS, SDRAM_nWE,
    output reg [10:0] SDRAM_A,
    output reg [1:0] SDRAM_BA,
    output reg [3:0] SDRAM_DQM,
    inout wire [31:0] SDRAM_DQ
);
    localparam [2:0] MRS=0, REF=1, PRE=2, ACT=3, WRITE=4, READ=5, NOP=7;
    localparam [2:0] INIT=0, CONFIG=1, IDLE=2, TRANSFER=3, GAP=4,
                     CLOSE_ROW=5, REFRESH=6;
    reg [2:0] state;
    reg [13:0] delay_count;
    reg [1:0] read_pipe;
    reg writing, command, drive;
    reg [31:0] data_out;
    assign SDRAM_CLK=clk_sdram;
    assign SDRAM_nCS=0;
    assign SDRAM_CKE=1;
    assign SDRAM_DQ=drive ? data_out : 32'bz;
    // Center the input sample in the board's BL4 data eye. The following
    // rising edge transfers the captured word with its read-pipe valid.
    reg [31:0] dq_sample;
    always @(negedge clk) dq_sample<=SDRAM_DQ;
    assign dout32=dq_sample;
    assign read_column=state==TRANSFER && !writing;
    assign write_column=state==TRANSFER && writing;
    wire more=writing ? more_writes : more_columns;
    wire sequential=writing ? linear_write : linear_read;
    wire wrap=&addr[3:2];

    always @(posedge clk) begin
        {SDRAM_nRAS,SDRAM_nCAS,SDRAM_nWE}<=NOP;
        drive<=0;
        SDRAM_DQM<=4'hf;
        read_pipe<={read_pipe[0],read_column};
        data_ready<=read_pipe[1];
        delay_count<=delay_count+1'b1;
        case (state)
            INIT: if (delay_count==10800) begin // 200 us
                state<=CONFIG;
                delay_count<=0;
            end
            CONFIG: case (delay_count)
                0: begin
                    {SDRAM_nRAS,SDRAM_nCAS,SDRAM_nWE}<=PRE;
                    SDRAM_A<=11'h400;
                end
                2,7: {SDRAM_nRAS,SDRAM_nCAS,SDRAM_nWE}<=REF;
                12: begin
                    {SDRAM_nRAS,SDRAM_nCAS,SDRAM_nWE}<=MRS;
                    SDRAM_BA<=0;
                    SDRAM_A<=11'h022; // sequential BL4, CL2, programmed write burst
                end
                15: begin state<=IDLE; busy<=0; end
                default: ;
            endcase
            IDLE: if (refresh) begin
                {SDRAM_nRAS,SDRAM_nCAS,SDRAM_nWE}<=REF;
                delay_count<=0; state<=REFRESH; busy<=1;
            end else if (rd || wr) begin
                {SDRAM_nRAS,SDRAM_nCAS,SDRAM_nWE}<=ACT;
                SDRAM_A<=addr[20:10]; SDRAM_BA<=addr[22:21];
                state<=TRANSFER; busy<=1; writing<=wr; command<=1;
            end
            TRANSFER: begin
                // CL=2 also applies to read DQM. Each unmasked read slot
                // corresponds to exactly one word in read_pipe.
                SDRAM_DQM<=writing ? ~wstrb : 4'h0;
                drive<=writing; data_out<=din;
                if (command) begin
                    {SDRAM_nRAS,SDRAM_nCAS,SDRAM_nWE}<=writing ? WRITE : READ;
                    SDRAM_A<={3'b0,addr[9:2]};
                end
                command<=wrap || !sequential;
                if (!more) begin
                    state<=CLOSE_ROW; delay_count<=0;
                end else if (!sequential || (wrap && command)) begin
                    // Skip an unwanted beat before interrupting the burst.
                    // No two column commands occur on adjacent clocks.
                    state<=GAP;
                end
            end
            GAP: state<=TRANSFER;
            CLOSE_ROW: begin
                // Allow the full (possibly masked) burst to finish. For a
                // write, wait two clocks from the fourth beat to PRE.
                if (delay_count==(writing ? 4 : 3)) begin
                    {SDRAM_nRAS,SDRAM_nCAS,SDRAM_nWE}<=PRE;
                    SDRAM_A<=0;
                    state<=IDLE; busy<=0;
                end
            end
            REFRESH: if (delay_count==3) begin state<=IDLE; busy<=0; end
            default: state<=INIT;
        endcase
        if (!resetn) begin
            state<=INIT; busy<=1; drive<=0; delay_count<=0;
            read_pipe<=0; data_ready<=0; SDRAM_DQM<=4'hf;
            {SDRAM_nRAS,SDRAM_nCAS,SDRAM_nWE}<=NOP;
        end
    end
endmodule
