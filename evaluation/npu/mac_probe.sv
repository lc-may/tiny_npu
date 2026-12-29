// Area/timing experiment only. APB word accesses replace a future DMA.
// CTRL (00): write {bank,count_minus_one} to start, read bit 0 busy.
// Set pointer (04) before streaming activation (08) or weight (0c) words.
// Read accumulators in row-major order (40..7c) when idle.
module apb_mac_probe (
    input wire clk, rst_n, sel, en, wr,
    input wire [11:0] addr,
    input wire [31:0] wd,
    input wire [3:0] strb,
    output reg [31:0] rd
);
    reg [31:0] acts [0:4095];
    reg [31:0] weights [0:4095];
    reg [31:0] a, b;
    reg [11:0] ptr, idx;
    reg [10:0] last;
    reg run, vr, vm;
    wire busy = run || vr || vm;
    wire put = sel && en && wr && (&strb) && !busy;
    wire start = put && addr == 12'h000;
    wire [31:0] result [0:15];
    always @(posedge clk) begin
        if (put && addr == 12'h008) acts[ptr] <= wd;
        if (put && addr == 12'h00c) weights[ptr] <= wd;
        a <= acts[idx];
        b <= weights[idx];
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ptr <= 0;
            idx <= 0;
            run <= 0;
            vr <= 0;
            vm <= 0;
            last <= 0;
        end else begin
            vr <= run;
            vm <= vr;
            if (put && addr == 4) ptr <= wd[11:0];
            if (put && (addr == 8 || addr == 12)) ptr <= ptr + 1'b1;
            if (start) begin
                run <= 1;
                idx <= {wd[11],11'b0};
                last <= wd[10:0];
            end else if (run) begin
                if (idx[10:0] == last) run <= 0;
                else idx <= idx + 1'b1;
            end
        end
    end
    genvar i, j;
    generate
        for (i=0; i<4; i=i+1) begin: row
            for (j=0; j<4; j=j+1) begin: col
                reg signed [15:0] prod;
                reg signed [31:0] acc;
                always @(posedge clk) begin
                    prod <= $signed(a[i*8+:8]) * $signed(b[j*8+:8]);
                    if (start) acc <= 0;
                    else if (vm) acc <= acc + {{16{prod[15]}},prod};
                end
                assign result[i*4+j] = acc;
            end
        end
    endgenerate
    always @* begin
        rd = 0;
        if (addr == 0) rd = {31'b0,busy};
        if (addr[11:6] == 1) rd = result[addr[5:2]];
    end
endmodule
