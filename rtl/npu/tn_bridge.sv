// CPU 27 MHz ↔ NPU/SDRAM 54 MHz。最多一个在途请求。
// 慢域先锁存地址，再在数据相位锁存写数据并翻转 request。快域检测到
// request 与 response 不同时发起一次访问，完成后同步返回应答和读数。
// 地址、数据在握手期间保持稳定，不能按位插同步寄存器或放宽总线时序。
// Address and data stay in the source registers until the response crosses
// back. Only toggle bits pass through synchronizers. The clocks have a
// fixed 2:1 relationship and all paths are timed (no false path exceptions).
module tn_bridge (
    input wire clk, rst_n, fast, fast_rst_n,
    input wire hsel, hready, hwrite, input wire [1:0] htrans, input wire [2:0] hsize,
    input wire [22:0] haddr, input wire [31:0] hwdata,
    output wire hreadyout, hresp,
    input wire psel, penable, pwrite, input wire [11:0] paddr,
    input wire [31:0] pwdata, input wire [3:0] pstrb, output wire pready,
    output wire [31:0] cpu_data,
    output wire start_mem, start_apb,
    output reg [22:0] addr, output reg [31:0] data, output reg wr,
    output reg [3:0] strb, output reg [2:0] size,
    input wire mem_ready, mem_err, input wire [31:0] mem_data, csr_data
);
    reg apb, pending, data_phase, request, response, error;
    reg [1:0] requests, responses;
    reg [31:0] result;
    reg in_mem, err_second;
    wire accept_mem=hsel && hready && htrans[1];
    wire accept_apb=psel && !penable;
    // 排除数据相位，否则 request 翻转前的旧 response 会造成提前完成。
    wire complete=pending && !data_phase && (responses[1]==request);
`ifdef TN_P2_CPU_RDATA
    // 快域结果和 response 同拍更新，之后保持到下一次请求完成。
    // 慢域首拍采样结果，response 的二级同步给出完成时刻。完成时本地
    // 寄存器已持有稳定数据，CPU 侧的错误响应和读数不增加等待周期。
    // 缩短 54→27 MHz 路径，不放宽任何跨域时序约束。
    reg [31:0] cpu_result;
    reg cpu_error;
    always @(posedge clk) cpu_result<=result;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) cpu_error<=0;
        else cpu_error<=error;
`else
    wire [31:0] cpu_result=result;
    wire cpu_error=error;
`endif
    assign hreadyout=!pending || (complete && (!cpu_error || err_second));
    assign hresp=complete && cpu_error;
    assign pready=complete && apb;
    assign cpu_data=cpu_result;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            responses<=0; request<=0; pending<=0; data_phase<=0; err_second<=0;
        end else begin
            responses<={responses[0],response};
            err_second<=hresp && !err_second;
            if (complete && hreadyout) pending<=0;
            if (accept_mem || accept_apb) begin
                pending<=1;
                apb<=accept_apb;
                addr<=accept_apb ? {11'b0,paddr} : haddr;
                wr<=accept_apb ? pwrite : hwrite;
                strb<=pstrb;
                size<=hsize;
                data_phase<=1;
            end else if (data_phase) begin
                data_phase<=0;
                data<=apb ? pwdata : hwdata;
                request<=!request;
            end
        end
    end
    // 本地 APB 访问一拍返回；SDRAM 用 in_mem 保持到 mem_ready。
    wire launch=requests[1]!=response && !in_mem;
    assign start_mem=launch && !apb;
    assign start_apb=launch && apb;
    always @(posedge fast or negedge fast_rst_n) begin
        if (!fast_rst_n) begin
            requests<=0; response<=0; in_mem<=0; error<=0;
        end else begin
            requests<={requests[0],request};
            if (start_mem) in_mem<=1;
            if (start_apb || (in_mem && mem_ready)) begin
                result<=start_apb ? csr_data : mem_data;
                response<=requests[1];
                error<=in_mem && mem_err;
                in_mem<=0;
            end
        end
    end
endmodule
