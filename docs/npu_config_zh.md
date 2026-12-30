# TinyNPU 寄存器与配置手册

本文描述当前源码实现的 TinyNPU v1 软件接口，包括 FPGA 功能选型、APB 寄存器、SDRAM 分配、64 字节指令描述符、定点参数与算子约束。设计实现见 [NPU 设计说明](npu_design_zh.md)。软件提交接口见 [SDK 头文件](../sdk/include/tiny_npu.h) 和 [驱动实现](../sdk/bsp/tiny_npu.c)。

## 1. 硬件功能选型

NPU 为 SoC 的可选 APB 外设，RTL 总开关为 `TANG_NPU`。当前 NPU FPGA 构建同时启用 SDRAM 和 Flash XIP。板级 NPU/SDRAM 控制逻辑运行于 54 MHz，CPU、定时器和 UART 运行于 27 MHz。配置由综合时宏决定。所有变体均使用同一寄存器版本号 `0x544e0101`，软件必须根据已加载的 bitstream 选择相容的算子及参数。

从仓库 `sdk` 目录调用 `fpga-build.ps1`，脚本根据开关选择 Tcl 构建入口并生成相应的 `.fs` 文件。

| PowerShell 构建参数 | Tcl 入口 `fpga/build_*.tcl` 中的 `*` | 新增 RTL 宏或功能 | 已开放操作码 |
| --- | --- | --- | --- |
| `-Npu` | `npu` | `TANG_NPU`，16 路 MAC | 1–7 |
| `-Npu32` | `npu32` | `TN_MAC32`，32 路 MAC | 1–7 |
| `-Yolo` | `yolo` | `TN_YOLO`，16 路 MAC | 1–14 |
| `-Yolo -Npu32` | `yolo32` | `TN_YOLO`、`TN_MAC32` | 1–14 |
| `-Silu` | `silu` | 在 YOLO32 上启用 `TN_FUSE_SILU` | 1–14 |
| `-EarlyWrite` | `early` | 在 SiLU 上启用 `TN_EARLY_WRITE` | 1–14 |
| `-RouteReg` | `route_reg` | 在 EarlyWrite 上启用 `TN_ROUTE_REG` | 1–14 |
| `-PostOverlap` | `post_overlap` | 在 RouteReg 上启用 `TN_POST_OVERLAP` | 1–14 |
| `-SameUpper` | `same_upper` | 与 PostOverlap 使用相同的宏集合，构建名称独立 | 1–14 |
| `-P1 pool` | `p1_pool` | 在 SameUpper 上启用 `TN_POOL` | 1–16 |
| `-P1 dw5` | `p1_dw5` | 继承 pool，新增 `TN_DW5` | 1–17 |
| `-P1 lut` | `p1_lut` | 继承 dw5，新增 `TN_LUT` | 1–18 |
| `-P1 mul` | `p1_mul` | 继承 lut，新增 `TN_MUL`，启用第二常量区 | 1–19 |
| `-P1 full` | `p1_full` | 继承 mul，新增 `TN_LUT16` | 1–19 |
| `-P2 timing` | `p2_timing` | 在 P1 full 上启用 `TN_P2_TIMING` | 1–19 |
| `-P2 dense` | `p2_dense` | 继承 timing，新增 `TN_P2_DENSE` | 1–19 |
| `-P2 reuse` | `p2_reuse` | 继承 dense，新增 `TN_P2_REUSE`、`TN_P2_DMA` | 1–19 |
| `-P2 full` | `p2_full` | 继承 reuse，新增 `TN_P2_SOFTMAX` | 1–20 |
| `-P2 full_timed` | `p2_full_timed` | 继承 full，新增 `TN_P2_CPU_RDATA`、`TN_P2_POST_CLIP` | 1–20 |
| `-P2 full_pipe` | `p2_full_pipe` | 继承 full_timed，新增 `TN_P2_DMA_ACK` | 1–20 |
| `-P2 p0` | `p2_p0` | 继承 full_pipe，新增 `TN_P0_TILE`、`TN_P0_FAST`、`TN_P0_WRITE`、`TN_P0_CHAIN`，见 [P0 说明](npu_p0_zh.md) | 1–20 |
| `-P2 p1` | `p2_p1` | 继承 p0，新增 `TN_MEM_BL4` 和 `TN_MEM_DMA`，见 [P1 访存优化](npu_p1_memory_zh.md) | 1–20 |
| `-P2 p2` | `p2_p2` | 继承 p1，启用 `TN_WINDOW_FAST`，见 [P2 窗口优化](npu_p2_window_zh.md) | 1–21 |
| `-P2 p3` | `p2_p3` | 继承 p2，启用 `TN_STREAM_OPS` 和 `TN_STREAM_ROUTE`，见 [P3 五算子优化](npu_p3_stream_zh.md) | 1–21 |
| `-P2 p4` | `p2_p4` | 继承 p2，启用 `TN_STREAM_OPS` 和 `TN_DENSE_ROWS`，见 [P4 普通 3×3 卷积优化](npu_p4_dense_zh.md) | 1–21 |
| `-P2 p5` | `p2_p5` | 继承 p4，启用 `TN_P5`，见 [P5 逐元素运算和通道视图](npu_p5_ew_zh.md) | 1–22 |
| `-P2 p6` | [`p2_p6`](../fpga/build_p2_p6.tcl) | 继承 p5，启用 `TN_P6`，见 [P6 卷积窗口与算子融合](npu_p6_windows_zh.md) | 1–22 |

SameUpper 的补边规则直接实现在 `tn_geometry.sv` 和执行器中，没有同名 RTL 宏，在当前源码的较早变体中也可使用对应的描述符字段。`TN_P2_DENSE` 将固定 3×3 的 `DENSE3` 输入通道上限从 140 扩展到 1280，并允许该操作码的融合裁剪标志。`TN_P2_REUSE` 对 `144 <= Cin <= 452` 的宽 DENSE3 缓存一个 OC4 权重组。其余流水线宏改变处理节拍，描述符布局与寄存器地址不变。

构建全功能流水线变体的命令示例（PowerShell，当前目录为 `sdk`）如下。

```powershell
.\fpga-build.ps1 -P2 full_pipe
```

输出位于 `fpga/p2_full_pipe/impl/pnr/tangnano20k_p2_full_pipe.fs`。`-CheckOnly` 检查已有的 bitstream、引脚、DSP 数量及定时报告。

构建 P6 时在同一目录执行 `.\fpga-build.ps1 -P2 p6`。位流为 `fpga/p2_p6/impl/pnr/tangnano20k_p2_p6.fs`。使用 `.\fpga-build.ps1 -P2 p6 -CheckOnly` 可复核报告。[构建脚本](../sdk/fpga-build.ps1#L58-L75)同时检查以下六项全 SoC 资源用量。P6 编译器目标为 `--target p2_p6`，C 模型配置为 `TN_MODEL_P6`。

| 布局布线结果 | Logic | Register | CLS | BSRAM | SSRAM (RAM16) | DSP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P5 预算上限 | 19,250 | 6,890 | 10,097 | 46 | 79 | 18.75 |
| P6 | 19,064 | 6,817 | 10,028 | 46 | 78 | 18.75 |

P6 时序报告的 CPU、NPU 最高频率分别为 32.323 MHz、54.308 MHz，最小建立和保持裕量为 +0.105 ns、+0.256 ns。板上仍按 27 MHz、54 MHz 运行。BSRAM 已占满 46 块，后续改动需重新检查布局布线结果。

RTL 仿真脚本 `dv/run_npu.sh` 使用环境变量 `TN_MAC32=1`、`TN_YOLO=1`、`TN_FUSE_SILU=1`、`TN_EARLY_WRITE=1`、`TN_ROUTE_REG=1`、`TN_POST_OVERLAP=1`、`TN_P1=full`、`TN_P2=full_pipe` 等独立选择对应宏。仿真脚本中的 `TN_P2` 不会自动开启 `TN_P1`、`TN_YOLO` 和 `TN_MAC32`，匹配 FPGA 全功能变体时须同时指定。`TN_STREAM=1` 使用 SDRAM 流式控制器测试平台。

源码依据：[构建脚本](../sdk/fpga-build.ps1)、[Tcl 总入口](../fpga/build.tcl)、[宏配置目录](../rtl/fpga/)、[板级时钟连接](../rtl/fpga/fpga_top.sv)、[NPU 仿真入口](../dv/run_npu.sh)、[操作码检查](../rtl/npu/op_dispatch.sv)。

## 2. APB 寄存器

基址 `TN_BASE = 0x40005000`，地址窗口为 `0x40005000` 到 `0x40005fff`。以下地址均为相对于 `TN_BASE` 的字节偏移，寄存器宽度为 32 位，小端。写入控制寄存器时使用自然对齐的 32 位访问。硬件要求 APB 写使能有效且 `PSTRB = 4'b1111`，设备空闲时才接受写入。忙期间写操作被忽略，读取仍可进行。

| 偏移 | 名称 | 访问 | 当前含义 |
| --- | --- | --- | --- |
| `0x00` | CTRL | W | bit 0 启动指令表，bit 1 清除完成位和错误码。其他写入位忽略，读回为 0 |
| `0x04` | STATUS | R | 状态位及错误码，详见下表 |
| `0x08` | LIST_BASE | R/W | 指令表 SDRAM 字节基址，64 字节对齐 |
| `0x0c` | LIST_COUNT | R/W | 指令条数，写入完整 32 位，启动时要求上 16 位为 0、低 16 位非零 |
| `0x10` | INDEX | R | 当前指令索引，从 0 开始，低 16 位有效 |
| `0x14` | — | R | 0 |
| `0x18` | CYCLES | R | 指令表忙周期总数 |
| `0x1c` | FETCH_CYCLES | R | FETCH、DATA 状态累计周期数（取指请求及应答等待） |
| `0x20` | EXEC_CYCLES | R | EXEC 状态累计周期数（含几何检查、数据 DMA 与计算） |
| `0x24` | READ_WORDS | R | 已接受的执行器读请求的总字数，突发读按请求字数累加 |
| `0x28` | WRITE_WORDS | R | 已接受的执行器写请求数，每请求写 1 个 32 位字 |
| `0x2c` | ABI_VERSION | R | 固定 `0x544e0101` |
| `0x30` | CLOCK_HZ | R | 固定 `54000000` |
| `0x40`–`0x7c` | DESC[0..15] | R | 本次取指缓冲区的 16 个 32 位字，每 4 字节一个。初次取满前内容未定义，FETCH/DATA 期间可能为尚未取满的描述符 |

未列出的偏移读回 0。只有 `0x00`、`0x08`、`0x0c` 响应写入。硬件复位清除状态、基址、条数、索引和计数器。启动请求即清除完成位、索引与全部计数器。`CTRL[1]` 只清除完成位及错误码，无取消执行功能。

### STATUS 位定义与错误

| 位 | 名称 | 含义 |
| --- | --- | --- |
| `[0]` | BUSY | 前端状态非 IDLE |
| `[1]` | DONE | 整张指令表成功完成，保持到下一次启动或清除 |
| `[2]` | ERROR | 错误码非零 |
| `[3]` | EXEC | 当前为 EXEC 状态，执行器拥有 DMA 通路 |
| `[7:4]` | 保留 | 0 |
| `[15:8]` | ERR_CODE | 错误编号 |
| `[31:16]` | 保留 | 0 |

| ERR_CODE | 原因 | 判定位置 |
| --- | --- | --- |
| 0 | 无错误 | — |
| 1 | 指令表地址、对齐、条数或结束地址非法 | `op_dispatch` 的 `bad_list`，未取指 |
| 2 | ABI 版本、操作码、标志、保留位或步长非法 | `op_dispatch` 的 `bad_header`，取完该条描述符后检查 |
| 3 | 必需的 X、Y、RHS、Weights 或 Qparams 基址不在 SDRAM 或未按 4 字节对齐 | `op_dispatch` 的 `bad_addr` |
| 4 | 执行器错误，包括形状、槽地址、跨度、参数区、算子约束或读入的量化记录非法 | `tn_geometry` 的 `rejected` 或 `tn_engine` 的量化记录检查 |

错误 2 和 3 同时满足时优先返回 2。错误 4 中的形状与跨度检查位于第一次张量 DMA 前；乘数或位移错误在读入量化记录后才被发现。发生任一错误时，指令表停止，`BUSY=0`、`DONE=0`，索引保留在失败条目。之前完成的条目和输出不会被回滚。整表完成时索引为 `LIST_COUNT-1`。

计数器为 32 位递增计数，单位为 NPU 时钟周期或 32 位 DMA 字。成功完成且计数未回绕时，`CYCLES = FETCH_CYCLES + EXEC_CYCLES + LIST_COUNT`，每条指令有一个 CHECK 周期。DMA 字数排除描述符取指和 CPU 访存，包含执行器发出的权重、参数、输入和输出等请求；它反映请求接受量。批量数据统计应在 `BUSY=0` 后读取。

源码依据：[APB 顶层与统计](../rtl/npu/apb_tiny_npu.sv)、[寄存器与取指前端](../rtl/npu/op_dispatch.sv)、[几何校验](../rtl/npu/tn_geometry.sv)、[执行与参数检查](../rtl/npu/tn_engine.sv)。

## 3. SDRAM 地址空间与缓冲区

SDRAM 总容量为 8 MiB，CPU 字节地址范围为 `[0x30000000, 0x30800000)`。NPU 内部用 21 位字偏移访问 SDRAM，地址转换为 `(cpu_addr - 0x30000000) / 4`。描述符的地址字段必须为 CPU 字节地址。

| 区域 | 起始地址（含） | 结束地址（不含） | 容量 |
| --- | --- | --- | --- |
| 第一常量区 | `0x30000000` | `0x30390000` | `0x390000` 字节 |
| `TN_A` | `0x30390000` | `0x304d0000` | `0x140000` 字节，1.25 MiB |
| `TN_B` | `0x304d0000` | `0x30610000` | `0x140000` 字节，1.25 MiB |
| `TN_C` | `0x30610000` | `0x30750000` | `0x140000` 字节，1.25 MiB |
| `TN_LIST`，非 YOLO 变体 | `0x30750000` | `0x30800000` | `0xb0000` 字节，11264 条描述符 |
| `TN_LIST`，YOLO 及后续变体 | `0x30750000` | `0x30760000` | `0x10000` 字节，1024 条描述符 |
| `TN_YOLO_SCRATCH`，YOLO 及后续变体 | `0x30760000` | `0x30800000` | 10 个 `0x10000` 字节（64 KiB）张量槽 |
| `TN_PARAM2`，`TN_MUL` 变体 | `0x30630000` | `0x30750000` | `0x120000` 字节，位于 C 槽内 |

X、Y 默认使用 A、B、C 的起始地址之一，且互不相同。YOLO 及后续变体额外接受 `TN_YOLO_SCRATCH + i * TN_YOLO_SLOT_BYTES`（`i=0..9`）这些扩展槽的起始地址。ADD、融合残差、CONCAT、MUL 和 EW 的 RHS 也必须使用合法槽起始地址，且与 Y 不同，X 和 RHS 可以相同。

[`TN_F_VIEW`](npu_p5_ew_zh.md) 允许 X、Y 在槽首上加 4 字节对齐的通道偏移。父槽必须不同，D12、D13 为输入、输出父通道数，完整父张量都必须在各自的槽内。

每个完整特征图在主槽中最多占用 `0x140000` 字节，在扩展槽中最多占用 `0x10000` 字节。软件用完整 H、W、C 计算实际内存长度，并确保不同活跃张量、指令表和常量数据不重叠。`-P2 p2` 至 `-P2 p6` 对 UP2 和 BILINEAR2 按输入像素数的 4 倍校验输出跨度。此前版本的 RTL 跨度计算中 `ipix/opix` 是 16 位，特别是 UP2 的实际输出像素数可能超过 65535，软件应使用完整长度验算，以免硬件的中间位宽截断低估访问跨度。

带权重的卷积和 FC 的 `weights` 与 `qparams` 须均落在第一常量区。启用 `TN_MUL` 后，也可将这两段同时放入第二常量区 `TN_PARAM2`，区间末尾不可越过 `TN_LIST`。使用第二区的整张图须将 C 槽活跃张量限制到其前 128 KiB。硬件仅在使用第二区参数的当前带权重指令中检查 C 槽 X、Y 和融合残差 RHS 的跨度，跨指令分配仍由软件负责。LUT 和 Softmax 的查表常量只能放入第一常量区。

指令表允许从 `TN_LIST` 之后的任一 64 字节对齐地址开始，条数必须大于 0，`base + count * 64` 不能越过对应变体的指令表结束地址。SDK `tn_submit()` 仅按全 SDRAM 末端检查范围，YOLO 指令区的额外限制由硬件启动时判定，调用方应提前满足该限制。

CPU/NPU 混合编译将 TNHY-v1 软件执行计划和 NPU 描述符共同存放于 P2 的 64 KiB 指令区。由 SDK `tn_hybrid_run` 解析计划，并只将各 NPU 子段的纯 `tn_op_desc` 指令区间提交给硬件，详见 [混合计划格式](npu_hybrid_zh.md)。编译器的 `p2_p6` 目标仅生成纯 NPU 指令表。

源码依据：[SoC 地址映射](../rtl/soc_pkg.sv)、[ABI 常量](../sdk/include/tiny_npu_ops.h)、[地址与范围检查](../rtl/npu/op_dispatch.sv)、[槽地址与跨度检查](../rtl/npu/tn_geometry.sv)。

## 4. 指令描述符 v1

`tn_op_desc` 每条 64 字节，共 16 个小端 32 位字（D0–D15）。C 结构由 `tiny_npu_ops.h` 定义，包含编译期大小和字段偏移断言。地址均按字节表示，尺寸单位为像素和通道。

| 字 | 字节偏移 | 位域 | SDK 字段 | 说明 |
| --- | --- | --- | --- | --- |
| D0 | `0x00` | `[31:0]` | `cmd` | 版本、步长、标志和操作码 |
| D1 | `0x04` | `[31:0]` | `x` | 输入张量地址 |
| D2 | `0x08` | `[31:0]` | `rhs` | 第二输入地址（ADD、融合残差、CONCAT、MUL、EW） |
| D3 | `0x0c` | `[31:0]` | `y` | 输出张量地址 |
| D4 | `0x10` | `[31:0]` | `weights` | INT8 权重地址或 LUT/Softmax 表地址 |
| D5 | `0x14` | `[31:0]` | `qparams` | 量化记录地址，LUT/Softmax 要求与 D4 相同 |
| D6 | `0x18` | `[15:0]` / `[31:16]` | `hin` / `win` | 输入 H、W |
| D7 | `0x1c` | `[15:0]` / `[31:16]` | `cin` / `cout` | 输入 C、输出 C |
| D8 | `0x20` | `[15:0]` / `[31:16]` | `hout` / `wout` | 输出 H、W |
| D9 | `0x24` | 按低至高的 4 字节 | `top, bottom, left, right` | 四边补齐像素数，UINT8。EW 复用低字节 |
| D10 | `0x28` | 按低至高的 4 字节 | `zx, zm, zr, zy` | 输入、中间量化、RHS、最终输出的 INT8 零点 |
| D11 | `0x2c` | `[7:0]` / `[15:8]` / `[31:16]` | `clip_min` / `clip_max` / `reserved` | 裁剪上下限（INT8），P6 设置 `TN_F_WINDOW` 时高 16 位按第 6.1 节编码窗口，其他情况写 0 |
| D12 | `0x30` | `[31:0]` | `lhs_mul` | 左分支量化乘数，或算子特化字段 |
| D13 | `0x34` | `[31:0]` | `lhs_shift` | 左分支量化位移 |
| D14 | `0x38` | `[31:0]` | `rhs_mul` | 右分支量化乘数，MUL 时为广播模式 |
| D15 | `0x3c` | `[31:0]` | `rhs_shift` | 右分支量化位移 |

### D0 指令头

| 位 | 内容 | 约束 |
| --- | --- | --- |
| `[7:0]` | Opcode | 1–22，取决于构建变体 |
| `[8]` | `TN_F_RELU6` | 输出裁剪。允许 CONV3、PW、DW、启用 `TN_DW5` 的 DW5，以及启用 `TN_P2_DENSE` 的 DENSE3。P6 另允许 FC、ADD、MUL、EW |
| `[9]` | `TN_F_ADD` | P5 及此前仅允许 PW。P6 可用于 CONV3、PW、DW、DENSE3、DW5 |
| `[10]` | `TN_F_SILU` | 开启 `TN_FUSE_SILU` 时允许 PW、DW、DENSE3，以及同时启用 `TN_DW5` 的 DW5。P6 另允许 CONV3、FC、ADD、MUL、EW |
| `[11]` | `TN_F_VIEW` | P5 起允许 PW、DW、DW5 配置通道视图，DENSE3 仅支持输出视图。禁止融合 ADD |
| `[12]` | `TN_F_WINDOW` | 仅 P6 的 DW、DENSE3，纵向步长在 D0，核高宽、横向步长和膨胀率在 D11 |
| `[15:13]` | 保留 | 0 |
| `[17:16]` | Step | `1` 或 `2`。步长 2 仅允许 CONV3、DW、IM2COL3、DENSE3、MAXPOOL、AVGPOOL、DW5（对应算子需已启用） |
| `[23:18]` | 保留 | 0 |
| `[31:24]` | ABI | 固定 `1`（`TN_ABI_V1`） |

P5 及更早配置中三个融合标志最多设置一个，融合 SiLU 要求 `zm=zy=0`。P6 可按第 6.2 节组合。无 `TN_FUSE_SILU` 宏时 bit 10 必须清零。独立 `TN_RELU6` 与 `TN_SILU` 通过操作码选择。

以 C 语言构造指令头的表达式为 `TN_ABI_V1 | (stride << TN_STEP_SHIFT) | opcode | flags`。建议初始化整个描述符为 0，再填所需字段。未被对应算子消费的字段写 0。

## 5. 通用张量、权重和量化参数

### 张量布局

张量使用 INT8 NHWC4，单张 H×W 图，每像素按通道顺序存放，通道数向上补到 4 的倍数。每个 32 位字低字节为当前组第 0 通道，其余通道依次排列。像素字数 `ceil(C/4)`，字节长度 `H * W * ceil(C/4) * 4`。CONV3 的 RGB 输入恰好 3 个通道，每像素占 4 字节，第 4 字节不参与卷积。FC 允许输出尾部不足 4 通道，补齐通道写 `zy`。Softmax 允许输入、输出尾部不足 4 通道，输入补齐字节不参与归约，输出补齐字节写 `-128`。

硬件几何校验要求 `1 <= hin, win <= 224`、`1 <= cin, cout <= 1280`，输入通道除 CONV3 和 Softmax 外须为 4 的倍数，输出通道除 FC 和 Softmax 外须为 4 的倍数。输出 H、W 由算子和步长决定，详见第 6 节。任意算子的实际 X、Y、RHS 字节长度都须满足第 3 节的槽容量。

### 权重布局

权重为有符号 INT8，权重零点固定为 0。每 4 个输出通道组成一个 OC4 组，组内第 `lane` 个权重位于 32 位字的第 `lane` 字节。按组顺序存放如下。

| 算子 | 每 OC4 的内积长度 K | 内层顺序 |
| --- | --- | --- |
| CONV3（RGB） | 27 | `[ky=0..2][kx=0..2][ic=0..2][lane]` |
| PW、FC | Cin | `[ic][lane]` |
| DW 固定窗口 | 9 | `[ky=0..2][kx=0..2][lane]` |
| DW5 | 25 | `[ky=0..4][kx=0..4][lane]` |
| DENSE3 固定窗口 | `9 * Cin` | `[ky=0..2][kx=0..2][ic][lane]` |
| DW 显式窗口 | `Kh * Kw` | `[ky][kx][lane]` |
| DENSE3 显式窗口 | `Kh * Kw * Cin` | `[ky][kx][ic][lane]` |

每组占 `K * 4` 字节，整段权重占 `K * ceil(Cout/4) * 4` 字节。FC 的补齐输出通道需要占据相应物理权重及参数记录。膨胀卷积按原核打包，采样间隙不放权重。固定窗口 `TN_P2_DENSE` 的分 tap 路径仍使用完整的 `9 * Cin` 权重布局，不改变描述符 ABI。D4 与 D5 均须 4 字节对齐并完整落入同一个合法常量区。软件可将量化参数紧放在权重之后，也可使用独立的不重叠地址。

### 定点量化参数

`tn_qparam` 为三个连续 32 位字，总计 12 字节，每个物理输出通道一条，按通道排列。每个 OC4 组对应 48 字节，FC 需要提供填充通道的记录。硬件会读完整组并检查乘数与位移。

| 记录字 | C 类型 | 合法范围 |
| --- | --- | --- |
| 0 `bias` | `int32_t` | INT32 |
| 1 `mul` | `uint32_t` | 0–`0x7fffffff`（bit 31 必须为 0） |
| 2 `shift` | `uint32_t` | 0–31（其余位必须为 0） |

量化缩放使用 `round((acc + bias) * mul / 2^shift)`，半值远离 0 舍入，缩放结果饱和到 INT32。点积累加和加 bias 的 INT32 范围由软件保证。带权重算子的正常输出通道使用 `zm + scaled` 再饱和到 INT8，随后执行选定的残差、裁剪与 SiLU。无融合残差时，通常设置 `zm=zy`，使写回数据的零点与描述的最终输出量化域一致，RTL 对此未额外校验。融合残差会读取中间量化的 INT8 结果，再按 D12–D15 对两条分支重新缩放并加 `zy`。

ADD 与融合残差要求 D12、D14 为 0–`0x7fffffff`，D13、D15 为 0–31。MUL 的 D12、D13 同样为 31 位乘数和 5 位位移，D14 和 D15 含义见算子表。所有实现的权重、乘数、偏置和零点应来自相容的模型量化方案，RTL 不维护张量的尺度元数据。

源码依据：[字段及静态断言](../sdk/include/tiny_npu_ops.h)、[MAC](../rtl/npu/tn_mac.sv)、[几何与长度计算](../rtl/npu/tn_geometry.sv)、[量化记录装载](../rtl/npu/tn_engine.sv)、[定点缩放](../rtl/npu/tn_quant.sv)、[后处理](../rtl/npu/tn_post.sv)。

## 6. 各算子的描述符配置

各操作码对应的 C 函数、定点计算过程和测试向量见 [TinyNPU v1 指令集](npu_isa_zh.md)。

令 `s = (cmd >> 16) & 3`，`same(N,s) = ceil(N/s)`。除独立说明外，非窗口算子 D9 全部为 0，步长为 1。每行所列条件应与上文的通用限制合并满足。

| Opcode | SDK 名称 | 输出尺寸与输入限制 | 专用字段和量化条件 |
| --- | --- | --- | --- |
| 1 | `TN_CONV3` | H/W 为 `same(hin,s)` / `same(win,s)`，Cin=3 | D9 为 3×3 补边规则，D4/D5 指定权重和参数 |
| 2 | `TN_PW` | H/W 保持，1×1 卷积 | D4/D5 指定权重和参数。融合条件见第 6.2 节 |
| 3 | `TN_DW` | Cin=Cout。默认 3×3 取 `same`，P6 显式窗口核高宽各 1–8 | D4/D5 指定权重和参数。窗口、步长和补边见第 6.1 节 |
| 4 | `TN_ADD` | H/W/C 保持 | D2 为同形 RHS，`zx=zm`，D12–D15 为两侧缩放乘数及位移，输出零点 `zy` |
| 5 | `TN_RELU6` | H/W/C 保持 | `zx=zy`，`clip_min<=clip_max`，对输入 INT8 直接裁剪，实际范围由 D11 给定 |
| 6 | `TN_GAP` | `hout=wout=1`，Cin=Cout | `zx=zy`，输入输出等尺度，求整幅图每通道均值 |
| 7 | `TN_FC` | `hin=win=hout=wout=1` | D4/D5 指定权重和参数，Cout 可为 1–1280 |
| 8 | `TN_UP2` | `hout=2*hin`、`wout=2*win`、Cin=Cout | `zx=zy`，最近邻放大，保持量化域 |
| 9 | `TN_CONCAT` | H/W 保持，`Cout>Cin` | D2 为同 H/W、通道数 `Cout-Cin` 的 RHS，`zx=zr=zy`，按 X 后 RHS 的通道顺序拼接 |
| 10 | `TN_SLICE` | H/W 保持 | `zx=zy`，D12 为起始通道，必须是 4 的倍数，`D12+Cout<=Cin`，D12 高 21 位为 0 |
| 11 | `TN_MAX5` | H/W/C 保持 | 5×5 stride 1，D9 固定 `0x02020202`，`zx=zy`，忽略补边样本 |
| 12 | `TN_IM2COL3` | H/W 为对应 `same`，`Cout=9*Cin` | D9 为 3×3 补边，`zx=zy`，输出通道顺序 `[ky][kx][ic]`，无效 tap 填 `zx` |
| 13 | `TN_SILU` | H/W/C 保持 | `zx=zy=0`，输入与输出均采用有符号 Q4.4 |
| 14 | `TN_DENSE3` | 默认 3×3 取 `same`，Cin≤140，启用 `TN_P2_DENSE` 时 Cin≤1280。P6 显式窗口 `Kh*Kw*Cin≤2044` | D4/D5 指定权重和参数。窗口、步长和补边见第 6.1 节 |
| 15 | `TN_MAXPOOL` | H/W 满足局部池化公式，Cin=Cout | D9 显式补边，D12 低字节 Kw、次低字节 Kh、高 16 位为 0。`zx=zy`，忽略补边 |
| 16 | `TN_AVGPOOL` | 同 MAXPOOL | 同 MAXPOOL，按有效样本数取平均，原始 INT8 域四舍五入（半值远离零） |
| 17 | `TN_DW5` | H/W 为对应 `same`，Cin=Cout | D9 为 5×5 补边，D4/D5 指定权重和参数。融合条件见第 6.2 节 |
| 18 | `TN_LUT` | H/W/C 保持 | D4=D5，D12 选择共享表或 16 通道表，查表结果直接写回 |
| 19 | `TN_MUL` | H/W/C 保持 | D2 为 RHS，D12/D13 为乘数及位移，D14 为广播模式，D15=0，输入与输出可使用不同零点 |
| 20 | `TN_SOFTMAX` | `hin=win=hout=wout=1`、Cin=Cout，C=1–1280 | D4=D5 指向 1 KiB Q20 指数表，`zy=-128`，D12–D15 全为 0 |
| 21 | `TN_BILINEAR2` | `-P2 p2` 至 `-P2 p6`，`hout=2*hin`、`wout=2*win`、Cin=Cout，`win*(Cin/4)≤2047` | 步长 1，`zx=zy`，D9 和 D12–D15 为 0，asymmetric 坐标，末行末列夹紧，四点求和后取整 |
| 22 | `TN_EW` | P5、P6，形状不变，步长 1 | D9 选择 ADD/SUB/MUL/MIN/MAX 与 H/W/C 广播，见 [P5 编码](npu_p5_ew_zh.md) |

`-P2 p2` 至 `-P2 p6` 对无补边、步长 2、行距不超过 2,047 字的 2×2 AVGPOOL 和 3×3 MAXPOOL 自动复用行缓存。其他合法池化规格仍走通用路径。操作码 8 保持最近邻语义。

### 6.1 窗口补边

未设置 `TN_F_WINDOW` 时，CONV3、DW、DENSE3、IM2COL3 的每个轴单独选择以下 D9 前/后补边。

| 轴 | 条件 | 前/后补边 |
| --- | --- | --- |
| H 或 W | stride=1 或 stride=2 | `1/1`（旧版对称规则） |
| H 或 W | stride=2 且输入轴长度为偶数 | `0/1`（SAME_UPPER） |

DW5 半径为 2，对应前/后补边 `2/2` 或 stride=2 偶数轴时的 `1/2`。两轴可独立选择。MAX5 固定四边补 2，stride=1。SDK 的 `tn_same_upper3()` 和 `tn_same_upper5()` 在设置 `cmd`、`hin`、`win` 后求出对应补边。3×3 和 DW5 内部补齐值使用输入零点 `zx`。

**P6 显式窗口**使用 `TN_F_WINDOW`。先设置 `cmd`、`hin/win/cin` 和四边补齐，再调用 [`tn_window_config(&d, Kh, Kw, Sy, Sx, Dy, Dx)`](../sdk/include/tiny_npu_ops.h#L74-L102)。成功返回 0，写回窗口标志、纵向步长、`reserved` 和输出高宽。失败返回 −1，保持描述符不变。通道匹配、地址和量化参数仍须另行检查。

- D0[17:16] 直接写 `Sy`。D11 高半字 `reserved` 的 [3:0]、[7:4]、[8]、[9]、[10] 分别填 `Kw−1`、`Kh−1`、`Sx−1`、`Dx−1`、`Dy−1`，[15:11] 写 0。两轴步长和膨胀率分别取 1 或 2。
- 每轴有效核长 `E=1+(k−1)×d`。D9 每边取 0–7 且小于该轴的 `E`。输出长度 `floor((Nin+before+after−E)/s)+1` 必须在 1–224。
- DENSE3 的核高宽各为 1–16，且 `Kh×Kw×Cin≤2044`。DW 的核高宽各为 1–8，当纵向有效核长大于 8 时要求 `win≤114`。两种显式窗口都可按 P5 规则同时设置 `TN_F_VIEW`。

以下配置与 [`edge_dense_rect`](../dv/p6_vectors.py#L299-L300) 的 64 字节描述符相同。示例只构造描述符，提交前还要装入对应的权重、量化记录、输入和残差数据。

```c
#include "tiny_npu_ops.h"

int configure_rect(tn_op_desc *d) {
    *d = (tn_op_desc){
        .cmd = TN_ABI_V1 | TN_DENSE3 | TN_F_ADD | TN_F_RELU6 | TN_F_SILU,
        .x = TN_A, .rhs = TN_C, .y = TN_B,
        .weights = 0x30000000u, .qparams = 0x30000300u,
        .hin = 8, .win = 9, .cin = 12, .cout = 8,
        .top = 1, .bottom = 0, .left = 5, .right = 2,
        .zx = -13, .zm = -7, .zr = 19, .zy = 0,
        .clip_min = -33, .clip_max = 71,
        .lhs_mul = 3, .lhs_shift = 2, .rhs_mul = 5, .rhs_shift = 3
    };
    return tn_window_config(d, 2, 4, 1, 2, 1, 2);
}
```

有效核为 2×7，输出为 8×5×8。每个输出通道用 `2×4×12=96` 个权重，8 个通道合计 768 字节。D0 为 `0x0101170e`，D11 为 `0x031347df`。

MAXPOOL 和 AVGPOOL 使用显式窗口大小。`Kw, Kh = 1..5`，每边 pad 为 0..2 且严格小于该轴核长。对每个轴独立要求

```text
Nout = floor((Nin + before + after - K) / s) + 1
1 <= Nout <= 224
```

硬件实际检查 `Nin + before + after = (Nout-1)*s + K`，或在 s=2 时右式加 1。有效边界内求最大或平均，不将 pad 计入样本数。局部平均池化对原始量化 INT8 值求平均，输入输出使用相同量化尺度和零点。

### 6.2 融合裁剪、残差和 SiLU

P6 的 CONV3、PW、DW、DENSE3、DW5 可独立选择下列三个阶段，按编号顺序执行。FC、ADD、MUL、EW 可选择第 2、3 阶段。其他操作码不接受融合标志。FC 的物理补位始终写 `zy`。

1. `TN_F_ADD` 取已饱和的 INT8 卷积结果 `mid`，与 D2 指向的同形 RHS 相加。两路分别舍入，计算 `sat8(zy + round((mid-zm)*lhs_mul/2^lhs_shift) + round((rhs-zr)*rhs_mul/2^rhs_shift))`。该阶段不支持广播，不能与 `TN_F_VIEW` 同时使用。
2. `TN_F_RELU6` 在残差之后裁剪。无残差时直接裁剪算子结果。D11 低半字须满足 `clip_min≤clip_max`。
3. `TN_F_SILU` 作用于前一步的 INT8 输出。激活输入、输出均为有符号 Q4.4，要求 `zy=0`。MAC 未融合 ADD 时还要求 `zm=0`。融合 ADD 时允许使用不同的 `zm`，由两支缩放将和转换到 Q4.4 域。

### 6.3 LUT 模式

LUT 使用 D4=D5，按原始无符号字节 `(uint8_t)x` 查表。表内容为 INT8 输出，已包含模型需要的量化和非线性变换。两种模式均在第一常量区，输入/输出可以使用不同零点。

| D12 | 宏及形状要求 | 表内容及长度 | D4 最大合法地址 |
| --- | --- | --- | --- |
| 0 | `TN_LUT`，Cin=Cout | 共享 256 项 INT8，256 字节 | `0x3038ff00` |
| 16 | `TN_LUT16`，Cin=Cout=16 | `[16][256]` 通道优先的 INT8 表，4096 字节 | `0x3038f000` |

### 6.4 MUL 广播模式

MUL 使用 `sat8(zy + round((x-zx)*(rhs-zr)*lhs_mul / 2^lhs_shift))`。两操作数均为有符号 INT8，D14 指定 RHS 的读取方式，D15 必须写 0。

| D14 | SDK 枚举 | RHS 缓冲区布局 |
| --- | --- | --- |
| 0 | `TN_ELEMENTWISE` | 与 X 同形，每像素、每通道一值 |
| 1 | `TN_CHANNEL` | 一组 Cin 个 INT8 通道值，每像素重新使用 |
| 2 | `TN_SCALAR` | 一个 32 位字，使用最低字节并广播到全部通道 |

RHS 使用合法张量槽起始地址且不得与 Y 相同。共享 RHS 模式同样须保证整个缓冲区在指令结束前有效。

### 6.5 Softmax 指数表和输出量化

指数表在第一常量区，占用 256 个小端 `uint32_t` 共 1024 字节。D4=D5，按 4 字节对齐，最大合法起始地址为 `0x3038fc00`。软件按输入量化尺度 `scale` 和模型 `beta` 生成表。

```text
table[delta] = round(exp(-delta * scale * beta) * 2^20)
delta = 0..255
```

合法表的 `table[0] = 1048576`。读取时 RTL 将大于 `2^20` 的表项限制为 `2^20`。输入零点因使用 `max(x)-x` 而抵消，D10 的 `zx` 可填写模型真实输入零点。只有真实 Cin 个通道参与求最大值和指数和。输出采用 scale=1/256、`zy=-128`，每通道的原始概率码为 `min(255, round(256*exp_value/sum))`，存储为 `probability - 128`。全零指数和的防护情况返回概率码 0。D12–D15 必须为 0。

源码依据：[算子枚举和字段注释](../sdk/include/tiny_npu_ops.h)、[指令头校验](../rtl/npu/op_dispatch.sv)、[算子几何校验](../rtl/npu/tn_geometry.sv)、[逐点及窗口路由](../rtl/npu/tn_route.sv)、[MUL](../rtl/npu/tn_mul.sv)、[Softmax](../rtl/npu/tn_softmax.sv)。

## 7. 配置示例

### 7.1 1×1×4 PW 恒等映射

以下 C 代码适用于所有 NPU 变体，假设设备空闲且该示例拥有指定 SDRAM 区域。X/Y 分别为 A/B，常量放在第一常量区，输入 `[-3,4,9,127]`，期望输出同样的 4 个字节。

```c
#include "tiny_npu.h"

int run_identity(tn_report *report) {
    volatile int8_t *x = (volatile int8_t *)TN_A;
    volatile int8_t *w = (volatile int8_t *)0x30000000u;
    volatile tn_qparam *q = (volatile tn_qparam *)0x30000010u;
    x[0] = -3; x[1] = 4; x[2] = 9; x[3] = 127;
    for (unsigned ic = 0; ic < 4; ++ic)
        for (unsigned lane = 0; lane < 4; ++lane)
            w[4 * ic + lane] = (ic == lane);
    for (unsigned c = 0; c < 4; ++c) {
        q[c].bias = 0;
        q[c].mul = 1;
        q[c].shift = 0;
    }

    tn_op_desc d = {0};
    d.cmd = TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_PW;
    d.x = TN_A;
    d.y = TN_B;
    d.weights = 0x30000000u;
    d.qparams = 0x30000010u;
    d.hin = d.win = d.hout = d.wout = 1;
    d.cin = d.cout = 4;
    *(volatile tn_op_desc *)TN_LIST = d;
    int rc = tn_submit(TN_LIST, 1);
    return rc == TN_OK ? tn_wait(27000000u, report) : rc;
}
```

相应 D0–D15 字值如下，可用于检查指令打包。

```text
D0  01010002    D1  30390000    D2  00000000    D3  304d0000
D4  30000000    D5  30000010    D6  00010001    D7  00040004
D8  00010001    D9  00000000    D10 00000000    D11 00000000
D12 00000000    D13 00000000    D14 00000000    D15 00000000
```

成功时 `STATUS=0x00000002`，`INDEX=0`，执行器读取 1 个输入字、4 个权重字和 12 个量化参数字，写入 1 个输出字。描述符取指额外的 16 字不计入 `READ_WORDS`。

### 7.2 5 通道 Softmax 描述符

用于 P2 full、full_timed、full_pipe。X/Y 各占 2 个 32 位字，实际参与归约的通道数为 5。应先按模型尺度写入 `0x30000000` 起的指数表及 `TN_A` 起的输入数据。

```c
tn_op_desc sm = {0};
sm.cmd = TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_SOFTMAX;
sm.x = TN_A;
sm.y = TN_B;
sm.weights = sm.qparams = 0x30000000u;
sm.hin = sm.win = sm.hout = sm.wout = 1;
sm.cin = sm.cout = 5;
sm.zy = -128;
```

该描述符的 D0 为 `0x01010014`，D7 为 `0x00050005`，D10 为 `0x80000000`。成功完成时输出槽中前 5 字节为量化概率，末尾 3 字节为 `0x80`。执行器读取 256 个表字加 3 次、每次 2 个输入字，共 262 个字，写 2 个字。

## 8. 软件提交与状态处理

建议由单个任务管理设备。整理好 SDRAM 常量、输入和全部描述符后调用 `tn_submit(list_addr, count)`。驱动通过 `fence iorw, iorw` 保证发布顺序并写入控制寄存器。完成后调用 `tn_poll()` 查询或调用 `tn_wait(timeout_clocks, report)` 等待。`tn_wait()` 的参数单位为 CPU 定时器刻度，板级 NPU 变体中为 27 MHz，与 `tn_report.clocks` 的 54 MHz 统计区分。

| API 返回值 | 数值 | 含义 |
| --- | ---: | --- |
| `TN_OK` | 0 | `tn_submit` 表示启动写入已执行，`tn_poll/tn_wait` 表示指令表成功完成 |
| `TN_PENDING` | 1 | `tn_poll` 观察到 BUSY |
| `TN_BUSY` | -1 | 提交时设备已有任务 |
| `TN_INVALID` | -2 | SDK 提交的地址或条数校验失败，或查询设备空闲但没有 DONE/ERROR |
| `TN_FAILED` | -3 | 查询到硬件 ERROR，读取 `report.status` 的 `[15:8]` 和 `report.index` 定位错误 |
| `TN_TIMEOUT` | -4 | `tn_wait` 软件等待超时 |
| `TN_VERSION` | -5 | `tn_submit` 读取的 ABI_VERSION 不等于 `0x544e0101` |

`tn_poll` 在 BUSY 时立即返回 `TN_PENDING`；其他状态及 `tn_wait` 的超时路径会填充非空的 `tn_report`。报告包含 `status, index, clocks, fetch_clocks, exec_clocks, read_words, write_words, clock_hz` 八个字段，时间换算为 `clocks / (double)clock_hz` 秒。当前寄存器固定报告 54 MHz，驱动中保留了读取到 0 时使用 27 MHz 的兼容分支。

软件超时不取消 DMA，必须等待设备空闲后才能修改或释放相关指令表、常量及张量缓冲区。指令表中每条指令顺序执行，软件负责跨指令的张量生命周期与量化域匹配。变体操作码能力随 bitstream 确定，驱动的版本检查无法代替这一检查。

源码依据：[驱动接口及返回码](../sdk/include/tiny_npu.h)、[提交和轮询实现](../sdk/bsp/tiny_npu.c)、[SDK NPU 自测](../sdk/tests/npu.c)、[描述符主机参考实现](../tools/tinynpu/tn_model.c)。
