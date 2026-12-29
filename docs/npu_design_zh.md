# TinyNPU RTL 设计说明

下文的取指、写确认和分块顺序以原有配置为准。`-P2 p0` 的跨 OC4 输入复用、成组读和写队列见 [P0 设计及实测](npu_p0_zh.md)。`-P2 p1` 的原生 BL4、预取与读写调度见 [P1 访存优化](npu_p1_memory_zh.md)。`-P2 p2` 的行缓存复用、快速池化和双线性放大见 [P2 窗口优化](npu_p2_window_zh.md)。`-P2 p3` 的分块读取、交错累加和最近邻行复用见 [P3 五算子优化](npu_p3_stream_zh.md)。`-P2 p4` 的普通 3×3 卷积行缓存、相邻点合并和权重预取见 [P4 设计与实测](npu_p4_dense_zh.md)。

本文以仓库当前的 RTL 和 `tiny_npu_ops.h` 为依据，说明 TinyNPU 的硬件结构、数据布局、执行流程和整数运算规则。配置和寄存器详见 [NPU 配置手册](npu_config_zh.md)。文中 MAC 数量、RAM 容量及 DMA 字数由实现推导，实际资源占用、时钟裕量和运行时间需要对指定构建与输入重新测量。

## 1. 系统结构

TinyNPU 是可选的 SoC 外设。`TANG_NPU` 启用后，CPU/AHB/APB 域使用 27 MHz，NPU 与 SDRAM 控制器域使用 54 MHz，FPGA 顶层从同一个 PLL 获取这些时钟及 SDRAM 相位时钟。CPU 通过 APB 从 `0x40005000` 配置 NPU，通过 AHB 访问 `0x30000000` 至 `0x307FFFFF` 的 8 MiB SDRAM。描述符、输入、输出、权重和量化记录均放在 SDRAM。

```mermaid
flowchart LR
    CPU[Ibex / AHB / APB] --> CDC[tn_bridge]
    CDC --> CSR[apb_tiny_npu]
    CDC --> MC[ahb_sdram]
    subgraph NPU[54 MHz TinyNPU]
        CSR --> FE[op_dispatch]
        FE --> ENG[tn_engine]
        ENG --> GEO[tn_geometry]
        ENG --> RAM[tn_operand_cache]
        RAM --> MAC[tn_mac]
        MAC --> POST[tn_post / tn_quant]
        ENG --> GAP[tn_gap]
        ENG --> ROUTE[tn_route]
        ROUTE --> EXT[tn_pool_mean / tn_mul / tn_softmax]
        FE --> MUX[DMA 请求仲裁]
        ENG --> MUX
    end
    MUX --> MC
    MC --> MEM[SDRAM]
```

`tn_bridge` 同时桥接 CPU 发起的 SDRAM 访问和 NPU APB 访问，最多保持一个在途的 CPU 请求。慢域锁存地址、控制和写数据，然后翻转 request 位。快域经两级同步检测请求，访问 APB 寄存器或 SDRAM，完成时锁存结果、错误和 response 位。慢域经两级同步检测应答后结束总线事务。跨域的地址和数据在握手期间保持稳定。`soc_top` 对 NPU/SDRAM 快域使用异步复位和两级同步释放。CPU 通过状态寄存器轮询 NPU 完成状态，当前顶层没有 NPU 完成 IRQ。

源码 [fpga_top.sv](../rtl/fpga/fpga_top.sv) · [soc_top.sv](../rtl/soc_top.sv) · [soc_pkg.sv](../rtl/soc_pkg.sv) · [tn_bridge.sv](../rtl/npu/tn_bridge.sv) · [ahb_to_apb_bridge.sv](../rtl/interconnect/ahb_to_apb_bridge.sv)

### 模块职责

| RTL 文件 | 主要职责 |
| --- | --- |
| [apb_tiny_npu.sv](../rtl/npu/apb_tiny_npu.sv) | CSR 读选择、描述符/执行 DMA 复用、张量 DMA 字计数、可选 DMA 请求/应答寄存器 |
| [op_dispatch.sv](../rtl/npu/op_dispatch.sv) | 描述符表管理、取指、指令头和基址检查、状态及周期计数 |
| [tn_engine.sv](../rtl/npu/tn_engine.sv) | 单算子 FSM、几何初始化、张量 DMA、循环次序、发射和写回 |
| [tn_geometry.sv](../rtl/npu/tn_geometry.sv) | 形状计算、步长/补边、张量槽位和访问跨度检查 |
| [tn_operand_cache.sv](../rtl/npu/tn_operand_cache.sv) | 四库激活 RAM、权重 RAM 及同步读出 |
| [tn_mac.sv](../rtl/npu/tn_mac.sv) | INT8 中心化乘法、INT32 累加及结果选择 |
| [tn_post.sv](../rtl/npu/tn_post.sv) | 按通道量化、裁剪、融合残差/激活、输出打包 |
| [tn_quant.sv](../rtl/npu/tn_quant.sv) | 有符号定点缩放、舍入、INT32 饱和 |
| [tn_gap.sv](../rtl/npu/tn_gap.sv) | 全局均值池化的四通道累加和迭代除法 |
| [tn_route.sv](../rtl/npu/tn_route.sv) | 特征图路由、窗口遍历、LUT RAM、SiLU、扩展算子选择 |
| [tn_pool_mean.sv](../rtl/npu/tn_pool_mean.sv) | 局部均值池化的有效样本累加和除法 |
| [tn_mul.sv](../rtl/npu/tn_mul.sv) | 逐元素乘及广播输入量化 |
| [tn_softmax.sv](../rtl/npu/tn_softmax.sv) | 分类向量的指数查表、归约和概率定点除法 |

## 2. 数据和参数布局

外部 SDRAM 张量采用小端 NHWC4 布局。一个 32 位字保存相邻四个有符号 INT8 通道，最低字节对应组内通道 0。行内按像素从左到右存储，像素内按通道组递增。设输入或输出形状为 `H × W × C`，`G = ceil(C/4)`，则通道 `c` 的字地址和字节位置为

```text
word_offset = (h * W + w) * G + floor(c/4)
byte_lane   = c mod 4
bytes       = H * W * G * 4
```

CONV3 的输入固定为三个 RGB 通道，每像素占一个字，第四字节不参与卷积。一般特征通道数要求 4 对齐。FC 输出和 Softmax 的最后一组可以包含 1 至 3 个真实通道，其余字节按对应输出零点填充。Softmax 的非对齐输入同样按完整的字读取，尾部无效字节不参加归约。

权重按输出四通道组（OC4）、内积项 K、组内输出通道排列。每个 K 项对应一个 32 位权重字，四个字节是四个独立输出通道的有符号 INT8 权重，权重零点固定为 0。`K` 取值如下。

| 模式 | K 项数 | K 项排列 |
| --- | ---: | --- |
| CONV3 | 27 | `[ky][kx][RGB]` |
| PW / FC | `Cin` | `[Cin]` |
| DW | 9 | `[ky][kx]`，每个输出通道使用自身输入通道 |
| DENSE3 | `9*Cin` | `[ky][kx][Cin]` |
| DW5 | 25 | `[ky][kx]`，每个输出通道使用自身输入通道 |

因此权重总字节数为 `4 * ceil(Cout/4) * K`。量化记录按同一 OC4 通道顺序每通道存放 `bias`（有符号 INT32）、`mul`（非负 31 位）、`shift`（0 至 31），每通道 12 字节，每组共 12 个 32 位字。FC 的补齐通道也需要有效的参数记录和权重空间，因为 DMA 按完整 OC4 取数，`tn_engine` 对所有读入的参数进行高位检查。

源码 [tiny_npu_ops.h](../sdk/include/tiny_npu_ops.h) · [tn_geometry.sv](../rtl/npu/tn_geometry.sv) · [tn_operand_cache.sv](../rtl/npu/tn_operand_cache.sv) · [tn_post.sv](../rtl/npu/tn_post.sv)

## 3. 描述符执行与 DMA

### 3.1 取指与检查

ABI v1 指令为 64 字节、16 个 32 位小端字。CPU 写入表基址和指令数量，再敲门铃。`op_dispatch` 逐条执行以下阶段。

1. `IDLE` 接收完整 32 位寄存器写入，检查描述符列表范围和 64 字节对齐。
2. `FETCH` 发起一个字的 DMA 读取，`DATA` 等待应答并写入 `d[word_no]`，重复 16 次。
3. `CHECK` 检查 ABI、操作码、标志、步长及所需地址的区域和字对齐。
4. `EXEC` 保持完整描述符和 `op_valid` 稳定，交给 `tn_engine`。算子成功完成后才推进到下一条，出错则返回 `IDLE` 并置错误码。

在 `EXEC` 的初始化阶段，`tn_geometry` 通过一个寄存输出的 16×16 乘法器依次求输入像素数、输入行距、输入长度、输出像素数、权重长度及输出长度。`tn_engine` 经过 `INIT`、`PITCH`、`XSIZE`、`OSIZE`、`WSIZE`、`YSIZE`、`LAUNCH`、`CHECK_SIZE` 后才进入实际取数循环。几何错误在第一次张量 DMA 前报告。卷积量化记录的非法乘数或移位字段则在 `QWAIT` 收满参数后报告，此时可能已有张量/参数 DMA 活动。

当前指令无条件顺序执行，列表中后一条指令可以直接读取前一条写入 SDRAM 的结果。硬件检查单条的地址、形状与范围，软件仍需负责跨指令张量的存活期、量化域兼容以及参数区、描述符表和张量缓冲区的分配。忙期间写入邮箱会被忽略。

### 3.2 DMA 事务

`apb_tiny_npu` 用 `go = op_valid` 在取指和执行之间选择 DMA 请求。取指每次读一字，执行读取可指定连续或跨距读取。内部接口各字段如下。

| 信号 | 含义 |
| --- | --- |
| `dma_valid`、`dma_ready` | 请求有效、控制器接收请求 |
| `dma_write` | 写方向为 1 |
| `dma_word[20:0]` | SDRAM 内 32 位字偏移，即 CPU 字节地址的 `[22:2]` |
| `dma_count[10:0]` | 读事务总字数 |
| `dma_stride[9:0]` | 读事务相邻两个字的地址间隔，单位为字 |
| `dma_done`、`dma_rdata` | 每个完成字的一次应答及读数据 |
| `dma_wdata` | 单个 32 位写入字，SDRAM 端四个字节写使能均有效 |

一个读请求可以有多次 `dma_done`，上游在最后一次响应前保持请求所有权。`tn_engine` 对权重、量化记录、激活行的数据长度分别控制等待计数。写请求等待最后一个确认后才能结束算子或推进输出地址。SDRAM 控制器在 CPU 请求和 DMA 请求之间仲裁，考虑页边界及刷新。连续读可跨多个内部段，暂停的读事务根据剩余长度和已保存的地址恢复。同一段中 `more_columns` 还受页列号及 5 位 `page_beat` 约束。控制器 `age >= 359` 且底层空闲时发起刷新，优先于新的 CPU/DMA 授权。

启用 `TN_P2_DMA` 时，`apb_tiny_npu` 的单项 pending 寄存器保存 word、write、count、stride 和 wdata，隔开执行状态机和物理控制器。上游的 ready 表示该寄存器可接收，其他握手规则相同。`TN_P2_DMA_ACK` 进一步将应答有效和数据一起延迟一拍。

统计寄存器中的读字数按被接受的 `data_count` 累加，写字数每个被接受的写请求加一，描述符取指和 CPU 访存都不计入读写字数。正常完成时，忙周期数等于取指周期、执行周期及每条指令一拍 `CHECK` 的总和，即 `cycles = mem_wait + exec_wait + count`。`0x30` 返回计数器频率常量 54,000,000 Hz。

源码 [op_dispatch.sv](../rtl/npu/op_dispatch.sv) · [apb_tiny_npu.sv](../rtl/npu/apb_tiny_npu.sv) · [tn_engine.sv](../rtl/npu/tn_engine.sv) · [ahb_sdram.sv](../rtl/memory/ahb_sdram.sv)

## 4. 卷积和全连接计算通路

### 4.1 MAC 核

`tn_mac` 为 4 空间位置 × 4 输出通道的阵列，维护 16 个互相独立的有符号 INT32 累加器。每个普通卷积/PW/FC/DENSE3 计算项选取像素对应的一个输入通道，然后广播到四列，逐列与自身权重相乘。DW/DW5 则每列读取对应的输入通道。输入先减 `zx`，中心化后范围为 -255 至 255，使用有符号 9 位。权重字节符号扩展后参加 9×9 乘法，结果为 18 位有符号数。综合分支显式实例化 Gowin `MULT9X9`，仿真分支使用带输出寄存器的行为乘法。

基础配置拥有 16 个乘法器，每个 DOT 拍处理一个 K 项。`TN_MAC32` 为每个累加器增加第二个乘法器，PW/FC/DENSE3 每拍处理相邻的两个 K 项，两个 18 位乘积在独立的寄存归约拍形成 19 位部分和，再累加至 INT32。CONV3、DW、DW5 仍逐个 K 项推进，第二个权重置零。32 MAC 配置仍产生 16 个累加结果。`sel = {pixel, lane}` 选择一个结果供后处理。

从 `ZERO` 清空累加器，`PRIME` 对齐同步 RAM，接着 `DOT` 发射 K 项。`PIPE1`、`PIPE2` 排空乘法与累加流水线，32 MAC 配置还经过 `REDUCE`。末尾不足 4 个输出位置时，输出状态机只写回有效像素。

源码 [tn_mac.sv](../rtl/npu/tn_mac.sv) · [tn_engine.sv](../rtl/npu/tn_engine.sv)

### 4.2 片上操作数 RAM

四个激活 RAM bank 同步读，每地址保存一个 OC4 字。基础配置每库 1024×32 bit，合计 16 KiB。`TN_DW5` 将每库扩展至 2048×32 bit，合计 32 KiB。普通非空间操作仍按每库最多 1024 字组织 tile，扩大的空间用于增加卷积行缓冲深度。

权重 RAM 在 16 MAC 配置中为 2048×32 bit（8 KiB），32 MAC 配置按偶数/奇数 K 分为两库各 1024×32 bit（合计 8 KiB），从而在一拍同步读出相邻 K 项。`TN_P2_REUSE` 将两库分别扩展至 2048×32 bit，完整驻留容量为 4096 个权重字（16 KiB）。缓存 RAM 不做逐地址复位，执行顺序保证使用前写入所需数据。

### 4.3 CONV3、DW、DW5 的行缓冲

这三种空间卷积按输出通道组扫描整个输出图。每个输出组先读取该组的 K 个权重字和 12 个量化参数字，然后按输入行补充循环行缓存。四库接收相同的行数据，对每个 bank 使用不同的水平读取位置，从而在同一拍返回相邻四个输出窗口所需的字。

每个物理行的宽度为 256 字，基础配置的环缓存有 4 行，启用 `TN_DW5` 时扩大至 8 行。3×3 卷积在左右和上下各保留一格物理 padding，5×5 DW 在各边各保留两格。有效行 `PATCH` 通过 `count=Win`、`stride=xi` 的 DMA 读将一个通道组的整行装入 RAM，CONV3 的 `xi=1` 即一字 RGBX，DW/DW5 的 `xi=Cin/4`。补边由 `PAD` 在本地写入四份 `zx`，对应中心化后的零值。行缓存读取地址为窗口顶行及水平起点，加 tap 坐标和第几个输出像素的 stride 偏移。

每个轴独立允许对称补边。3×3 的轴边界可以是 (1,1)，在 stride=2 且输入轴为偶数时也可以是 (0,1)。DW5 对应 (2,2) 或 (1,2)。后一种使用 SAME_UPPER 形式，执行器调整第一窗口的行/列起点。输出空间长度为 stride=1 时输入长度，stride=2 时向上取半。

### 4.4 PW、FC 和小通道 DENSE3

PW/FC 按像素号模 4 分库，将四个像素的相同通道组放在相同 RAM 地址。每像素 DMA 读 `Cin/4` 个连续字。缓存可以保存多组四像素，先完成一个 tile 的输入加载，再遍历输出组。每个输出组读取一次 K 个权重字和 12 个量化参数字，完成 tile 中所有四像素块的内积。换到下一输出组时复用已经缓存的激活，换输入 tile 时重新从第一组权重开始。

当 `TN_YOLO` 启用时，DENSE3 的小通道路径借用 `tn_route` 生成 3×3 窗口，K 轴按 `[ky][kx][Cin]` 展开。每个在图像内的 tap 通过一次 `Cin/4` 字 DMA burst 直接填入 tile，图像外的 tap 在本地产生 `zx` 字。`tn_route` 在 MAC 和写回期间停止推进，保留下一窗口位置。DENSE3 因此可以直接复用 PW 的 MAC 路径及后处理，启用 `TN_MAC32` 时每拍发射相邻两个 K 项。每像素占 `9*Cin/4` 个缓存字。基础 DENSE3 的几何校验要求 `Cin<=140`，P2 也继续为该通道范围选择这条路径。

FC 仅处理 `Hin=Win=1` 的向量。最后一组真实输出通道外的字节由后处理填为 `zy`。

### 4.5 P2 大通道 DENSE3 与权重复用

`TN_P2_DENSE` 将 `Cin>140` 的 3×3 卷积改为分段执行，仍受 `Cin<=1280`、4 对齐、输入/输出槽位和权重范围约束。循环顺序为输出 OC4 组、输出行、同一行最多四个相邻像素、九个 tap。每个 OC4 组只加载一次量化参数。每个 tap 按四个像素将 `Cin/4` 字的输入 burst 分别填入四库，边界在 `WIDE_BOUNDS` 检测，无效位置在 `WIDE_FILL` 用本地 `zx` 填充，随后读 `Cin` 个权重字并执行 PW 型内积。每个四像素块仅在 `WIDE_TILE` 清空 INT32 累加器一次，中间各 tap 经过排空后保留全部累加值。最后一个 tap 完成才进入 POST 量化。权重 ABI 仍是完整的 `[OC4][tap][Cin][lane]`，几何检查使用完整的 `9*Cin` 计算权重跨度，避免超过 MAX DMA 段长时发生截断。

`TN_P2_REUSE` 对 `144<=Cin<=452` 的大通道 DENSE3 保留当前 OC4 的全部九个 tap 权重，`9*Cin<=4096`。首四像素块仍分段 DMA 读取权重，其最后一个 tap 排空后将该组标记为驻留。后续像素块只重新读取激活，权重按独立的组内绝对 K 索引读取片上缓存。切换 OC4 时清除驻留标记。`Cin>452` 继续按分段方式重读各 tap 权重。驻留仅覆盖当前输出组及当前描述符的执行过程。

源码 [tn_engine.sv](../rtl/npu/tn_engine.sv) · [tn_operand_cache.sv](../rtl/npu/tn_operand_cache.sv) · [tn_geometry.sv](../rtl/npu/tn_geometry.sv) · [tn_route.sv](../rtl/npu/tn_route.sv)

## 5. 定点量化和写回

在有效的量化参数和 INT32 累加范围内，对每个卷积/FC 输出通道采用下式计算。

```text
acc  = sum((x - zx) * w)
s    = sat32(round_away((acc + bias) * mul / 2^shift))
mid  = sat8(s + zm)
```

其中 `round_away` 为最邻近舍入，恰好一半时远离零。`sat32`、`sat8` 分别饱和到有符号 32 位和有符号 8 位范围。`tn_quant` 先执行 32 位加 bias，再乘 31 位非负乘数并产生 64 位有符号乘积，然后取绝对值、移位加半位舍入、恢复符号与 INT32 饱和，五级 valid/tag 与数据同步推进。`acc+bias` 必须由软件保证在 INT32 范围内。量化输出的零点来自描述符的 `zm`，直接输出量化时软件通常令 `zm=zy`。

当 `TN_F_RELU6` 有效时，后处理将 `s+zm` 裁剪至描述符指定的 `clip_min` 与 `clip_max`。这两个边界可以表示 ReLU、ReLU6 或其他 INT8 区间。FC 补尾通道直接写 `zy`。`TN_F_SILU` 依赖 `TN_FUSE_SILU`，要求 `zm=zy=0`，先量化饱和至 INT8，再应用 Q4.4 SiLU，额外增加一拍激活流水级。

独立 ADD（操作码 4）与 PW 融合残差（`TN_F_ADD`）共用 `JOIN` 数据通路。左输入为独立 ADD 读取的 INT8 值（要求 `zx=zm`）或 PW 经过第一次量化后的 `mid`，右输入从 `rhs+(yp-yb)` 读取对应 OC4。两侧分别缩放并舍入，之后再合并。

```text
l = sat32(round_away((left - zm) * lhs_mul / 2^lhs_shift))
r = sat32(round_away((right - zr) * rhs_mul / 2^rhs_shift))
y = sat8(l + r + zy)
```

先对四个左通道发射缩放，再发射四个右通道。`tn_post` 用 34 位有符号和执行合并和零点加法，在打包时饱和。融合残差只允许 PW，并且与裁剪标志、融合 SiLU 互斥。

独立 `TN_RELU6`（操作码 5）在 `VWAIT` 向结果寄存器写入原始输入字的逐通道裁剪值，要求 `zx=zy`。该路径不使用量化流水线。

`tn_post` 以 4 位 `{pixel, lane}` 标签跟踪标量输出，结果存放在 16 个字节寄存器中，输出时按所选像素打包为 OC4。基本配置 `DRAIN` 等待最后一个标签有效。`TN_EARLY_WRITE` 在无残差且一块至少有三个有效像素时，使用四个字就绪标志允许 DMA 提早写回。`TN_POST_OVERLAP` 在发射完前八个标量后将剩余标签发射与写请求状态重叠。每个写请求仍需等待相应 OC4 全部字节就绪。

源码 [tn_quant.sv](../rtl/npu/tn_quant.sv) · [tn_post.sv](../rtl/npu/tn_post.sv) · [tn_engine.sv](../rtl/npu/tn_engine.sv)

## 6. 归约和路由算子

### 6.1 GAP（6）

`tn_gap` 每次处理一组四通道，DMA 逐像素读取一个输入 OC4，地址按 `Cout/4` 递增。四个有符号 INT32 累加器分别累加 `x-zx`。对每个通道，依次求绝对值，在共享恢复余数除法器中迭代 32 拍，按 `2*remainder >= Hin*Win` 舍入后恢复符号并加 `zy`。

```text
y[c] = round_away(sum(x[h,w,c] - zx) / (Hin*Win)) + zy
```

输出为 1×1×C，`Cin=Cout` 且 `zx=zy`，要求输入和输出量化尺度兼容。四个除法结果由 `tn_post` 打包，写入 SDRAM 后开始下一个通道组。

### 6.2 特征图路由（8 至 13）

`TN_YOLO` 扩展包含 UP2、CONCAT、SLICE、MAX5、IM2COL3（RTL 中 `COL3`）和 SiLU。路由状态机使用空间坐标和组号发起 DMA，按输出 NHWC4 顺序写入。运算共用输入/输出相同量化域约束 `zx=zy`，CONCAT 还要求 `zr=zx`。下表为对应的逻辑。

| 操作码 | 运算 |
| ---: | --- |
| 8 UP2 | 最近邻 2 倍上采样，行和列各重复两次，`Cout=Cin` |
| 9 CONCAT | 对每个像素将 X 的 `Cin` 通道放在前面，再追加 RHS 的 `Cout-Cin` 通道，`Cout>Cin` |
| 10 SLICE | 以 D12 指定的首通道为起点，复制 `Cout` 个通道，首通道须 4 对齐且切片在 `Cin` 内 |
| 11 MAX5 | 5×5、stride=1、四边 pad=2 的最大值池化，图像外 tap 跳过，`Cout=Cin` |
| 12 IM2COL3 | 输出 `Cout=9*Cin`，按 `[ky][kx][Cin]` 存储 3×3 展开图，越界填 `zx`，stride=1 或 2 |
| 13 SiLU | 逐字节 Q4.4 SiLU，`zx=zy=0` 且 `Cout=Cin` |

SiLU 以带符号字节 `q` 为输入，其数学结果是 `round(q/(1+exp(-q/16)))`。硬件使用 `a=abs(q)` 与阈值比较得到五种 correction 值（0 至 4），再计算 `max(q,0)-correction`。`a<2` 或 `a>=82` 对应 0。剩余条件依次为 `a<4` 或 `a>=59` 对应 1、`a<7` 或 `a>=46` 对应 2、`a<11` 或 `a>=36` 对应 3，其余为 4。`TN_FUSE_SILU` 可将同一函数用于受指令头允许的 PW、DW、DENSE3 和 DW5（后两项受相应配置约束）。

### 6.3 MAXPOOL、AVGPOOL（15、16）

`TN_POOL` 在 `tn_route` 的窗口遍历中加入局部池化。D12 低字节指定核宽 Kw，次低字节指定核高 Kh，各为 1 至 5，stride=1 或 2。各边 padding 为 0 至 2 且小于对应核长，输出尺寸按 `floor((N + pad_before + pad_after - K) / stride) + 1` 计算。两种池化均只读取图像内 tap，忽略所有补边，输入和输出具有相同通道数及量化域。

最大值池化以 `0x80808080` 初始化 OC4 累计最大值，逐字节做有符号比较。平均池化由 `tn_pool_mean` 用四个 13 位有符号累加器累加有效样本原始 INT8 值，5 位 count 记录有效像素数。最多 25 项，累加和范围为 -3200 至 3175。每通道取绝对值并加 `floor(count/2)`，通过八次逐位除法后恢复符号，得到最邻近、恰好一半时远离零的舍入均值。

### 6.4 LUT（18）

`TN_LUT` 支持由软件生成的 256 字节查找表，D4 和 D5 指向同一个表起始地址。路由器先将 64 个 32 位表字读入同步 RAM，并对输入有符号 INT8 的原始字节位模式进行无符号索引。表项为输出 INT8 字节，输入输出尺度与零点的变换都由软件生成表时完成。每个 OC4 依次索引四个字节，最后拼成输出字。

`TN_LUT16` 额外允许 `Cin=Cout=16` 且 D12=16 的每通道查表模式，4096 字节表由 16 个连续独立的 256 字节表组成，顺序为 `[channel][uint8(x)]`。RAM 深度此时为 1024 个 32 位字，单表模式仍只加载 64 字并固定选择表 0。两种模式分别对应 D12=0 和 D12=16。

### 6.5 MUL（19）

`TN_MUL` 由 `tn_route` 先读取 X 字，再读取相应 RHS 字，交给 `tn_mul`。D14 指定广播模式。0 为逐元素，RHS 地址每字递增。1 为按通道，RHS 每完成一个像素回到起始地址。2 为标量，固定读取 RHS 首字并重复最低字节。输入、输出通道数及空间形状相同。

四个通道连续发射，输入和 RHS 进行有符号 9 位中心化差值相乘，生成 18 位有符号乘积。`tn_quant` 使用 D12 的 `lhs_mul`、D13 的 `lhs_shift` 对乘积进行缩放，bias 固定为零。结果加 `zy`，饱和至 INT8 后写回。

```text
y = sat8(zy + sat32(round_away((x-zx)*(r-zr)*lhs_mul / 2^lhs_shift)))
```

源码 [tn_gap.sv](../rtl/npu/tn_gap.sv) · [tn_route.sv](../rtl/npu/tn_route.sv) · [tn_pool_mean.sv](../rtl/npu/tn_pool_mean.sv) · [tn_mul.sv](../rtl/npu/tn_mul.sv)

## 7. P2 Softmax（20）

`TN_P2_SOFTMAX` 通过 `tn_route` 选择独立 `tn_softmax` 状态机，和主路由 DMA 互斥。本算子仅接受 1×1×C 分类向量，`1<=Cin=Cout<=1280`，输出零点 `zy=-128`。输出量化尺度约定为 1/256，最后一字允许尾通道。D4=D5 指向 256 个 UINT32 指数查表参数（1024 字节），常规表由软件按输入量化尺度 `scale` 及 `beta` 生成。

```text
T[delta] = round(2^20 * exp(-delta * scale * beta))
delta    = max(x) - x[i]           // 0..255
E[i]     = min(T[delta], 2^20)
S        = sum(E[i])               // 只包含 C 个真实类别
p[i]     = min(255, round(256*E[i]/S))
y[i]     = p[i] - 128
```

表装载时每个表项被限制在 0 至 2^20 之间，保存于 256×21 bit 的同步读 RAM。最大总和为 `1280*2^20 = 1342177280`，适合 31 位无符号累加器。输入零点在差值 `max(x)-x[i]` 中抵消，无需显式乘减。执行顺序如下。

| 阶段 | RTL 状态 | 运算与访存 |
| --- | --- | --- |
| 查表参数装载 | `TABLE_REQ` → `TABLE_WAIT` | 逐字加载 256 个表项 |
| 扫描最大值 | `MAX_REQ` → `MAX_WAIT` → `MAX_BYTE` | 逐 OC4 读输入，每拍检查一个真实 INT8 类别，初值 -128 |
| 指数求和 | `SUM_REQ` → `SUM_WAIT` → `SUM_LOOKUP` → `SUM_ADD` | 第二次读取输入，以每个真实类别的差值查表并累加 |
| 概率计算 | `OUT_REQ` → `OUT_WAIT` → `OUT_LOOKUP` → `DIV_START` → `DIV_STEP` → `DIV_ROUND` → `PACK` | 第三次读取输入，查表并对每个真实类别计算 Q0.8 概率 |
| 打包写回 | `WRITE_REQ` → `WRITE_WAIT` | 概率低八位异或 `0x80` 转为 INT8 编码，无效尾字节保持 `0x80` |

`DIV_STEP` 用恢复余数算法从 `E[i]` 逐拍产生八位商，随后 `DIV_ROUND` 再比较二倍余数进行半单位舍入，商饱和至 255。`S=0` 或 `E[i]=0` 时概率直接为 0，`E[i]>=S` 且两者非零时直接取 255，省略八步除法。结果为各类别独立量化舍入的近似概率，反量化概率的总和可与 1 存在差异。

单条有效 Softmax 的张量 DMA 字计数可以从状态机直接得到 `read_words = 256 + 3*ceil(C/4)`、`write_words = ceil(C/4)`。这两个值不含前端读取的 16 个描述符字。执行周期随各类别是否采用快速除法分支及 DMA 等待变化。

源码 [tn_softmax.sv](../rtl/npu/tn_softmax.sv) · [tn_route.sv](../rtl/npu/tn_route.sv) · [tn_geometry.sv](../rtl/npu/tn_geometry.sv)

## 8. 几何边界与内存

主常量区从 `0x30000000` 到 `0x3038FFFF`。张量主槽 A、B、C 分别始于 `0x30390000`、`0x304D0000`、`0x30610000`，每槽 1.25 MiB。描述符表从 `0x30750000` 起，基础配置允许表延伸至 SDRAM 末端，YOLO 配置将表终点限定到 `0x30760000` 并在其后提供 10 个 64 KiB 的扩展张量槽。张量 X 和 Y 基址必须落在合法槽首且相互不同。ADD、融合残差、CONCAT、MUL 的 RHS 还需要合法槽基址且不能等于 Y。`TN_MUL` 配置允许卷积权重和量化记录同时放在第二常量区 `[0x30630000, 0x30750000)`，这会将 C 的可用张量空间限制为 128 KiB，必须由软件在整个列表范围内保证该生命周期约束。

`tn_geometry` 基本输入范围为 `1<=Hin,Win<=224` 及 `1<=Cin,Cout<=1280`，逐算子检查通道对齐、输出形状、补边以及输入输出访问跨度。主槽输入、输出长度分别不超过 `0x50000` 个字，扩展槽分别不超过 `0x4000` 个字，部分双输入算子另有 RHS 跨度检查。全部参数也需要满足对应区间边界。软件要为每个张量的所有真实通道及 OC4 尾部预留空间，并按操作码量化规则准备描述符，同时维护全图分配约束。由于 `ipix`、`opix` 采用 16 位寄存器，尤其是 UP2 的输出像素数可能超过 65535，软件应以完整精度核算输出空间和实际大小，避免超过槽容量。

源码 [tn_geometry.sv](../rtl/npu/tn_geometry.sv) · [op_dispatch.sv](../rtl/npu/op_dispatch.sv) · [tiny_npu_ops.h](../sdk/include/tiny_npu_ops.h)

## 9. 可选流水线和验证入口

配置宏决定实际综合的模块和流水级，较完整的宏集合才能启用上文全部算子。以下选项直接改变执行路径或时序边界。

| 宏 | 行为 |
| --- | --- |
| `TN_MAC32` | 双 K 发射、乘积归约寄存级及偶奇权重分库 |
| `TN_EARLY_WRITE` / `TN_POST_OVERLAP` | 分字就绪、在满足条件时使量化尾部与输出 DMA 重叠 |
| `TN_ROUTE_REG` | 在路由启动时寄存 dense/pool/col/step2 解码 |
| `TN_P2_TIMING` | 窗口坐标和边界判断拆拍，增加 `CHECK_TAP` |
| `TN_P2_DENSE` | 大通道 DENSE3 分 tap 路径、几何参数寄存化 |
| `TN_P2_REUSE` | 大通道 DENSE3 特定 Ci 范围权重驻留 |
| `TN_P2_DMA` / `TN_P2_DMA_ACK` | 物理 DMA 请求/应答路径寄存 |
| `TN_P2_CPU_RDATA` | 在慢域本地寄存 CPU 读数据及错误，利用同步握手已经提供的延迟 |
| `TN_P2_POST_CLIP` | 独立 RELU 使用原生 INT8 裁剪比较器 |

功能与整数计算的验证入口包括 [C11 参考模型](npu_c_model_zh.md)、RTL/SDRAM 差分驱动 [tb_npu.cpp](../dv/tb_npu.cpp)、MAC 单元测试 [tb_tn_mac.sv](../dv/tb_tn_mac.sv)、裁剪比较测试 [tb_tn_clip.sv](../dv/tb_tn_clip.sv) 及实际板端调用 [npu.c](../sdk/tests/npu.c)、[board_app.c](../sdk/app/u55_models/board_app.c)。使用和配置文档给出对应执行方式。当前文档中的功能支持范围由模块条件宏、前端指令头检查及几何校验共同确定，性能及板端结果应在目标构建下独立复测。
