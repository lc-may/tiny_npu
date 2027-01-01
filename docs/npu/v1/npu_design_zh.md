# TinyNPU RTL 设计说明

[寄存器与配置](npu_config_zh.md) · [ISA 与 C 模型](npu_isa_zh.md) · [软件工具链](npu_toolchain_zh.md) · [验证指南](npu_verification_zh.md)

当前硬件使用 P6 的 32 路 INT8 MAC、BL4 SDRAM 通路和 22 个操作码。[ONNX 编译器](npu_toolchain_zh.md)为同一硬件生成指令表。图中箭头表示 CPU 配置、DMA 请求和引擎内部数据流。本文的容量指 RTL 数组的逻辑位数，整机资源和时序要看布局布线报告。

## 1. 系统结构

TinyNPU 是可选的 SoC 外设。`TANG_NPU` 启用后，CPU/AHB/APB 域使用 27 MHz，NPU 与 SDRAM 控制器域使用 54 MHz，FPGA 顶层从同一个 PLL 获取这些时钟及 SDRAM 相位时钟。CPU 通过 APB 从 `0x40005000` 配置 NPU，通过 AHB 访问 `0x30000000` 至 `0x307FFFFF` 的 8 MiB SDRAM。描述符、输入、输出、权重和量化记录均放在 SDRAM。

```mermaid
flowchart LR
    CPU[Ibex / AHB / APB 27 MHz] --> CDC[tn_bridge]
    CDC --> CSR[apb_tiny_npu]
    CDC --> MC[ahb_sdram]
    subgraph NPU[54 MHz TinyNPU]
        CSR --> FE[op_dispatch]
        FE --> ENG[tn_engine]
        ENG --> GEO[tn_geometry]
        ENG --> ROW[tn_dense_rows]
        ROW --> RAM[tn_operand_cache]
        ENG --> RAM
        RAM --> MAC[tn_mac]
        MAC --> POST[tn_post / tn_quant]
        RAM --> WIN[tn_window]
        ENG --> GAP[tn_gap]
        GAP --> POST
        ENG --> ROUTE[tn_route]
        ROUTE --> EXT[tn_pool_mean / tn_softmax]
        ROUTE -->|SiLU| POST
        FE -->|取指| DMA[tn_mem_dma]
        ENG -->|权重与张量| DMA
    end
    DMA --> MC
    MC --> BL4[tn_sdram_bl4] --> MEM[8 MiB SDRAM]
```

`tn_bridge` 同时桥接 CPU 发起的 SDRAM 访问和 NPU APB 访问，最多保持一个在途的 CPU 请求。慢域锁存地址、控制和写数据，然后翻转 request 位。快域经两级同步检测请求，访问 APB 寄存器或 SDRAM，完成时锁存结果、错误和 response 位。慢域本地寄存返回值和错误，待应答位经两级同步后结束总线事务。跨域的地址和数据在握手期间保持稳定。`soc_top` 对 NPU/SDRAM 快域使用异步复位和两级同步释放。CPU 通过状态寄存器轮询 NPU 完成状态，当前顶层没有 NPU 完成 IRQ。

源码 [fpga_top.sv](../../../rtl/fpga/fpga_top.sv) · [soc_top.sv](../../../rtl/soc_top.sv) · [soc_pkg.sv](../../../rtl/soc_pkg.sv) · [tn_bridge.sv](../../../rtl/npu/v1/tn_bridge.sv) · [ahb_to_apb_bridge.sv](../../../rtl/interconnect/ahb_to_apb_bridge.sv)

### 模块职责

| RTL 文件 | 主要职责 |
| --- | --- |
| [apb_tiny_npu.sv](../../../rtl/npu/v1/apb_tiny_npu.sv) | CSR 读选择、描述符/执行 DMA 复用、统计控制器接受的张量 DMA 字数 |
| [op_dispatch.sv](../../../rtl/npu/v1/op_dispatch.sv) | 描述符表管理、取指、指令头和基址检查、状态及周期计数 |
| [tn_engine.sv](../../../rtl/npu/v1/tn_engine.sv) | 单算子 FSM、几何初始化、张量 DMA、循环次序、发射和写回 |
| [tn_geometry.sv](../../../rtl/npu/v1/tn_geometry.sv) | 形状计算、步长/补边、张量槽位和访问跨度检查 |
| [tn_operand_cache.sv](../../../rtl/npu/v1/tn_operand_cache.sv) | 四库激活 RAM、权重 RAM 及同步读出 |
| [tn_mac.sv](../../../rtl/npu/v1/tn_mac.sv) | INT8 中心化乘法、双 K 归约、30 位累加与 INT32 符号扩展 |
| [tn_post.sv](../../../rtl/npu/v1/tn_post.sv) | 按通道量化、裁剪、融合残差/激活、输出打包 |
| [tn_quant.sv](../../../rtl/npu/v1/tn_quant.sv) | 有符号定点缩放、舍入、INT32 饱和 |
| [tn_gap.sv](../../../rtl/npu/v1/tn_gap.sv) | 全局均值池化的四通道累加和迭代除法 |
| [tn_route.sv](../../../rtl/npu/v1/tn_route.sv) | 特征图路由、窗口遍历、LUT RAM、SiLU、扩展算子选择 |
| [tn_pool_mean.sv](../../../rtl/npu/v1/tn_pool_mean.sv) | 局部均值池化的有效样本累加和除法 |
| [tn_mem_dma.sv](../../../rtl/npu/v1/tn_mem_dma.sv) | 读写队列、双缓冲、ADD/MUL/EW 输入预取和广播 |
| [tn_dense_rows.sv](../../../rtl/npu/v1/tn_dense_rows.sv) | 固定 3×3 普通卷积短行缓存 |
| [tn_window.sv](../../../rtl/npu/v1/tn_window.sv) | 复用激活 RAM 的快速池化、最近邻与双线性放大 |
| [ahb_sdram.sv](../../../rtl/memory/ahb_sdram.sv) | 仲裁 CPU 和 DMA、页内连续访问、跨段续读和刷新 |
| [tn_sdram_bl4.sv](../../../rtl/memory/tn_sdram_bl4.sv) | BL4 引脚时序、数据采样与尾拍屏蔽 |
| [tn_softmax.sv](../../../rtl/npu/v1/tn_softmax.sv) | 分类向量的指数查表、归约和概率定点除法 |

## 2. 数据和参数布局

外部 SDRAM 张量采用小端 NHWC4 布局。一个 32 位字保存相邻四个有符号 INT8 通道，最低字节对应组内通道 0。行内按像素从左到右存储，像素内按通道组递增。设输入或输出形状为 `H × W × C`，`G = ceil(C/4)`，则通道 `c` 的字地址和字节位置为

```text
word_offset = (h * W + w) * G + floor(c/4)
byte_lane   = c mod 4
bytes       = H * W * G * 4
```

CONV3 的输入固定为三个 RGB 通道，每像素占一个字，第四字节不参与卷积。一般特征通道数要求 4 对齐。设置 `TN_F_VIEW` 时，公式中的 `G` 取父张量通道数除以 4，起始地址包含本视图的通道偏移。FC 输出和 Softmax 的最后一组可以包含 1 至 3 个真实通道，其余字节按对应输出零点填充。Softmax 的非对齐输入同样按完整的字读取，尾部无效字节不参加归约。

权重按输出四通道组（OC4）、内积项 K、组内输出通道排列。每个 K 项对应一个 32 位权重字，四个字节是四个独立输出通道的有符号 INT8 权重，权重零点固定为 0。`K` 取值如下。

| 模式 | K 项数 | K 项排列 |
| --- | ---: | --- |
| CONV3 | 27 | `[ky][kx][RGB]` |
| PW / FC | `Cin` | `[Cin]` |
| DW | 默认 9，显式窗口 `Kh×Kw` | `[ky][kx]`，每个输出通道使用自身输入通道 |
| DENSE3 | 默认 `9×Cin`，显式窗口 `Kh×Kw×Cin` | `[ky][kx][Cin]` |
| DW5 | 25 | `[ky][kx]`，每个输出通道使用自身输入通道 |

因此权重总字节数为 `4 * ceil(Cout/4) * K`。量化记录按同一 OC4 通道顺序每通道存放 `bias`（有符号 INT32）、`mul`（非负 31 位）、`shift`（0 至 31），每通道 12 字节，每组共 12 个 32 位字。FC 的补齐通道也需要有效的参数记录和权重空间，因为 DMA 按完整 OC4 取数，`tn_engine` 对所有读入的参数进行高位检查。

源码 [tiny_npu_ops.h](../../../sdk/include/tiny_npu_ops.h) · [tn_geometry.sv](../../../rtl/npu/v1/tn_geometry.sv) · [tn_operand_cache.sv](../../../rtl/npu/v1/tn_operand_cache.sv) · [tn_post.sv](../../../rtl/npu/v1/tn_post.sv)

## 3. 描述符执行与 DMA

### 3.1 取指与检查

CPU 将描述符写入 `[0x30750000, 0x30760000)`，设置基址、条数并启动。每条指令占 16 个小端 32 位字，基址按 64 字节对齐。前端 [`op_dispatch`](../../../rtl/npu/v1/op_dispatch.sv) 顺序执行，遇到错误即停止，保留已完成的写入。忙期间写寄存器会被忽略，读操作仍可轮询。

| 状态 | 操作 | 完成条件或失败结果 |
| --- | --- | --- |
| `IDLE` | 检查列表范围、对齐和条数。从区间首地址起最多容纳 1024 条 | 错误 1，不发起取指 |
| `FETCH → DATA` | 一次请求连续 16 字，逐拍按有效应答写入 `d[0..15]` | 等待最后一个有效字 |
| `CHECK` | 检查 ABI、操作码、步长、标志组合及所需基址 | 指令头错误 2 优先于基址错误 3 |
| `EXEC` | 保持 `op_valid` 和整条描述符，启动执行器。当前算子完成且 DMA 排空后才可取下一条 | 几何、跨度或量化记录错误 4 |

[`tn_engine`](../../../rtl/npu/v1/tn_engine.sv) 通过 [`tn_geometry`](../../../rtl/npu/v1/tn_geometry.sv) 中同一个寄存输出的 16×16 乘法器计算像素数、行距、张量和权重跨度。显式窗口先走 `KAREA → KDOT` 求核面积和 K，然后与其他指令一样经过 `INIT → PITCH → XSIZE → OSIZE → WSIZE → YSIZE → LAUNCH → CHECK_SIZE`。EW 在权重长度计算阶段检查广播后的 RHS 跨度。几何不合法时不会发起张量请求。量化记录的乘数或移位量在 `QWAIT` 接收完整 OC4 参数后才检查，此时可能已写出早先的分块。

### 3.2 请求队列与完成条件

[`apb_tiny_npu`](../../../rtl/npu/v1/apb_tiny_npu.sv) 根据 `go=op_valid` 选择取指或执行请求。[`tn_mem_dma`](../../../rtl/npu/v1/tn_mem_dma.sv) 将请求送入 4 项读队列和 8 项写队列。控制器接口使用以下信号。

| 信号 | 含义 |
| --- | --- |
| `dma_valid`、`dma_ready` | 同拍有效时控制器接受请求，等待期间保持请求内容 |
| `dma_word[20:0]` | SDRAM 内 32 位字偏移，即 CPU 字节地址的 `[22:2]` |
| `dma_count[10:0]`、`dma_stride[9:0]` | 本次读的字数及相邻访问间隔，均以字为单位 |
| `dma_write`、`dma_wdata` | 每项写请求保存一个完整 OC4 字 |
| `dma_done`、`dma_rdata` | 每个有效字完成一次应答，读数据随应答返回 |

写数据入队后，`YREQ` 可推进到下一输出，路由器通过 `posted_ack` 得到本地确认。物理写仍由 DMA 跟踪。常规读请求在先前的写排空后才发给控制器。只有读写槽分离的 ADD、MUL 和 EW 向量路径可在写队列深度低于 4 时优先预取。最后一项写收到物理应答且读写队列与在途事务全部清空后，`drained` 才允许 `DONE` 或 `ERROR` 结束指令。

### 3.3 SDRAM 与统计

[`ahb_sdram`](../../../rtl/memory/ahb_sdram.sv) 在 CPU 请求与 DMA 之间仲裁，长读按页拆分，每段最多 32 个有效字。跨越 256 字页边界或达到段长上限时保留剩余长度和下一字地址，等待重新授权。同页且已有后续写排队时可接续写入，遇到 CPU 待处理请求或刷新到期则结束该段。刷新计数 `age≥359` 且底层空闲时优先发刷新。

[`tn_sdram_bl4`](../../../rtl/memory/tn_sdram_bl4.sv) 使用顺序 BL4 和 CL2。连续访问在同一突发内沿用隐式拍，跨距访问和四字边界根据下一地址补发列命令。未使用的读尾拍被丢弃，写尾拍通过 DQM 屏蔽。SDRAM 使用 180° 相移时钟，DQ 在控制器时钟下降沿采样。

正常完成且计数器未回绕时，`CYCLES = FETCH_CYCLES + EXEC_CYCLES + LIST_COUNT`，每条指令另有一拍 `CHECK`。在 `go && dma_valid && dma_ready` 时读计数累加 `dma_count`、写计数加一。两者排除取指、CPU 访问和无效尾拍。有效 DMA 字节数为 `4 × (READ_WORDS + WRITE_WORDS)`。`CLOCK_HZ` 返回 54,000,000，计时单位与 27 MHz 的 CPU 定时器不同。

## 4. 卷积和全连接通路

### 4.1 MAC 阵列

[`tn_mac`](../../../rtl/npu/v1/tn_mac.sv) 为 4 个空间位置 × 4 个输出通道的阵列，共 16 个独立累加器。每个累加器配一对有符号 9×9 乘法器。PW、FC、DENSE3 每拍发射相邻两个 K 项，峰值 32 次乘加。CONV3、DW、DW5 每拍推进一个 K 项，将第二路权重置零，最多 16 次有效乘加。CONV3 和普通卷积把选中的输入字节广播给四列，DW 和 DW5 每列取对应通道。

输入减 `zx` 后为 −255 至 255，权重为有符号 INT8。单个乘积绝对值不超过 32,640。Gowin `MULT9X9` 的 18 位输出取低 16 位作为有符号乘积，两项归约到 17 位。最大的固定普通卷积内积长度为 `9×1280`，因此 `|sum|≤376,012,800<2^29`，用 30 位有符号累加器即可。`sel={pixel,lane}` 选择一路结果，符号扩展到 INT32 后才加偏置。

普通块从 `ZERO` 清空累加器，经 `PRIME` 对齐同步 RAM，`DOT` 发射 K 项，`PIPE1 → PIPE2 → REDUCE` 排空。分 tap 路径只在 `WIDE_TILE` 清零一次，所有 tap 完成后才量化。尾块不足四个输出位置时，只写有效位置。

### 4.2 片上存储

| 存储 | 组织方式 | 逻辑容量 | 使用方式 |
| --- | --- | ---: | --- |
| [激活 RAM](../../../rtl/npu/v1/tn_operand_cache.sv) | 4 库，每库 2048×32 bit | 32 KiB | 空间卷积复制相同行，分块卷积按像素分库，快速窗口按行分库 |
| [权重 RAM](../../../rtl/npu/v1/tn_operand_cache.sv) | 偶、奇 K 两库，每库 2048×32 bit | 16 KiB | 同拍读取相邻 K，按路径选择双缓冲、原位预取或整组驻留 |
| [普通 3×3 行缓存](../../../rtl/npu/v1/tn_dense_rows.sv) | 4 行，每行 128 字 | 2 KiB | 短行跨窗口、跨分块复用 |
| [LUT](../../../rtl/npu/v1/tn_route.sv) | 1024×32 bit | 4 KiB | 共享 256 项或 16 张通道表 |
| [Softmax 指数表](../../../rtl/npu/v1/tn_softmax.sv) | 256×21 bit | 672 B | 装入时限幅到 Q20 的 1 |

上表合计 55,968 B，约 54.66 KiB。统计不含向量 DMA 双缓冲、队列、GAP 部分和及寄存器。Ibex 的 32 KiB SRAM 独立于这些数组。激活和权重 RAM 使用同步读，复位不逐地址清零，由调度器保证先写后读。

### 4.3 空间卷积

CONV3、DW、DW5 以 OC4 为外循环，每组先读取 K 个权重字和 12 个量化参数字，再扫描输出图。`PATCH` 以 `count=Win` 读入一个通道组的整行。RGBX 的跨距为 1 字，DW 和 DW5 为每像素的物理通道组数，输入视图按父张量取跨距。四个激活库写入相同数据，读出时各自选择水平偏移，从而同时取得最多四个相邻窗口的同一 tap。

默认环形布局为每库 8 行 × 256 字。固定 3×3、5×5 用 `PAD` 在本地填充 `zx`，可按轴选择对称补边或 stride=2 偶数轴的 SAME_UPPER。显式 DW 的窗口和采样规则见[参数编码](npu_isa_zh.md#参数化卷积窗口)。纵向有效核长超过 8 时改用 16 行 × 128 字，要求 `Win≤114`，为左右各 7 个补边留空间。只装入截至最后一个窗口所需的输入行。

### 4.4 分块计算和固定 3×3 的路径选择

PW、FC 和分块 DENSE3 先装入一个空间块的激活，再遍历全部输出组。每个输出位置的展开数据为 `K/4` 个字，按像素号模 4 分配激活库。每库可用 2048 字，单字像素时为避免计数回绕限制为 1024 字。每块最多有 `4 × floor(容量字数 / (K/4))` 个输出位置。紧凑 PW 在剩余至少 4 个像素时可合并读取四个相邻像素，输入视图有通道间隙时逐像素读取。FC 只处理 1×1 向量。

| DENSE3 条件 | 激活组织与循环次序 |
| --- | --- |
| 设置 `TN_F_WINDOW` | `Kh×Kw×Cin≤2044`。由 `tn_route` 按核高宽、独立步长、膨胀率和四边补齐生成窗口，按分块路径复用激活 |
| 固定 3×3，`Cin≤140` | 按空间分块，块内复用激活计算所有 OC4 |
| 固定 3×3，`144≤Cin≤452` 且 `Cout≥8` | 同样按空间分块。完整一组 `9×Cin≤4068` 个权重字可装入权重 RAM |
| 固定 3×3，`144≤Cin≤452` 且 `Cout=4` | 按 tap 分段，首次取齐九个 tap 的权重后驻留，后续像素块只重读有效输入 |
| 固定 3×3，`Cin>452` | 按 tap 分段，每个水平像素块重新加载各 tap 的权重 |

固定 3×3 分块路径中，`Win×Cin/4≤128` 时按整行加载到 `tn_dense_rows`，再按 `[ky][kx][Cin/4]` 顺序送出展开数据。行加载进度在分块之间保留。更长的行由 `tn_route` 遍历，内部窗口将同一行的三个相邻 tap 合为一个读请求，边界逐 tap 处理。越界位置在本地填 `zx`，卷积不需要向 SDRAM 写中间展开图。

分段路径以 OC4、输出行、水平最多四个像素、九个 tap 为循环次序。每个 tap 按像素将 `Cin/4` 字输入装入四库，边界处用 `WIDE_FILL` 生成补齐字。每组量化参数只装一次，累加器跨 tap 保留结果。权重始终按完整的 `[OC4][ky][kx][Cin][lane]` 存放，校验参数跨度时也使用完整 K。

### 4.5 权重预取与融合取舍

对没有融合残差的 PW 和分块 DENSE3，执行器可在当前 OC4 结束前预取同一块的下一组权重。`K<2048` 时使用两个各含 2048 字的槽，在剩余不超过 8 个像素时尝试读下一组。更大的 K 没有空闲槽，最后四像素块消费前四项后，可用已读过的前缀原位预取下一组的前 2044 个字。普通装入路径也会将过长的权重读在 2044 字处分段。

融合 ADD 会占用读通路，禁用上述预取。[残差调度器](../../../tools/tinynpu/v1/optimizations/residual_fusion.py)将少一次中间写回及读取的收益，与损失的预取机会一起估算。即使能编码进一条描述符，也可能保留两条指令。该估算用于选程序，实际周期由 RTL 或板端计数器给出。

## 5. 共享后处理和向量通路

### 5.1 定点缩放与融合顺序

[`tn_quant`](../../../rtl/npu/v1/tn_quant.sv) 每拍接受一个标量。五级有效位和标签跟随数据推进。第一拍将 INT32 点积与 bias 相加，向量运算则绕过偏置加法器。之后生成 64 位乘积，取绝对值、检测溢出、按移位量舍入并恢复符号。半值远离零，结果饱和到 INT32。软件须保证点积加偏置后仍落在 INT32 内，越界时硬件和 C 模型都会按 32 位补码回绕。

```text
scale(v, m, s) = sat32(round_away(signed32(v) × m / 2^s))
mid = sat8(scale(Σ((x − zx) × w) + bias, mul, shift) + zm)
```

[`tn_post`](../../../rtl/npu/v1/tn_post.sv) 先生成每个 MAC 通道的 INT8 结果 `mid`。对 CONV3、PW、DW、DW5、DENSE3，可依次选择 **同形残差 → 区间裁剪 → SiLU**。FC、ADD、MUL、EW 可选后两步。残差以饱和后的 `mid` 为左输入。未融合残差时一般设置 `zm=zy`。融合 SiLU 要求激活输入和输出都采用 Q4.4，`zy=0`，没有残差的 MAC 还要求 `zm=0`。FC 的物理补位固定写 `zy`。

### 5.2 ADD、MUL、EW 与广播

ADD、MUL、EW 通过 `tn_mem_dma` 的两组缓冲获取左右操作数。每组包含 X 和 RHS 各 8 个 OC4 字，生产者装入下一块时消费者可读取当前块。EW 的 H/W 广播通过地址回卷实现，C 广播时每个输出像素按最多 32 个通道分块，每块只读一个 RHS 字，低字节复制到四个通道。独立 MUL 另用 D14 指定逐元素、逐通道或标量模式，标量模式将读跨距设为零。编码和长度见[EW 运算与广播](npu_isa_zh.md#ew-运算与广播)。

- 独立 ADD 和 EW 的 ADD/SUB 使用 `L=X`，要求 `zx=zm`。卷积融合 ADD 使用 `L=mid`，RHS 按输出位置读取。`JOIN` 前四拍缩放左路，后四拍缩放右路。两路分别舍入并饱和到 INT32 后，用 34 位加减和加零点，避免对 INT32 最小值直接取负。
- MUL 与 EW 的乘法先分别去除零点，将两个 9 位有符号数相乘后再缩放。EW 的 MIN/MAX 要求输入输出共用量化域，用比较结果通过单位缩放路径。三者只发射 `JOIN` 的 4–7 号标签。
- 独立 RELU6 在 `VWAIT` 中直接裁剪四个 INT8 字节，跳过量化流水线。

```text
l = scale(L − zm, D12, D13)
r = scale(rhs − zr, D14, D15)
ADD = sat8(l + r + zy)
SUB = sat8(l − r + zy)
MUL = sat8(scale((x − zx) × (rhs − zr), D12, D13) + zy)
```

### 5.3 输出打包与写回

`tn_post` 用 4 位 `{pixel,lane}` 标签跟踪 16 个结果字节，每个 OC4 字都有就绪位。无残差且有至少三个有效像素时，发射前八个标量后就可以将尾部量化与 `YREQ` 重叠。写入队列前必须等选中像素的四个字节都就绪。残差路径在 `POST` 初始拍可预读第一个 RHS 字，并在 `JOIN` 第 7 拍尝试预读下一字。只有完整中间块就绪后才进行残差缩放。融合 SiLU 只作用在最终饱和或裁剪后的结果上。

## 6. 归约、重采样和路由

### 6.1 GAP

[`tn_gap`](../../../rtl/npu/v1/tn_gap.sv) 的目标是 `round_away(Σ(x−zx)/(Hin×Win))+zy`，要求输入输出同尺度且 `zx=zy`。实际硬件将每个字节的最高位取反，累加无符号的 `x+128`。最大和为 `224×224×255 < 2^24`，四路各用 16 项、每项 24 位的部分和存储。除法器每通道迭代 8 次生成商，再按余数舍入。刚好一半时按相对零点的方向取整，最后恢复 INT8 编码。

通道组不超过 16 且总输入字数小于 65,536 时，DMA 连续读取交错的 OC4 组，按组号累加。其他情况逐组扫描，按 `C/4` 字跨距读取。两种模式均只读一遍有效输入并写出一个 1×1×C 向量。

### 6.2 快速窗口与通用池化

[`tn_window`](../../../rtl/npu/v1/tn_window.sv) 复用激活 RAM 暂存输入行。快速路径要求行距 `Win×Cin/4≤2047` 字。不同操作的边界处理如下。

| 算子 | 快速路径 | 其余情况 |
| --- | --- | --- |
| UP2 | 每输入行读一次，水平和垂直各重复两次 | 更长的行由通用路由按输出位置读取 |
| BILINEAR2 | 非对称坐标，每轴取 `floor(i/2)` 和 `ceil(i/2)`，末端夹紧。四个原始 INT8 值求和后只舍入一次 | 超过行距上限时拒绝指令 |
| 2×2 AVGPOOL | stride=2 且无补边时按两行归约，只读窗口覆盖的行列 | 交给通用池化 |
| 3×3 MAXPOOL | stride=2 且无补边时复用相邻窗口共享的行 | 交给通用池化 |

通用 MAXPOOL、AVGPOOL 与固定 MAX5 在 [`tn_route`](../../../rtl/npu/v1/tn_route.sv) 中逐 tap 检查边界，只使用有效像素。MAX 以每通道 −128 初始化。AVGPOOL 的 [`tn_pool_mean`](../../../rtl/npu/v1/tn_pool_mean.sv) 用四个 13 位有符号累加器求原始 INT8 之和，按实际样本数做八次逐位除法，半值远离零。它与 GAP 的舍入原点不同，非零零点下可能产生一个量化单位的差异。

### 6.3 路由与激活

`tn_route` 在启动时锁存运算类别和步长，窗口使用 `PREP → CHECK_TAP` 将坐标计算与边界处理拆开。DENSE3 只借用此模块生成输入窗口，MAC 计算时暂停推进。其余路由操作按 OC4 顺序写回。

- CONCAT 在每个像素先复制 X 再复制 RHS。SLICE 从 D12 指定的 4 对齐通道开始复制。若生产者或消费者能直接使用通道视图，[视图优化](../../../tools/tinynpu/v1/optimizations/tensor_views.py)可消除这类中间复制。
- IM2COL3 显式输出 `[ky][kx][ic]` 排列的 3×3 展开图，图像外补 `zx`。展开后 `Cout=9×Cin`，仍受通道和槽容量限制。
- LUT 在计算前装入 64 个共享表字或 1024 个逐通道表字，以输入的无符号字节为索引。逐通道表只支持 `Cin=Cout=16`。表项直接是输出 INT8 编码。
- 独立和融合 SiLU 共用一个整数函数。对 Q4.4 输入码 `q`，先根据 `abs(q)` 选择 0–4 的修正量，再从 `max(q,0)` 中扣除。全部 256 个输入均与 `round(q/(1+exp(−q/16)))` 一致。

## 7. Softmax（20）

`tn_route` 为操作码 20 选择独立的 `tn_softmax` 状态机，和主路由 DMA 互斥。本算子仅接受 1×1×C 分类向量，`1<=Cin=Cout<=1280`，输出零点 `zy=-128`。输出量化尺度约定为 1/256，最后一字允许尾通道。D4=D5 指向 256 个 UINT32 指数查表参数（1024 字节），常规表由软件按输入量化尺度 `scale` 及 `beta` 生成。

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

源码 [tn_softmax.sv](../../../rtl/npu/v1/tn_softmax.sv) · [tn_route.sv](../../../rtl/npu/v1/tn_route.sv) · [tn_geometry.sv](../../../rtl/npu/v1/tn_geometry.sv)

## 8. 地址边界与编译器职责

[`tn_geometry`](../../../rtl/npu/v1/tn_geometry.sv) 检查输入每轴 1–224、输入输出通道 1–1280，并按操作码核对输出形状。两种 2 倍放大的输出像素数可能超过 65,535，校验时直接用完整输入面积乘以四倍输出组数。显式 DENSE3 限制 `Kh×Kw×Cin≤2044`，固定 3×3 的分段路径可处理更长内积。

主槽 A、B、C 各 1.25 MiB，另有 10 个 64 KiB 扩展槽。输入和输出不能共享父槽。卷积与 FC 可将权重和量化参数一起放入 C 槽尾部的第二常量区，此时 C 槽整图可用于张量的空间只有前 128 KiB。视图按完整父张量检查跨度，仅写指定通道。EW 则按广播后的物理长度检查 RHS。地址和完整字段见[配置手册](npu_config_zh.md#3-sdram-地址空间与缓冲区)。

硬件在单条指令内部检查范围，软件管理跨指令存活期、槽分配及量化尺度。编译器还可以[改写边界窗口](../../../tools/tinynpu/v1/optimizations/window_rewrite.py)或将满足条件的[单通道输入按 2×2 打包](../../../tools/tinynpu/v1/optimizations/mono_input.py)。后者同步重排首层权重和输入布局，硬件仍读取普通 NHWC4 张量。部署时按编译包中 `manifest.json` 的 `input.layout` 准备输入。

## 9. 验证入口

在仓库根目录的 Linux 或 WSL 环境中运行下列命令。扩展图测试所需的 Python 依赖见[工具链指南](npu_toolchain_zh.md)。

```bash
bash dv/run_tn_mac.sh
bash dv/run_tn_model.sh --rtl
bash dv/run_p6.sh
bash dv/run_p7.sh
```

[MAC 单元测试](../../../dv/tb_tn_mac.sv)覆盖阵列和归约。[P7 C11 模型](npu_c_model_zh.md)与[RTL 驱动](../../../dv/tb_npu.cpp)对照输出张量、状态、索引及 DMA 字数。后两项验证窗口、融合和软件生成的程序。性能分析时分别查看指令数、DMA 流量和实测周期，历史记录见[优化与实测汇总](npu_history_zh.md)。
