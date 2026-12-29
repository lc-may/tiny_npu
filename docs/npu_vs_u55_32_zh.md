# TinyNPU P0 与 Arm Ethos-U55-32 对比

[文档总览](npu_index_zh.md) · [P0 设计与验证](npu_p0_zh.md) · [模型数据](../evaluation/npu/reports/npu_u55_32_efficiency.csv) · [单算子数据](../evaluation/npu/reports/npu_u55_32_probes.csv) · [RTL 明细](../evaluation/npu/reports/npu_u55_32_p0_rtl.csv)

本文使用 `-P2 p0`，开启跨 OC4 激活复用、成组读取、写队列和同页连续写。对照目标是 Arm Ethos-U55 系列最小的 **32 MAC/周期** 配置。Deep 和 High End 都使用同一个 `ethos-u55-32` 核心，系统时钟和内存条件不同。硬件规格见 [Arm Ethos-U55 技术参考手册，表 4-21、4-134 和 4-135](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18#page=42)。

## 1. 先看结论

四个视觉网络上，TinyNPU P0 每周期完成 **6.72–9.91 个原图有效 MAC**，U55-32 的 Vela 估算为 **10.88–17.73**。按模型和系统配置分别计算，P0 板测周期为 Vela 估算的 **1.28–2.01 倍**。EfficientNet-Lite0 的差距最小，ResNet8 的差距最大。

| 模型 | P0 实测 MAC/周期 | Deep 估算 MAC/周期 | High End 估算 MAC/周期 | P0 / Deep 周期比 | P0 / High End 周期比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VWW | **6.72** | 10.88 | 10.95 | 1.62× | 1.63× |
| ResNet8 | **8.80** | 17.70 | 17.73 | 2.01× | 2.01× |
| MobileNetV2 | **8.95** | 12.22 | 13.10 | 1.37× | 1.46× |
| EfficientNet-Lite0 | **9.91** | 12.70 | 13.45 | 1.28× | 1.36× |

![四个视觉网络的有效 MAC 吞吐占峰值比例。P0 为 FPGA 实测，U55-32 的 Deep 和 High End 为 Vela 估算。](figures/npu_u55_32_efficiency.svg)

- **执行效率**　P0 的步长 1 深度卷积表现较好。固定规格下，宽卷积的主要流量来自权重重读，局部池化和双线性放大的周期差距更大。
- **模型覆盖**　四个视觉网络均在 P0 实板上运行到 Softmax。KWS 需要先展开首层输入。五个固定模型均可被 Vela 编译成单个 NPU 子图。其他版本仍需逐图检查量化、形状和内存。
- **测试范围**　视觉网络使用 Tang Nano 20K 的实板计数器，KWS 和单算子使用 P0 流式 RTL。U55-32 使用 [Arm Vela 5.3.0](https://pypi.org/project/ethos-u-vela/5.3.0/) 估算，未测量 U55 芯片。周期比可用于定位优化方向，不能直接推断实际芯片加速比、面积或能效。

## 2. 硬件功能与软件栈

| 维度 | TinyNPU P0 | Arm Ethos-U55-32 |
| --- | --- | --- |
| INT8 计算核心 | 4 个空间位置 × 4 个输出通道 × 2 个 K 项，16 个 INT32 累加器 | 满足分块和对齐条件的普通卷积可达 32 MAC/周期。Vela 为不同卷积选择遍历方式和块形状 |
| 深度卷积 | DW3、DW5 每个点积发射周期处理 1 个 K 项，最多 **16** 个有效 MAC。RGB 首层 CONV3 同样只用一半乘法器 | 手册表 4-134 给出 INT8 深度卷积 **4** MAC/周期，16 位激活时为 **2**。尾块和不足整组的核会降低利用率 |
| 全连接 | FC 仅处理一个空间位置，双 K 和 4 个输出通道最多贡献 8 个有效 MAC/周期，最后一组可屏蔽尾通道 | 手册将 FC 标为受权重供给限制。实际吞吐受权重编码和内存带宽影响 |
| 精度与量化 | INT8 激活、对称 INT8 权重、输入减零点后用 9 位乘法，INT32 累加及 bias，逐通道定点乘数和右移。UINT8 边界由转换器处理 | 支持 8 位量化及受约束的有符号 16 位激活 × 8 位权重，后者普通卷积峰值为 16 MAC/周期。支持 32/40 位累加等格式 |
| 特征图和权重 | SDRAM 使用 NHWC4，权重按 4 个输出通道打包。每个物理输出通道另有 12 B 量化记录 | 支持 NHWC、NHCWB16，编译器可重排并无损压缩权重，硬件解码 |
| 局部存储 | 激活 32 KiB、权重 16 KiB、查表 4 KiB、Softmax 指数表 256×21 bit，共 **52.66 KiB** | Vela 的 U55-32 架构配置为 **16 KiB SHRAM**，用于分块计算中的共享缓冲。两侧数字覆盖的存储功能不同 |
| 存储访问 | CPU 和 NPU 共享 8 MiB SDRAM。取指和算子共用 DMA，描述符按 16 字读取。宽卷积可跨 OC4 复用激活，写队列支持同页连续写 | 两个 AXI 主接口，可分别安排读写和只读流量。支持 DMA 预取、分块和跨层条带调度，系统 SRAM 与 Flash 由 SoC 提供 |
| 控制与观测 | Ibex 通过 APB 提交 64 B 描述符列表，轮询状态，读取取指、执行、DMA 计数。可追踪 RTL 与 C 模型的逐层结果 | APB 配置，执行专用命令流，提供中断、PMU 事件计数及 TrustZone 集成接口 |
| 模型入口 | 静态 batch=1 ONNX 子集、PyTorch 经 ONNX 导出、INT8 PTQ。公开 TFLite 模型走专用静态转换脚本 | Vela 接收量化 TFLite 或 TOSA。TFLite 路径把可加速子图替换为 `ethos-u` 自定义算子，剩余节点交给运行时 |
| 扩展与回退 | 可修改 C 模型、ABI、RTL 和 SDK。TNHY 在 Ibex 上执行已注册定点内核，未注册的规格会编译失败 | 可调整图、量化和 Vela 目标配置。CPU 节点需要目标运行时提供对应内核，还要预算子图交接和张量存储 |

TinyNPU 的实现细节见 [P0 分块与写回](npu_p0_zh.md)、[MAC 和缓存](npu_design_zh.md)、[ABI 与量化规则](npu_config_zh.md)、[模型工具链](npu_toolchain_zh.md)及 [TNHY](npu_hybrid_zh.md)。U55-32 的接口、压缩、数据类型和逐算子峰值见 [Arm TRM 第 2、3 章和第 4.8 节](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18#page=108)，编译行为见 [Arm Vela 5.3.0 说明](https://pypi.org/project/ethos-u-vela/5.3.0/)。16 KiB 来自该版本 `architecture_features.py` 中的 16 个 1 KiB bank。

**容易混淆的两个容量。** 上表统计计算核心内部存储。Vela 报告的 `sram_memory_used` 统计部署时的系统 SRAM，不能与 TinyNPU 的 52.66 KiB 相减。例如 High End 下，MobileNetV2 估算需要 1,474.22 KiB 系统 SRAM 和 3,385.38 KiB Flash。TinyNPU 该模型有 3,692,624 B 打包参数，此外还需特征图和描述符空间。参数包与 Vela 的整个 Flash 分配范围也不同。

## 3. 五个相同模型的执行效率

### 3.1 计量口径

复用了[固定版本和 SHA-256](../evaluation/npu/reports/npu_u55_public_vela_summary.json)对应的五个原始模型。TinyNPU 与 Vela 各自从原始 FlatBuffer 转换，两者不能互相执行对方的指令流。所有测试均为 batch=1。

| 系统 | NPU 频率 | INT8 理论峰值 | 内存条件 |
| --- | ---: | ---: | --- |
| TinyNPU P0 | 54 MHz | 1.728 GMAC/s | 54 MHz SDRAM 控制器，CPU 27 MHz |
| U55-32 Deep 估算 | 200 MHz | 6.4 GMAC/s | `Ethos_U55_Deep_Embedded`，SRAM 1.6 GB/s，片外 Flash 0.1 GB/s |
| U55-32 High End 估算 | 500 MHz | 16 GMAC/s | `Ethos_U55_High_End_Embedded`，SRAM 4 GB/s，片外 Flash 0.5 GB/s |

两套 Arm 参考系统采用随 Vela 安装的 `Arm/vela.ini`、`Shared_Sram` 和 `Performance`。带宽为配置中的标称十进制值。时钟、带宽和访问延迟同时变化，200 和 500 MHz 均为参考配置值。若乘、加各算一次操作，上表 GMAC/s 乘 2 即为 GOPS。

- **有效 MAC** 按原图的 CONV_2D、DEPTHWISE_CONV_2D 和 FULLY_CONNECTED 累计，每层取权重元素数乘输出位置数，计入补边位置。两侧使用同一分子。池化、激活、重排、额外选择器和 Softmax 不增加分子，执行这些操作花费的周期仍计入分母。
- **有效 MAC/周期** = 原图有效 MAC ÷ NPU 总周期。再除以 32 得到第 1 节图中的峰值占比。它反映完成原图工作的效率，无法直接推断每个乘法器的忙闲。Vela 的 `nn_macs` 另存于 CSV，未混入该指标。
- **总周期** 取 P0 视觉模型实板计数器均值、P0 单算子或 KWS 流式 RTL 计数，以及 Vela `cycles_total`。P0 周期包含取指、检查、计算与 DMA 等待。Vela 总周期已计入估算的访存影响，不能直接把各类可能重叠的周期相加。
- **周期比** = P0 周期 ÷ 对应的 Vela 估算周期。数值越小，P0 完成同一工作的相对周期开销越低。对计时范围不同的 KWS 单独说明。

### 3.2 四个视觉模型的 FPGA 实测

四个模型均使用固定图片 `FudanPed00001`。每个模型在 P0 位流上跑两次，取 NPU 计数器的算术平均值，保留半拍精度。[串口原始记录](../evaluation/npu/reports/npu_p0_public_uart.txt)包含位流和固件哈希、输入包 CRC、取指和执行周期、DMA 字数及结果回读。[汇总 CSV](../evaluation/npu/reports/npu_u55_32_efficiency.csv)中的 `p0_source=fpga` 标识这些结果。

| 模型 | 原图 MAC | P0 实测周期 | Deep 估算周期 | High End 估算周期 | P0 周期比 Deep / High End |
| --- | ---: | ---: | ---: | ---: | ---: |
| VWW | 7,489,664 | 1,113,736.5 | 688,201 | 683,885 | 1.62 / 1.63 |
| ResNet8 | 12,501,632 | 1,420,810 | 706,123 | 705,230 | 2.01 / 2.01 |
| MobileNetV2 | 300,775,552 | 33,615,994.5 | 24,603,652 | 22,962,140 | 1.37 / 1.46 |
| EfficientNet-Lite0 | 385,187,552 | 38,884,215.5 | 30,327,896 | 28,644,550 | 1.28 / 1.36 |

| 模型 | P0 实测 ms | Deep 估算 ms | High End 估算 ms | P0 DMA 字节 |
| --- | ---: | ---: | ---: | ---: |
| VWW | 20.625 | 3.441 | 1.368 | 779,892 |
| ResNet8 | 26.311 | 3.531 | 1.410 | 828,764 |
| MobileNetV2 | 622.518 | 123.018 | 45.924 | 20,268,716 |
| EfficientNet-Lite0 | 720.078 | 151.639 | 57.289 | 22,854,408 |

DMA 字节数按执行期读写字数之和乘 4 计算，包含权重、量化参数和特征图，排除取指与 CPU 访问。耗时只统计 NPU，不含 UART、预处理和 CPU 运行时开销。

**如何解读周期差距。** MobileNetV2 的 P0 板测为 8.95 有效 MAC/周期，High End 估算为 13.10，周期比 1.46。High End 配置的时钟又是实板的 9.26 倍。因此 622.518 ms 与 45.924 ms 相差约 13.56 倍，其中包含频率差。周期比也受内存配置、编译策略和图改写影响。

### 3.3 KWS 的计时范围

TinyNPU 的 10×4、步长 2 首层由 CPU 做 IM2COL，随后提交含 40→64 PW 的 12 条 NPU 描述符。下表使用 5 个固定 MFCC 输入，每个输入各跑一次[混合执行仿真](../evaluation/npu/reports/npu_u55_32_p0_rtl.csv)。CPU 阶段执行 SDK 的 C 内核，仅 NPU 阶段统计 RTL 周期。Vela 直接编译包含首层的完整原图。

| 实现 | 计时范围 | 周期均值或估算 | 折算 ms |
| --- | --- | ---: | ---: |
| TinyNPU P0 流式 RTL | NPU 段 | 348,600.8 | 6.456 |
| U55-32 Deep，Vela | 整图 | 251,647 | 1.258 |
| U55-32 High End，Vela | 整图 | 250,306 | 0.501 |

P0 的 6.456 ms 为按 54 MHz 折算的 NPU 段时间。板上 CPU 展开和调度耗时尚未测量，因此不计算 KWS 整网周期比。两侧均从量化 MFCC 开始，音频特征提取另计。

## 4. 哪些算子拉开了差距

[20 组固定规格](../evaluation/npu/reports/npu_u55_32_probes.csv)使用同一份 TFLite 定义和固定输入。TinyNPU P0 使用流式 SDRAM RTL，每组仿真一次。U55-32 使用 High End 的 Vela 估算。输入空间均为 16×16，FC 和 Softmax 例外。周期比小于 1 表示该规格的 P0 RTL 周期低于 Vela 估算值。

| 算子 | P0 RTL 周期 | U55-32 估算周期 | 周期比 | P0 DMA 字节 |
| --- | ---: | ---: | ---: | ---: |
| RGB 3×3，3→8，步长 2 | 3,551 | 2,944 | 1.21 | 2,872 |
| PW 16→32 | 23,715 | 19,376 | 1.22 | 13,184 |
| PW 16→32，步长 2 | 12,086 | 5,918 | 2.04 | 9,424 |
| DW 3×3，16 通道 | 13,417 | 15,128 | 0.89 | 8,528 |
| DW 3×3，步长 2 | 5,745 | 5,248 | 1.09 | 5,456 |
| DW 5×5，16 通道 | 17,859 | 32,136 | 0.56 | 8,784 |
| 普通 3×3，64→64 | 518,059 | 301,096 | 1.72 | 339,968 |
| 普通 3×3，256→256 | 12,177,455 | 4,737,736 | 2.57 | 13,650,944 |
| FC 256→10 | 2,389 | 2,544 | 0.94 | 3,484 |
| 同形 ADD | 39,069 | 24,576 | 1.59 | 12,288 |
| 按通道 MUL | 35,158 | 12,288 | 2.86 | 12,288 |
| ReLU6 | 15,538 | 8,576 | 1.81 | 8,192 |
| Hard Swish（LUT） | 24,183 | 8,896 | 2.72 | 8,448 |
| 全局平均池化 GAP | 3,086 | 1,488 | 2.07 | 4,112 |
| 2×2 均值池化，步长 2 | 22,611 | 3,022 | 7.48 | 5,120 |
| 3×3 最大池化，步长 2 | 20,302 | 2,814 | 7.21 | 7,840 |
| 沿通道拼接 | 31,027 | 17,152 | 1.81 | 16,384 |
| 最近邻放大 2 倍 | 61,834 | 34,526 | 1.79 | 32,768 |
| 双线性放大 2 倍 | 418,943 | 34,630 | 12.10 | 112,656 |
| Softmax，10 类 | 2,342 | 1,894 | 1.24 | 1,072 |

**深度卷积和 PW。** 步长 1 的 DW3、DW5 均低于对应的 Vela 周期估算。DW5 的 102,400 个原图 MAC 对应 P0 的 5.73 MAC/周期和 Vela 的 3.19 MAC/周期。步长 2 的 DW3 周期比为 1.09，步长 2 的 PW 还需 DW 采样后接 PW。结果与窗口、步长和尾块有关。

**宽卷积。** 256→256 的 3×3 卷积中，P0 每块缓存 12 个输入窗口，供 64 个 OC4 复用。22 个分块分别装载权重和量化记录。仅权重就读了 `22 × 64 × 2,304 = 3,244,032` 字，占全部 3,396,352 个读字的 **95.5%**。P0 达到 12.40 有效 MAC/周期，High End 估算为 31.87。后续优化应测量跨块保留权重的收益及其激活存储代价。[P0 板测](../evaluation/npu/reports/npu_p0_board.csv)中同形状的独立合成用例为 12,177,459 拍，表中为本次 TFLite 用例的仿真结果。

**池化和插值。** GAP 按行发起跨距读，流量为 4,112 B，周期比 2.07。局部池化仍需按窗口取数，均值池化和最大池化的周期比都超过 7。双线性放大由 UP2 和 AVGPOOL 两条指令完成，读写量为 112,656 B。最近邻仅用一条指令，读写量为 32,768 B。应优先评估行缓存和直接生成插值输出，避免存取整张中间图。

## 5. 算子和模型支持广度

### 5.1 用同一份算子表衡量

Vela 5.3.0 的 `--supported-ops-report` 中，U55/U65 共用的 TFLite 候选表有 **55 个算子名**，每项都受数据类型、尺寸、量化及算子特定规则限制。TinyNPU P0 提供 **20 个硬件操作码**，工具链可通过融合、查表、子图改写或多条指令组合实现更多上层算子。

本次 [20 组单算子测试](../evaluation/npu/reports/npu_u55_32_probes.csv)涉及 **13 个不同的 TFLite 算子名**。例如 CONV_2D 有 5 组形状，AVERAGE_POOL_2D 分别测试全局平均和局部均值。样例覆盖数、硬件指令数和编译器候选名称数的含义不同，三者不能直接换算为部署成功率。

**移植时还要区分模型入口。** 例如 [ONNX 工具链](npu_toolchain_zh.md)可把通道连续且 4 对齐的 Split 转换成多条 SLICE。TFLite 路径需要独立验证。反过来，单算子实验验证了特定双线性放大组合，通用 ONNX 纯 NPU 路径只自动处理符合条件的 2 倍最近邻。其他 Resize 要检查 TNHY 的 CPU 内核和坐标规则。

| 算子族 | TinyNPU 的有效范围 | U55-32 与 Vela 的关键差别 |
| --- | --- | --- |
| 卷积、DW、FC | 原生 1×1、RGB 3×3、普通 3×3、DW 3×3/5×5、单向量 FC。DW 倍率和 dilation 均为 1。普通 5×5 及任意分组卷积缺少通用映射 | 卷积窗口和步长更灵活，受权重精度、bias、步长、dilation 及数值范围限制。本文的 10×4 KWS 首层可随整图编译 |
| 逐元素、激活 | 同形 ADD，MUL 可同形、按通道或标量广播。裁剪、融合 PW+ADD、SiLU 及 256 项 LUT 覆盖多种激活 | 有 ADD、SUB、MUL、MAXIMUM、MINIMUM 等候选。融合或拆分取决于输入形状和量化域 |
| 池化、归约、Softmax | 局部池化核各维 1–5，步长 1/2。GAP 对 H、W 求均值。Softmax 为 1×1×C，C≤1280，输出固定 Q0.8 量化 | 支持更多归约和分类算子。Softmax 可由多个内部运算组成，不能按指令条数对照性能 |
| 张量布局、缩放 | CONCAT 为两个同量化域张量沿通道拼接。SLICE 起点 4 对齐。最近邻原生 2 倍，已测双线性 2 倍要求 `align_corners=false` 且 `half_pixel_centers=false` | SPLIT、PACK、TRANSPOSE、RESIZE 等有各自约束。实际图仍可能有 CPU 插值 |
| 序列模型、注意力 | 静态权重向量 MatMul 可变为 FC。缺少通用动态 BATCH_MATMUL、序列 LSTM、多行注意力 Softmax 和完整归一化路径 | Vela 列有受限 BATCH_MATMUL 和单向序列 LSTM。例如矩阵乘要求 INT8 输入，LSTM 不支持 peephole 和 projection。仍需逐图检查注意力、归一化、动态形状及 CPU 开销 |

TinyNPU 单条指令还要满足 H/W、通道和地址跨度限制。典型输入上限为 224×224、通道上限为 1280，多数通道按 4 对齐。SDK 可对部分大图做空间分块。A、B、C 主槽各 1.25 MiB，若使用第二参数区，C 槽只剩 128 KiB。即便所有节点都有对应 opcode，分支同时存活也可能导致空间不足。详见[配置与 ABI](npu_config_zh.md)和[混合执行的 CPU 内核表](npu_hybrid_zh.md)。

### 5.2 按模型判断部署风险

| 模型或任务 | TinyNPU 已有证据与限制 | U55-32 证据 |
| --- | --- | --- |
| VWW 96×96、ResNet8 32×32 | 纯 NPU 至 Softmax，分别 30、17 条描述符。适合验证深度可分离卷积和残差融合 | 两套配置均为 1 个 NPU 子图、0 个 CPU 节点 |
| MobileNetV2 TF2 PTQ、EfficientNet-Lite0 224×224 | 纯 NPU 至 Softmax，分别 56、61 条描述符。Lite0 用到 DW5 和第二参数区 | 两套配置均完整下放，系统 SRAM 估算均约 1.44 MiB |
| KWS，49×10×1 量化 MFCC | P0 混合执行仿真已验证 CPU 展开加 12 条 NPU 描述符，尚缺实板端到端计时 | 两套配置均完整下放，模型外的音频前处理另计 |
| MobileNetV3-Small 混合精度版本 | 浮点片段需离线量化和改写，尚无该文件的 P0 整网验证 | [该文件的编译记录](../evaluation/npu/reports/npu_p1_vela.csv)显示 FLOAT32 HARD_SWISH 被拒绝。不能外推到其他量化版本 |
| 行人检测、SSD | `ped035` 的 128 条指令和三个检测头已有 [P0 实板回读](../evaluation/npu/reports/npu_p0_board.csv)。解码和 NMS 另计。SSD 文件未在 TinyNPU 完整验证 | 另测的 SSD MobileNetV2 COCO 文件有 1 个 NPU 子图，CPU 保留 2 个 DEQUANTIZE 和检测后处理。未测试相同的 `ped035` 文件 |
| DeepLabV3 分割 | 513×513 输入、dilation、上采样和大张量需要额外适配，当前无整网板测 | 该文件生成 2 个 NPU 子图，仍有 1 个 RESIZE_BILINEAR 在 CPU。估算系统 SRAM 约 15.8 MiB |
| Inception V1、ResNet-50 | 需重新评估分支存活、卷积规格及常量区。该 ResNet-50 文件仅权重就有约 24.3 MiB，超过板上 8 MiB SDRAM | 对应文件均编译为单一 NPU 子图。ResNet-50 估算 Flash 约 21.1 MiB，目标设备仍要提供足够存储 |
| LSTM、Transformer、生成式模型 | 当前未提供整网部署证据。优先核查动态矩阵乘、归一化、序列长度和状态存储 | 部分算子有候选路径，本次未验证完整模型。没有依据承诺全图加速 |

扩展案例的模型属性和 Vela 子图记录见[模型审计](../evaluation/npu/reports/cnn_u55.csv)。表中只引用对应文件的结论。尤其要区分 UINT8 MobileNetV2 与本次的 TF2 PTQ 文件，权重减零点后能否放进 INT8 会直接影响移植。

### 5.3 功能正确性与准确率

| P0 验证范围 | 结果 | 证据 |
| --- | --- | --- |
| 20 个硬件操作码 | 42 组测试，172 个 RTL 输出张量与 C 模型一致。实板回读 126,796 B，输出和 DMA 计数均匹配 | [FPGA 回归](../evaluation/npu/reports/npu_p0_board.csv) |
| 四个视觉模型 | 各 1 个输入、2 次实板推理。共回读 4,040 B，与整数参考逐字节一致 | [UART 记录](../evaluation/npu/reports/npu_p0_public_uart.txt) |
| KWS | 5 个 MFCC 样本的混合执行结果与 C 参考逐张量一致。5 个 Top-1 均与 LiteRT 相同，最大输出差异为 1 LSB | [KWS 与单算子 RTL 记录](../evaluation/npu/reports/npu_u55_32_p0_rtl.csv) |
| 20 组 TFLite 单算子 | 11 组与 LiteRT 参考输出完全一致，9 组最大差异为 1 LSB，均已排除补齐的尾通道 | [单算子与 LiteRT 核对脚本](../evaluation/npu/u55/replay_p0.py) |

这些结果验证了实现一致性和有限输入的量化误差。Vela 编译通过只能说明图的放置情况。要比较分类准确率、检测 mAP 或分割 mIoU，还需要相同预处理、带标签数据集和两侧实际推理输出。

## 6. FPGA 资源与后续实验

**资源边界。** [P0 布局布线](npu_p0_zh.md)使用 17,225 / 20,736 个 Logic、6,773 / 15,915 个寄存器、44 / 46 个 BSRAM 和 20 / 24 个 DSP。NPU 域估算 Fmax 为 56.988 MHz，54 MHz 目标下最小 setup 裕量为 +0.971 ns，hold 裕量为 +0.256 ns。工具对 `clk_27m_d` 的通用布线给出了 `PR1014` 警告。这些资源数覆盖整套 SoC。缺少相同工艺、SRAM 宏、时序约束及负载下的布局和功耗数据，无法据此比较两种 NPU 的门数、mm² 或 TOPS/W。

**下一步优先做什么。**

1. **视觉分类**　用逐层周期和 DMA 计数定位 ResNet8 的热点。对宽卷积分别测量权重驻留、输入复用与额外片上缓存的代价。器件只剩 2 个 BSRAM，应先核算分库和端口需求。
2. **分割和检测**　比较局部池化行缓存和融合插值，记录完整张量的读写字数，并逐点检查边界和取整。单算子周期比还需结合该层占整网时间的比例。
3. **语音**　先实测 P0 板上 KWS 的 IM2COL、NPU 及完整 Runtime，再评估把输入展开迁入硬件的收益。
4. **跨平台验证**　在 U55-32 目标系统上记录时钟、内存映射、CPU 回退及 PMU 周期，使用相同输入和计时边界验证 Vela 估算。

## 7. 复现对比

在仓库根目录的 Linux 或 WSL 环境中，按 [SDK 应用说明](../sdk/app/u55_models/README.md)准备 Python 3.12、Vela 5.3.0 和 LiteRT。以下步骤使用归档的 P0 记录，重新编译两套 U55-32 参考系统和 High End 单算子，生成 CSV 与图表。运行过程中无需连接开发板。

```bash
export PYTHON="$HOME/fpga-tools/u55-models-app/bin/python"
bash sdk/app/u55_models/run.sh fetch
out=work/u55-compare
mkdir -p "$out"
p=evaluation/npu/u55
"$PYTHON" -B "$p/compare_u55_32.py" > "$out/models.csv"
"$PYTHON" -B "$p/compare_u55_32.py" --probes > "$out/probes.csv"
"$PYTHON" -B "$p/compare_u55_32.py" --chart "$out/models.csv" > "$out/p0.svg"
cmp "$out/models.csv" evaluation/npu/reports/npu_u55_32_efficiency.csv
cmp "$out/probes.csv" evaluation/npu/reports/npu_u55_32_probes.csv
cmp "$out/p0.svg" docs/figures/npu_u55_32_efficiency.svg
(cd "$out" && "$(dirname "$PYTHON")/vela" --supported-ops-report)
```

[统计脚本](../evaluation/npu/u55/compare_u55_32.py)校验 Vela 版本、参考配置哈希、五个原始模型哈希和编译后子图，并核对 High End 模型的编译产物哈希。单算子使用[固定种子的构图脚本](../evaluation/npu/u55/probes.py)。如需重跑 P0 流式 RTL，安装[验证工具](npu_verification_zh.md)后继续执行以下命令。首次运行会按需获取固定的 KWS 输入。

```bash
"$PYTHON" -B "$p/replay_p0.py" > "$out/p0_rtl.csv"
cmp "$out/p0_rtl.csv" evaluation/npu/reports/npu_u55_32_p0_rtl.csv
```

视觉模型的实板采集见 [P0 板测步骤](npu_p0_zh.md)。使用 `-P2 p0` 位流和 `p0_first` 测试组，按同一输入重复两次。复核时先检查位流和固件哈希，再检查输出 CRC、DMA 计数和周期。
