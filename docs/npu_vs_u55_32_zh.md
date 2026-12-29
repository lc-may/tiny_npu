# TinyNPU P2 与 Arm Ethos-U55-32 对比

[文档总览](npu_index_zh.md) · [P2 窗口优化](npu_p2_window_zh.md) · [视觉模型板测](../evaluation/npu/reports/npu_p2_window_public_board.csv) · [模型数据](../evaluation/npu/reports/npu_u55_32_efficiency.csv) · [单算子数据](../evaluation/npu/reports/npu_u55_32_probes.csv) · [RTL 明细](../evaluation/npu/reports/npu_u55_32_p2_rtl.csv) · [KWS 与单算子板测日志](../evaluation/npu/reports/npu_u55_32_p2_uart.txt)

本文比较 Tang Nano 20K 上的 **TinyNPU P2（`-P2 p2`）** 和 Arm Ethos-U55 最小的 **32 MAC/周期** 配置。TinyNPU 使用 `p2_p2` 配置，启用 32 路 INT8 MAC、BL4 SDRAM、DMA 队列和 P2.1～P2.4 窗口加速，保留 Ibex 和 Flash XIP。U55-32 的 Deep 和 High End 是同一核心的两套系统配置，时钟和内存条件不同。

## 1. 先看结论

四个视觉网络上，**P2 实板消耗的周期为 U55-32 估算值的 1.12～1.59 倍**。差距最小的是 EfficientNet-Lite0，最大的是 ResNet8。按相同原图工作量计算，P2 达到 **7.86～11.32 有效 MAC/周期**，相当于 32 MAC/周期峰值的 **24.6%～35.4%**。

| 模型 | P2 实测 MAC/周期 | Deep 估算 MAC/周期 | High End 估算 MAC/周期 | P2 / Deep 周期比 | P2 / High End 周期比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VWW | **7.86** | 10.88 | 10.95 | 1.38× | 1.39× |
| ResNet8 | **11.14** | 17.70 | 17.73 | 1.59× | 1.59× |
| MobileNetV2 | **9.72** | 12.22 | 13.10 | 1.26× | 1.35× |
| EfficientNet-Lite0 | **11.32** | 12.70 | 13.45 | 1.12× | 1.19× |

![四个视觉网络的有效 MAC 吞吐占峰值比例。P2 为 FPGA 实测，U55-32 的 Deep 和 High End 为 Vela 估算。](figures/npu_u55_32_efficiency.svg)

- **局部池化与放大**　在 16×16×16 输入上，2 倍双线性放大、2×2 均值池化和 3×3 最大池化的 P2 实测周期分别比 U55-32 High End 估算值少 **24.8%、3.5% 和 7.1%**。两种池化均为 VALID、步长 2。四个视觉网络的 [164 条描述符](../evaluation/npu/reports/npu_p2_window_public_board.csv)均未调用这三种操作，无法从这四个网络评估窗口加速的整网收益。
- **其他算子**　20 组中有 **7 组**实测周期低于 High End 估算值，另四组是步长 1 的 DW3、DW5、单向量 FC 和同形 ADD。差距最大的两组是独立 Hard Swish（2.82 倍）和全局平均池化（2.07 倍）。256→256 的 3×3 卷积中，权重读取占所有 DMA 读字的 95.5%。
- **模型覆盖**　P2 的四个视觉模型由 NPU 执行至 Softmax。KWS 使用 CPU 展开首层输入，含调度的混合执行耗时 **15.455 ms**，其中输入展开占 **60.1%**。Vela 将五个固定模型分别编译为单个 NPU 子图。
- **证据范围**　TinyNPU 使用相同 P2 位流和固件的实板计数，每个输入重复两次。U55-32 使用 [Arm Vela 5.3.0](https://pypi.org/project/ethos-u-vela/5.3.0/) 估算，未在 U55 芯片上测量。周期比反映完成相同工作的周期开销，不能直接推断芯片加速比、面积或能效。

## 2. 硬件功能与软件栈

| 维度 | TinyNPU P2 | Arm Ethos-U55-32 |
| --- | --- | --- |
| INT8 计算核心 | 4 个空间位置 × 4 个输出通道 × 2 个 K 项，16 个 INT32 累加器 | 满足分块和对齐条件的普通卷积可达 32 MAC/周期。Vela 为不同卷积选择遍历方式和块形状 |
| 深度卷积 | DW3、DW5 每个点积发射周期处理 1 个 K 项，最多 **16** 个有效 MAC。RGB 首层 CONV3 同样只用一半乘法器 | 手册表 4-134 和 4-135 给出 INT8 深度卷积 **4** MAC/周期，16 位激活时为 **2**。尾块和不足整组的核会降低利用率 |
| 全连接 | FC 仅处理一个空间位置，双 K 和 4 个输出通道最多贡献 8 个有效 MAC/周期，最后一组可屏蔽尾通道 | 手册将 FC 标为受权重供给限制。实际吞吐受权重编码和内存带宽影响 |
| 精度与量化 | INT8 激活、对称 INT8 权重、输入减零点后用 9 位乘法，INT32 累加及 bias，逐通道定点乘数和右移。UINT8 边界由转换器处理 | 支持 8 位量化及受约束的有符号 16 位激活 × 8 位权重，后者普通卷积峰值为 16 MAC/周期。支持 32/40 位累加等格式 |
| 特征图和权重 | SDRAM 使用 NHWC4，权重按 4 个输出通道打包。每个物理输出通道另有 12 B 量化记录 | 支持 NHWC、NHCWB16，编译器可重排并无损压缩权重，硬件解码 |
| 局部存储 | 激活 32 KiB、权重 16 KiB、查表 4 KiB、Softmax 指数表 256×21 bit，合计 52.66 KiB。另有 128 B 的 ADD/MUL 双缓冲。窗口单元复用激活 RAM 中的三个 bank，权重双缓冲复用 16 KiB 权重区，队列另计 | Vela 的 U55-32 架构配置为 **16 KiB SHRAM**，用于分块计算中的共享缓冲。两侧数字覆盖的存储功能不同 |
| 存储访问 | CPU 和 NPU 共享 8 MiB SDRAM，32 位单端口，原生 BL4。DMA 有 4 项读描述符队列和 8 字写 FIFO，取指和张量访问共用端口 | 两个 AXI 主接口，可分别安排读写和只读流量。支持 DMA 预取、分块和跨层条带调度，系统 SRAM 与 Flash 由 SoC 提供 |
| 控制与观测 | Ibex 通过 APB 提交 64 B 描述符列表，轮询状态，读取取指、执行、DMA 计数。可追踪 RTL 与 C 模型的逐层结果 | APB 配置，执行专用命令流，提供中断、PMU 事件计数及 TrustZone 集成接口 |
| 模型入口 | 静态 batch=1 ONNX 子集、PyTorch 经 ONNX 导出、INT8 PTQ。公开 TFLite 模型走专用静态转换脚本 | Vela 接收量化 TFLite 或 TOSA。TFLite 路径把可加速子图替换为 `ethos-u` 自定义算子，剩余节点交给运行时 |
| 扩展与回退 | 可修改 C 模型、ABI、RTL 和 SDK。TNHY 在 Ibex 上执行已注册定点内核，未注册的规格会编译失败 | 可调整图、量化和 Vela 目标配置。CPU 节点需要目标运行时提供对应内核，还要预算子图交接和张量存储 |

TinyNPU 的实现细节见 [SDRAM 和 DMA](npu_p1_memory_zh.md)、[P2 行缓存与窗口单元](npu_p2_window_zh.md)、[MAC 和缓存](npu_design_zh.md)、[ABI 与量化规则](npu_config_zh.md)、[模型工具链](npu_toolchain_zh.md)及 [TNHY](npu_hybrid_zh.md)。U55-32 的接口、压缩、数据类型和逐算子峰值见 [Arm TRM 第 2、3 章和第 4.8 节](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18#page=108)，编译行为见 [Arm Vela 5.3.0 说明](https://pypi.org/project/ethos-u-vela/5.3.0/)。16 KiB 来自该版本 `architecture_features.py` 中的 16 个 1 KiB bank。

### P2 的访存能力与边界

| 功能 | P2 做了什么 | 仍受什么限制 |
| --- | --- | --- |
| 原生 BL4 | 连续对齐的 4 个 32 位字共用一个读或写命令 | 单次物理突发 16 B，短尾和跨行访问需拆分。读写共享 54 MHz 数据总线，合计理论上限 216 MB/s |
| 请求合并 | PW 合并 4 个连续像素，ADD、MUL 每路最多合并 8 字 | 单个 PW 逻辑请求最长 1,280 字，仲裁器按同 bank、同行最多 32 字分段，再发物理突发 |
| 数据预取 | ADD、MUL 轮换两区输入。无残差 PW 和符合条件的 DENSE3 可在计算时预取下一组权重 | DENSE3 要求完整窗口分块且每组权重长度 K 小于 2,048 字。256→256 的 3×3 卷积超出该范围 |
| DMA 调度 | 读请求可排队，连续写可共用一次行激活，写队列达到 4 字时优先排写 | 队列可让计算与传输重叠，物理端口每次仍执行一个数据流。队列深度不能当作 AXI 并发事务数 |
| P2.1 行缓存 | 每次按行读取 NHWC4，最多并行读出三行，每个字含四个通道 | 输入行距 `W × (C / 4)` 最多 2,047 个 32 位字，输出仍共用写 FIFO |
| P2.2 / P2.3 局部池化 | 两行并读做 2×2 均值，三行并读做 3×3 最大值，后者复用重叠行 | 快速路径要求 VALID、步长 2。其他合法池化按通用路径执行，GAP 单独实现 |
| P2.4 双线性放大 | `BILINEAR2` 以一条指令直接写入 2 倍输出，省去中间张量 | 输入输出同一 INT8 量化域，坐标为 `asymmetric`，越界时夹紧。超宽行会报错 |

**片上缓存与系统 SRAM。** Vela 报告的 `sram_memory_used` 统计部署时的系统 SRAM，口径与两种核心的内部缓存不同。例如 High End 下，MobileNetV2 估算需要 1,474.22 KiB 系统 SRAM 和 3,385.38 KiB Flash。TinyNPU 该模型有 3,692,624 B 打包参数，此外还需特征图和描述符空间。参数包与 Vela 的整个 Flash 分配范围也不同。

## 3. 五个相同模型的执行效率

### 3.1 计量口径

复用了[固定版本和 SHA-256](../evaluation/npu/reports/npu_u55_public_vela_summary.json)对应的五个原始模型。TinyNPU 与 Vela 各自从原始 FlatBuffer 转换，两者不能互相执行对方的指令流。所有测试均为 batch=1。

| 系统 | NPU 频率 | INT8 理论峰值 | 内存条件 |
| --- | ---: | ---: | --- |
| TinyNPU P2 | 54 MHz | 1.728 GMAC/s | 32 位 SDRAM，216 MB/s，CPU 27 MHz |
| U55-32 Deep 估算 | 200 MHz | 6.4 GMAC/s | `Ethos_U55_Deep_Embedded`，SRAM 1.6 GB/s，片外 Flash 0.1 GB/s |
| U55-32 High End 估算 | 500 MHz | 16 GMAC/s | `Ethos_U55_High_End_Embedded`，SRAM 4 GB/s，片外 Flash 0.5 GB/s |

两套 Arm 参考系统采用随 Vela 安装的 `Arm/vela.ini`、`Shared_Sram` 和 `Performance`。带宽为配置中的标称十进制值。时钟、带宽和访问延迟同时变化，200 和 500 MHz 均为参考配置值。若乘、加各算一次操作，上表 GMAC/s 乘 2 即为 GOPS。

- **有效 MAC** 按原图的 CONV_2D、DEPTHWISE_CONV_2D 和 FULLY_CONNECTED 累计，每层取权重元素数乘输出位置数，计入补边位置。两侧使用同一分子。池化、激活、重排、额外选择器和 Softmax 不增加分子，执行这些操作花费的周期仍计入分母。
- **有效 MAC/周期** = 原图有效 MAC ÷ NPU 总周期。再除以 32 得到第 1 节图中的峰值占比。它反映完成原图工作的效率，无法直接推断每个乘法器的忙闲。Vela 的 `nn_macs` 另存于 CSV，未混入该指标。
- **总周期** 分别取 P2 实板 NPU 计数器均值与 Vela `cycles_total`。P2 周期包含取指、检查、计算与 DMA 等待。Vela 总周期已计入估算的访存影响，不能直接把各类可能重叠的周期相加。
- **周期比** = P2 周期 ÷ 对应的 Vela 估算周期。数值越小，P2 完成同一工作的相对周期开销越低。对计时范围不同的 KWS 单独说明。

### 3.2 四个视觉模型的 FPGA 实测

四个模型均使用固定图片 `FudanPed00001`。每个模型在 P2 位流上跑两次，取 NPU 计数器的算术平均值，保留半拍精度。[串口原始记录](../evaluation/npu/reports/npu_p2_window_public_uart.txt)包含位流和固件哈希、输入包 CRC、取指和执行周期、DMA 字数及结果回读。[汇总 CSV](../evaluation/npu/reports/npu_u55_32_efficiency.csv)中的 `p2_source=fpga` 标识这些结果。 [板测明细](../evaluation/npu/reports/npu_p2_window_public_board.csv)还列出两次实测值、流式 RTL 周期及各模型的局部池化和双线性指令数。全局平均池化使用独立的 GAP 指令。

| 模型 | 原图 MAC | P2 实测周期 | Deep 估算周期 | High End 估算周期 | P2 周期比 Deep / High End |
| --- | ---: | ---: | ---: | ---: | ---: |
| VWW | 7,489,664 | 952,641 | 688,201 | 683,885 | 1.38 / 1.39 |
| ResNet8 | 12,501,632 | 1,122,544 | 706,123 | 705,230 | 1.59 / 1.59 |
| MobileNetV2 | 300,775,552 | 30,946,921.5 | 24,603,652 | 22,962,140 | 1.26 / 1.35 |
| EfficientNet-Lite0 | 385,187,552 | 34,018,194 | 30,327,896 | 28,644,550 | 1.12 / 1.19 |

| 模型 | P2 实测 ms | Deep 估算 ms | High End 估算 ms | P2 DMA 字节 | P2 有效 DMA 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VWW | 17.642 | 3.441 | 1.368 | 779,892 | 44.2 MB/s |
| ResNet8 | 20.788 | 3.531 | 1.410 | 828,764 | 39.9 MB/s |
| MobileNetV2 | 573.091 | 123.018 | 45.924 | 20,268,716 | 35.4 MB/s |
| EfficientNet-Lite0 | 629.967 | 151.639 | 57.289 | 22,854,408 | 36.3 MB/s |

**访存开销。** DMA 字节数取执行期有效读写字数之和乘 4，包含权重、量化参数和特征图，排除取指、CPU 访问和突发中被屏蔽的拍。有效 DMA 吞吐取上述字节数除以整网 NPU 时间，包含计算和等待。35.4～44.2 MB/s 是整网平均值，不能据此判断 SDRAM 忙碌时的带宽利用率。要判断某层是否受访存限制，还需对照该层的计算周期、突发长度、等待和权重重读次数。

**周期与耗时。** 视觉模型耗时只统计 NPU，排除 UART、预处理和 CPU 运行时开销。以 MobileNetV2 为例，P2 的有效 MAC/周期为 9.72，High End 估算为 13.10，周期比约 1.35。High End 的配置时钟又是实板的 9.26 倍，两者推理耗时之比约为 12.48。内存配置、编译策略和图改写也会影响周期比。

### 3.3 KWS 的混合执行计时

P2 从 49×10×1 量化 MFCC 开始，Ibex 为 10×4、步长 2 的首层执行 IM2COL，再提交包含 40→64 PW 的 12 条 NPU 描述符。5 个固定输入各实测两次，取 [10 次板测](../evaluation/npu/reports/npu_u55_32_p2_uart.txt)的算术平均值。Vela 将含首层的完整原图下放给 U55-32。两侧均排除音频特征提取。

| 实现及阶段 | 时钟 | 平均计数或估算周期 | 耗时 ms |
| --- | ---: | ---: | ---: |
| P2 实板，CPU 展开 | 27 MHz | 250,891.2 | 9.292 |
| P2 实板，NPU 段 | 54 MHz | 327,097.4 | 6.057 |
| **P2 实板，混合执行总计** | **27 MHz 计时器** | **417,295.8** | **15.455** |
| U55-32 Deep，Vela 整图 | 200 MHz | 251,647 | 1.258 |
| U55-32 High End，Vela 整图 | 500 MHz | 250,306 | 0.501 |

[混合运行时](../sdk/bsp/tiny_npu_hybrid.c)在计划校验后开始计时。`cpu_ticks` 包含 CPU 内核、NPU 运行和约 0.106 ms 的调度等开销。CPU 展开占总时间的 60.1%，其优化价值高于继续缩短相同比例的 NPU 段。两个时钟域的计数不能直接相加。CSV 中 `p2_source=fpga_npu_only` 的周期、DMA 和 `p2_ms` 仅对应 NPU 段，`p2_im2col_ms`、`p2_hybrid_ms` 分列 CPU 展开与混合总时间。KWS 不计算整网周期比或 P2 整网 MAC/周期。

## 4. 哪些算子拉开了差距

本节采用同一次完整测试中的 [P2 板测日志](../evaluation/npu/reports/npu_u55_32_p2_uart.txt)。[窗口单元专项回归](npu_p2_window_zh.md)使用相同输入，独立运行。两组的三种窗口输出 CRC 和 DMA 字数一致，周期均值最大相差 9 拍。

[20 组固定规格](../evaluation/npu/reports/npu_u55_32_probes.csv)使用相同的 TFLite 定义。P2 针对固定输入实测两次取均值，U55-32 使用 High End 的 Vela 估算。除 FC 和 Softmax 外，输入空间均为 16×16。周期比小于 1 表示 P2 在该规格下消耗的周期低于 Vela 估算值，实际用时还取决于时钟。

![20 组算子的 P2 实测周期与 U55-32 High End 估算周期之比，从低到高排列。绿色标出 P2 窗口加速的三组算子。](figures/npu_u55_32_probes.svg)

| 算子 | P2 实测周期 | U55-32 估算周期 | 周期比 | P2 DMA 字节 |
| --- | ---: | ---: | ---: | ---: |
| RGB 3×3，3→8，步长 2 | 3,058 | 2,944 | 1.04 | 2,872 |
| PW 16→32 | 21,252 | 19,376 | 1.10 | 13,184 |
| PW 16→32，步长 2 | 11,281 | 5,918 | 1.91 | 9,424 |
| DW 3×3，16 通道 | 13,598.5 | 15,128 | 0.90 | 8,528 |
| DW 3×3，步长 2 | 5,805 | 5,248 | 1.11 | 5,456 |
| DW 5×5，16 通道 | 17,984.5 | 32,136 | 0.56 | 8,784 |
| 普通 3×3，64→64 | 396,078 | 301,096 | 1.32 | 339,968 |
| 普通 3×3，256→256 | 8,972,262.5 | 4,737,736 | 1.89 | 13,650,944 |
| FC 256→10 | 1,554 | 2,544 | 0.61 | 3,484 |
| 同形 ADD | 20,551 | 24,576 | 0.84 | 12,288 |
| 按通道 MUL | 19,006 | 12,288 | 1.55 | 12,288 |
| ReLU6 | 16,578.5 | 8,576 | 1.93 | 8,192 |
| Hard Swish（LUT） | 25,130.5 | 8,896 | 2.82 | 8,448 |
| 全局平均池化 GAP | 3,084 | 1,488 | 2.07 | 4,112 |
| 2×2 均值池化，步长 2 | 2,917 | 3,022 | 0.97 | 5,120 |
| 3×3 最大池化，步长 2 | 2,613 | 2,814 | 0.93 | 4,384 |
| 沿通道拼接 | 33,125 | 17,152 | 1.93 | 16,384 |
| 最近邻放大 2 倍 | 66,211 | 34,526 | 1.92 | 32,768 |
| 双线性放大 2 倍 | 26,052 | 34,630 | 0.75 | 20,480 |
| Softmax，10 类 | 2,337.5 | 1,894 | 1.23 | 1,072 |

**深度卷积和 PW。** 步长 1 的 DW5 每次完成 102,400 个原图 MAC，P2 达到 5.69 MAC/周期，Vela 估算为 3.19。DW3 从步长 1 切换为步长 2 后，周期比从 0.90 变为 1.11。步长 2 的 PW 还需先做 DW 采样，再运行 PW，周期比达到 1.91。单一形状的结果不能代表整类算子。

**宽卷积。** 256→256 的 3×3 卷积每组有 2,304 个权重字，超过双缓冲的单区容量。P2 每块缓存 12 个输入窗口，供 64 个 OC4 复用。22 块各自重新装载权重和量化记录。仅权重就要读取 `22 × 64 × 2,304 = 3,244,032` 字，占全部 3,396,352 个读字的 **95.5%**。P2 达到 16.83 有效 MAC/周期，High End 估算为 31.87。64→64 的同类卷积符合预取条件，周期比为 1.32。两组的分块和读写量均不同，不能把差异全部归因于预取。

**逐元素操作。** 同形 ADD 和按通道 MUL 都传输 12,288 B，实测分别为 20,551 和 19,006 周期。两组的 Vela 估算相差一倍，因而周期比分别为 0.84 和 1.55。解释周期比时要同时查看绝对周期。

**局部池化与插值。** 下面三组都使用相同的 16×16×16 输入。P2 的三个输出在有效通道上均与 LiteRT 逐元素一致。每字 4 B，计时按 P2 的 54 MHz 实测时钟和 High End 的 500 MHz 参考时钟分别换算。

| 算子 | 输出 H×W×C | P2 读字 / 写字 | P2 实测 μs | High End 估算 μs |
| --- | --- | ---: | ---: | ---: |
| 双线性放大 2 倍 | 32×32×16 | 1,024 / 4,096 | 482.44 | 69.26 |
| 2×2 均值池化，步长 2 | 8×8×16 | 1,024 / 256 | 54.02 | 6.04 |
| 3×3 最大池化，步长 2 | 7×7×16 | 900 / 196 | 48.39 | 5.63 |

- 双线性放大读一遍输入，直接写最终结果。最近邻放大仍走 `UP2`，本例读写 32,768 B，高于双线性的 20,480 B。两条路径的读写方式不同，插值计算量本身无法解释周期差。
- 均值池化使用连续行读和四通道并行求和。最大池化复用窗口间的公共行，只读取 VALID 覆盖的 15×15 个像素。同样是求均值，GAP 仍按跨距读取，实测周期为 High End 估算的 2.07 倍。
- P2 三组实测周期都更少，但 High End 的配置频率为 P2 的 9.26 倍，换算到微秒后仍是 High End 估算耗时更短。均值池化仅相差 105 个周期，两次实测和一组估算不足以断定跨平台性能排序。

## 5. 算子和模型支持广度

### 5.1 用同一份算子表衡量

Vela 5.3.0 的 `--supported-ops-report` 中，U55/U65 共用的 TFLite 候选表有 **55 个算子名**，每项都受数据类型、尺寸、量化及算子特定规则限制。TinyNPU P2 提供 **21 个硬件操作码**，工具链可通过融合、查表、子图改写或多条指令组合实现更多上层算子。

本次 [20 组单算子测试](../evaluation/npu/reports/npu_u55_32_probes.csv)涉及 **13 个不同的 TFLite 算子名**。例如 CONV_2D 有 5 组形状，AVERAGE_POOL_2D 分别测试全局平均和局部均值。样例覆盖数、硬件指令数和编译器候选名称数的含义不同，三者不能直接换算为部署成功率。

**移植时还要区分模型入口。** [ONNX 工具链](npu_toolchain_zh.md)可把通道连续且 4 对齐的 Split 转换成多条 SLICE。TFLite 路径需要独立验证。ONNX 的 2 倍 `Resize` 使用 `linear` 和 `asymmetric` 时，需显式指定 `--target p2_p2`，满足量化域、行距和形状约束后生成原生 `BILINEAR2`（操作码 21）。最近邻仍用 `UP2`（操作码 8）。已有的 `UP2 + AVGPOOL` 描述符不会在运行时合并。其他坐标规则需核查 TNHY 的 CPU 内核覆盖范围。

| 算子族 | TinyNPU 的有效范围 | U55-32 与 Vela 的关键差别 |
| --- | --- | --- |
| 卷积、DW、FC | 原生 1×1、RGB 3×3、普通 3×3、DW 3×3/5×5、单向量 FC。DW 倍率和 dilation 均为 1。普通 5×5 及任意分组卷积缺少通用映射 | 卷积窗口和步长更灵活，受权重精度、bias、步长、dilation 及数值范围限制。本文的 10×4 KWS 首层可随整图编译 |
| 逐元素、激活 | 同形 ADD，MUL 可同形、按通道或标量广播。裁剪、融合 PW+ADD、SiLU 及 256 项 LUT 覆盖多种激活 | 有 ADD、SUB、MUL、MAXIMUM、MINIMUM 等候选。融合或拆分取决于输入形状和量化域 |
| 池化、归约、Softmax | 局部池化核各维 1–5，步长 1/2。GAP 对 H、W 求均值。Softmax 为 1×1×C，C≤1280，输出固定 Q0.8 量化 | 支持更多归约和分类算子。Softmax 可由多个内部运算组成，不能按指令条数对照性能 |
| 张量布局、缩放 | CONCAT 为两个同量化域张量沿通道拼接。SLICE 起点 4 对齐。最近邻原生 2 倍，原生双线性 2 倍对应 TFLite 的 `align_corners=false` 且 `half_pixel_centers=false` | SPLIT、PACK、TRANSPOSE、RESIZE 等有各自约束。实际图仍可能有 CPU 插值 |
| 序列模型、注意力 | 静态权重向量 MatMul 可变为 FC。缺少通用动态 BATCH_MATMUL、序列 LSTM、多行注意力 Softmax 和完整归一化路径 | Vela 列有受限 BATCH_MATMUL 和单向序列 LSTM。例如矩阵乘要求 INT8 输入，LSTM 不支持 peephole 和 projection。仍需逐图检查注意力、归一化、动态形状及 CPU 开销 |

TinyNPU 单条指令还要满足 H/W、通道和地址跨度限制。典型输入上限为 224×224、通道上限为 1280，多数通道按 4 对齐。SDK 可对部分大图做空间分块。A、B、C 主槽各 1.25 MiB，若使用第二参数区，C 槽只剩 128 KiB。即便所有节点都有对应 opcode，分支同时存活也可能导致空间不足。详见[配置与 ABI](npu_config_zh.md)和[混合执行的 CPU 内核表](npu_hybrid_zh.md)。

### 5.2 按模型判断部署风险

| 模型或任务 | TinyNPU 已有证据与限制 | U55-32 证据 |
| --- | --- | --- |
| VWW 96×96、ResNet8 32×32 | 纯 NPU 至 Softmax，分别 30、17 条描述符。适合验证深度可分离卷积和残差融合 | 两套配置均为 1 个 NPU 子图、0 个 CPU 节点 |
| MobileNetV2 TF2 PTQ、EfficientNet-Lite0 224×224 | 纯 NPU 至 Softmax，分别 56、61 条描述符。Lite0 用到 DW5 和第二参数区 | 两套配置均完整下放，系统 SRAM 估算均约 1.44 MiB |
| KWS，49×10×1 量化 MFCC | P2 实板验证 CPU 展开加 12 条 NPU 描述符，5 个输入各运行两次，混合执行均值 15.455 ms | 两套配置均完整下放，模型外的音频前处理另计 |
| MobileNetV3-Small 混合精度版本 | 浮点片段需离线量化和改写，尚无该文件的 P2 整网验证 | [该文件的编译记录](../evaluation/npu/reports/npu_p1_vela.csv)显示 FLOAT32 HARD_SWISH 被拒绝。不能外推到其他量化版本 |
| 行人检测、SSD | `ped035` 的 128 条指令和三个检测头已有 [P2 实板回读](../evaluation/npu/reports/npu_p2_window_board.csv)。解码和 NMS 另计。SSD 文件未在 TinyNPU 完整验证 | 另测的 SSD MobileNetV2 COCO 文件有 1 个 NPU 子图，CPU 保留 2 个 DEQUANTIZE 和检测后处理。未测试相同的 `ped035` 文件 |
| DeepLabV3 分割 | 513×513 输入、dilation、上采样和大张量需要额外适配，当前无整网板测 | 该文件生成 2 个 NPU 子图，仍有 1 个 RESIZE_BILINEAR 在 CPU。估算系统 SRAM 约 15.8 MiB |
| Inception V1、ResNet-50 | 需重新评估分支存活、卷积规格及常量区。该 ResNet-50 文件仅权重就有约 24.3 MiB，超过板上 8 MiB SDRAM | 对应文件均编译为单一 NPU 子图。ResNet-50 估算 Flash 约 21.1 MiB，目标设备仍要提供足够存储 |
| LSTM、Transformer、生成式模型 | 当前未提供整网部署证据。优先核查动态矩阵乘、归一化、序列长度和状态存储 | 部分算子有候选路径，本次未验证完整模型。没有依据承诺全图加速 |

扩展案例的模型属性和 Vela 子图记录见[模型审计](../evaluation/npu/reports/cnn_u55.csv)。表中只引用对应文件的结论。尤其要区分 UINT8 MobileNetV2 与本次的 TF2 PTQ 文件，权重减零点后能否放进 INT8 会直接影响移植。

### 5.3 功能正确性与准确率

| P2 验证范围 | 结果 | 证据 |
| --- | --- | --- |
| 21 个硬件操作码 | 67 组指令，199 个 RTL 张量共 3,400,728 B 与 C 模型一致。实板回读 246,304 B，输出和 DMA 计数均匹配 | [FPGA 回归](../evaluation/npu/reports/npu_p2_window_board.csv) |
| 四个视觉模型 | 各 1 个输入、2 次实板推理。共回读 4,040 B，与整数参考逐字节一致 | [视觉模型串口记录](../evaluation/npu/reports/npu_p2_window_public_uart.txt) |
| KWS | 5 个输入的混合执行仿真与 C 参考逐张量一致。实板 10 次回读共 120 B 均匹配。5 个 Top-1 均与 LiteRT 相同，最大输出差异为 1 LSB | [RTL 与 LiteRT 核对](../evaluation/npu/reports/npu_u55_32_p2_rtl.csv) |
| 20 组 TFLite 单算子 | 实板 40 次回读共 322,160 B，全部匹配。排除补齐的尾通道后，11 组与 LiteRT 完全一致，9 组最大差异为 1 LSB | [单算子与 KWS 串口记录](../evaluation/npu/reports/npu_u55_32_p2_uart.txt) |

单算子和 KWS 的实板结果均与 [C 模型核对过的 RTL 输出](../evaluation/npu/u55/replay_u55_32.py)逐字节一致，DMA 读写计数相同。单次板测与对应 RTL 的 NPU 周期差绝对值分别不超过 40 拍和 22 拍。回读字节数包含向量对齐填充。上述测试只验证有限输入的实现一致性和量化误差。比较分类准确率、检测 mAP 或分割 mIoU 仍需统一预处理、带标签数据集和两侧实际推理输出。

## 6. FPGA 资源与后续实验

[P2 布局布线](npu_p2_window_zh.md#fpga-与正确性)保留 Ibex 和 Flash XIP，使用 **18,820 / 20,736** 个 Logic、**7,040 / 15,915** 个寄存器、**10,017 / 10,368** 个 CLS、**45 / 46** 个 BSRAM 和 **20 / 24** 个 DSP。NPU 域估算 Fmax 为 56.949 MHz。54 MHz 目标下最小 setup 裕量为 **+0.959 ns**，hold 裕量为 +0.215 ns。工具对 `clk_27m_d` 的通用布线给出了 `PR1014` 警告。板测覆盖了当前单板和工作条件。

这些资源数覆盖整套 SoC。仅剩一个 BSRAM，限制了可追加的权重和行缓存容量。当前数据不能证明两种 NPU 的周期差来自硅面积差异。比较门数、mm² 或 TOPS/W 需要在相同工艺、SRAM 宏、时序约束和负载下取得实现与功耗数据。

1. **视觉分类**　用逐层周期和 DMA 计数定位 ResNet8 热点。对宽卷积尝试调整空间分块和输出通道分组，记录减少权重重读所需的激活存储与端口。
2. **分割和检测**　优先在包含原生双线性放大或 VALID 池化的模型上核对指令选择、逐层耗时和端到端收益。对常用的最近邻放大，可评估复用窗口行缓存。
3. **语音**　优先测量首层直接读取 MFCC 或硬件展开的收益。对照 9.292 ms 的 CPU 展开时间，同时计入新增流量和调度成本。
4. **跨平台验证**　在 U55-32 目标系统上记录时钟、内存映射、CPU 回退和 PMU 周期，使用相同输入与计时边界验证 Vela 估算。

## 7. 复现对比

在仓库根目录的 Linux 或 WSL 环境中，按 [SDK 应用说明](../sdk/app/u55_models/README.md)准备 Python 3.12、Vela 5.3.0 和 LiteRT。以下步骤使用归档的 P2 记录，重新编译两套 U55-32 参考系统和 High End 单算子，生成 CSV 与图表。运行过程中无需连接开发板。

```bash
export PYTHON="$HOME/fpga-tools/u55-models-app/bin/python"
bash sdk/app/u55_models/run.sh fetch
out=work/u55-compare
mkdir -p "$out"
p=evaluation/npu/u55
"$PYTHON" -B "$p/compare_u55_32.py" > "$out/models.csv"
"$PYTHON" -B "$p/compare_u55_32.py" --probes > "$out/probes.csv"
"$PYTHON" -B "$p/compare_u55_32.py" --chart "$out/models.csv" > "$out/p2.svg"
"$PYTHON" -B "$p/compare_u55_32.py" --probe-chart "$out/probes.csv" > "$out/operators.svg"
cmp "$out/models.csv" evaluation/npu/reports/npu_u55_32_efficiency.csv
cmp "$out/probes.csv" evaluation/npu/reports/npu_u55_32_probes.csv
cmp "$out/p2.svg" docs/figures/npu_u55_32_efficiency.svg
cmp "$out/operators.svg" docs/figures/npu_u55_32_probes.svg
(cd "$out" && "$(dirname "$PYTHON")/vela" --supported-ops-report)
```

[统计脚本](../evaluation/npu/u55/compare_u55_32.py)校验 Vela 版本、参考配置哈希、五个原始模型哈希和编译后子图，并核对 High End 模型的编译产物哈希。单算子使用[固定种子的构图脚本](../evaluation/npu/u55/probes.py)。如需重跑 P2 流式 RTL，安装[验证工具](npu_verification_zh.md)后继续执行以下命令。首次运行会按需获取固定的 KWS 输入。

```bash
"$PYTHON" -B "$p/replay_u55_32.py" --p2 --prepare-board > "$out/p2_rtl.csv"
cmp "$out/p2_rtl.csv" evaluation/npu/reports/npu_u55_32_p2_rtl.csv
```

省略 `--prepare-board` 可仅做仿真。保留该参数时，脚本在 `work/p1/u55_32_p2_all` 生成 20 个算子和 5 个 KWS 输入的测试包。`--windows` 只用于单独复测三种窗口算子。以下命令为四个视觉模型生成整数参考，选取固定图片做 C 与流式 RTL 对照，再生成 `p2_first` 测试包。工作目录沿用 `work/p1`，实际硬件配置由 `TN_P2=p2` 和板测参数决定。

```bash
"$PYTHON" -B sdk/app/u55_models/tools/public_board.py --prepare --out work/p1/p2_public
(
  export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
  export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1
  export TN_P1=full TN_P2=p2 TN_PACKED=1 TN_DUMP_TENSORS=1 TN_DUMP_SDRAM=0 TN_HYBRID=0
  bash dv/run_npu.sh work/p1/p2_public/{vww,resnet8,mbv2,lite0}__FudanPed00001.cmd
)
python3 -B -m dv.p2_compare --prepare-public
```

按 [P2 构建步骤](npu_p2_window_zh.md)生成位流，在 PowerShell 中按实际串口运行两组板测。此操作临时替换 FPGA SRAM 配置并覆盖 SDRAM 测试区，Flash 保持不变。

```powershell
.\sdk\yolo-board.ps1 -P2 p2 -Suite p2_first -Port COM27 -Repeat 2
.\sdk\yolo-board.ps1 -P2 p2 -Suite u55_32_p2_all -Port COM27 -Repeat 2
```

回到 WSL 运行 `python3 -B -m dv.p2_compare --public-board > "$out/p2_public_board.csv"`。该步骤对照整数参考和 RTL 检查视觉模型的输入、参数、描述符、回读结果及计数。两组板测日志分别位于 `work/p1/p2_first/board-p2_p2/uart.log` 和 `work/p1/u55_32_p2_all/board-p2_p2/uart.log`。归档的[视觉模型日志](../evaluation/npu/reports/npu_p2_window_public_uart.txt)与[单算子和 KWS 日志](../evaluation/npu/reports/npu_u55_32_p2_uart.txt)包含相同的位流和固件 SHA-256。重新板测不会自动覆盖归档。
