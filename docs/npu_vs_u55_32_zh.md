# TinyNPU P3 与 Arm Ethos-U55-32 对比

[文档总览](npu_index_zh.md) · [P3 五算子优化](npu_p3_stream_zh.md) · [视觉模型板测](../evaluation/npu/reports/npu_p3_stream_public_board.csv) · [模型数据](../evaluation/npu/reports/npu_u55_32_efficiency.csv) · [单算子数据](../evaluation/npu/reports/npu_u55_32_probes.csv) · [RTL 明细](../evaluation/npu/reports/npu_p3_stream_rtl.csv) · [KWS 与单算子板测日志](../evaluation/npu/reports/npu_p3_stream_uart.txt)

本文比较 Tang Nano 20K 上的 **TinyNPU P3** 和 Arm Ethos-U55 最小的 **32 MAC/周期** 配置。TinyNPU 使用 `p2_p3` 位流（构建参数 `-P2 p3`），启用 32 路 INT8 MAC、BL4 SDRAM、DMA 队列、窗口单元和流式算子优化，保留 Ibex 和 Flash XIP。U55-32 的 Deep 和 High End 是同一核心的两套系统配置，时钟和内存条件不同。

## 1. 先看结论

在四个视觉网络上，**P3 实板周期为 U55-32 Deep 估算值的 1.12～1.59 倍，为 High End 估算值的 1.19～1.59 倍**。两套配置中差距最小的都是 EfficientNet-Lite0，最大的是 ResNet8。按相同原图工作量计算，P3 达到 **7.92～11.33 有效 MAC/周期**，相当于 32 MAC/周期峰值的 **24.7%～35.4%**。

| 模型 | P3 实测 MAC/周期 | Deep 估算 MAC/周期 | High End 估算 MAC/周期 | P3 / Deep 周期比 | P3 / High End 周期比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VWW | **7.92** | 10.88 | 10.95 | 1.37× | 1.38× |
| ResNet8 | **11.17** | 17.70 | 17.73 | 1.59× | 1.59× |
| MobileNetV2 | **9.73** | 12.22 | 13.10 | 1.26× | 1.35× |
| EfficientNet-Lite0 | **11.33** | 12.70 | 13.45 | 1.12× | 1.19× |

![四个视觉网络的有效 MAC 吞吐占峰值比例。P3 为 FPGA 实测，U55-32 的 Deep 和 High End 为 Vela 估算。](figures/npu_u55_32_efficiency.svg)

- **单算子**　20 组固定规格中，**12 组**的 P3 板测周期低于 U55-32 High End 估算值。P3 优化的 Hard Swish、全局平均池化、ReLU6、通道拼接和 2 倍最近邻放大均在其中。GAP 只相差 36 拍，约 2.4%。
- **整网差距**　四个视觉网络合计 164 条指令，每个网络只调用一次 GAP，未调用其余四种优化算子。[ResNet8 逐层对照](#33-resnet8-的时间花在哪里)显示，六层普通 3×3 卷积占整网净周期差的 **94.5%**，其中两层 16→16 卷积就占 **63.9%**。
- **模型覆盖**　P3 的四个视觉模型由 NPU 执行至 Softmax。KWS 使用 CPU 展开首层输入，含调度的混合执行耗时 **15.341 ms**，其中输入展开占 **60.6%**。Vela 将五个固定模型分别编译为单个 NPU 子图。
- **证据范围**　五个模型与 20 组算子使用相同 P3 位流和固件，每个输入实测两次。U55-32 使用 [Arm Vela 5.3.0](https://pypi.org/project/ethos-u-vela/5.3.0/) 估算，未在 U55 芯片上测量。周期比反映完成相同工作的周期开销，不能直接推断芯片加速比、面积或能效。

## 2. 硬件功能与软件栈

| 维度 | TinyNPU P3 | Arm Ethos-U55-32 |
| --- | --- | --- |
| INT8 计算核心 | 4 个空间位置 × 4 个输出通道 × 2 个 K 项，16 个 INT32 累加器 | 满足分块和对齐条件的普通卷积可达 32 MAC/周期。Vela 为不同卷积选择遍历方式和块形状 |
| 深度卷积 | DW3、DW5 每个点积发射周期处理 1 个 K 项，最多 **16** 个有效 MAC。RGB 首层 CONV3 同样只用一半乘法器 | 手册表 4-134 和 4-135 给出 INT8 深度卷积 **4** MAC/周期，16 位激活时为 **2**。尾块和不足整组的核会降低利用率 |
| 全连接 | FC 仅处理一个空间位置，双 K 和 4 个输出通道最多贡献 8 个有效 MAC/周期，最后一组可屏蔽尾通道 | 手册将 FC 标为受权重供给限制。实际吞吐受权重编码和内存带宽影响 |
| 精度与量化 | INT8 激活、对称 INT8 权重、输入减零点后用 9 位乘法，INT32 累加及 bias，逐通道定点乘数和右移。UINT8 边界由转换器处理 | 支持 8 位量化及受约束的有符号 16 位激活 × 8 位权重，后者普通卷积峰值为 16 MAC/周期。支持 32/40 位累加等格式 |
| 特征图和权重 | SDRAM 使用 NHWC4，权重按 4 个输出通道打包。每个物理输出通道另有 12 B 量化记录 | 支持 NHWC、NHCWB16，编译器可重排并无损压缩权重，硬件解码 |
| 局部存储 | 激活 32 KiB、权重 16 KiB、查表 4 KiB、LUT/CLIP/CONCAT 输入缓存 2 KiB、Softmax 指数表 256×21 bit，合计 54.66 KiB。另有 128 B 的 ADD/MUL 双缓冲和 200 B 的 GAP 部分和。窗口单元复用激活 RAM 中的三个 bank，权重双缓冲复用 16 KiB 权重区，队列另计 | Vela 的 U55-32 架构配置为 **16 KiB SHRAM**，用于分块计算中的共享缓冲。两侧数字覆盖的存储功能不同 |
| 存储访问 | CPU 和 NPU 共享 8 MiB SDRAM，32 位单端口，原生 BL4。DMA 有 4 项读描述符队列和 8 字写 FIFO，取指和张量访问共用端口 | 两个 AXI 主接口，可分别安排读写和只读流量。支持 DMA 预取、分块和跨层条带调度，系统 SRAM 与 Flash 由 SoC 提供 |
| 控制与观测 | Ibex 通过 APB 提交 64 B 描述符列表，轮询状态，读取取指、执行、DMA 计数。可追踪 RTL 与 C 模型的逐层结果 | APB 配置，执行专用命令流，提供中断、PMU 事件计数及 TrustZone 集成接口 |
| 模型入口 | 静态 batch=1 ONNX 子集、PyTorch 经 ONNX 导出、INT8 PTQ。公开 TFLite 模型走专用静态转换脚本 | Vela 接收量化 TFLite 或 TOSA。TFLite 路径把可加速子图替换为 `ethos-u` 自定义算子，剩余节点交给运行时 |
| 扩展与回退 | 可修改 C 模型、ABI、RTL 和 SDK。TNHY 在 Ibex 上执行已注册定点内核，未注册的规格会编译失败 | 可调整图、量化和 Vela 目标配置。CPU 节点需要目标运行时提供对应内核，还要预算子图交接和张量存储 |

TinyNPU 的实现细节见 [SDRAM 和 DMA](npu_p1_memory_zh.md)、[行缓存与窗口单元](npu_p2_window_zh.md)、[P3 流式算子](npu_p3_stream_zh.md)、[MAC 和缓存](npu_design_zh.md)、[ABI 与量化规则](npu_config_zh.md)、[模型工具链](npu_toolchain_zh.md)及 [TNHY](npu_hybrid_zh.md)。U55-32 的接口、压缩、数据类型和逐算子峰值见 [Arm TRM 第 2、3 章和第 4.8 节](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18#page=108)，编译行为见 [Arm Vela 5.3.0 说明](https://pypi.org/project/ethos-u-vela/5.3.0/)。16 KiB 来自该版本 `architecture_features.py` 中的 16 个 1 KiB bank。

### P3 的访存能力与边界

| 功能 | P3 做了什么 | 仍受什么限制 |
| --- | --- | --- |
| 原生 BL4 | 连续对齐的 4 个 32 位字共用一个读或写命令 | 单次物理突发 16 B，短尾和跨行访问需拆分。读写共享 54 MHz 数据总线，合计理论上限 216 MB/s |
| 请求合并 | PW 合并 4 个连续像素，ADD、MUL 每路最多合并 8 字 | 单个 PW 逻辑请求最长 1,280 字，仲裁器按同 bank、同行最多 32 字分段，再发物理突发 |
| 数据预取 | ADD、MUL 轮换两区输入。无残差 PW 和符合条件的 DENSE3 可在计算时预取下一组权重 | DENSE3 要求完整窗口分块且每组权重长度 K 小于 2,048 字。256→256 的 3×3 卷积超出该范围 |
| DMA 调度 | 读请求可排队，连续写可共用一次行激活，写队列达到 4 字时优先排写 | 队列可让计算与传输重叠，物理端口每次仍执行一个数据流。队列深度不能当作 AXI 并发事务数 |
| 行缓存 | 每次按行读取 NHWC4，最多并行读出三行，每个字含四个通道 | 输入行距 `W × (C / 4)` 最多 2,047 个 32 位字，输出仍共用写 FIFO |
| 局部池化 | 两行并读做 2×2 均值，三行并读做 3×3 最大值，后者复用重叠行 | 快速路径要求 VALID、步长 2。其他合法池化按通用路径执行，GAP 单独实现 |
| 双线性放大 | `BILINEAR2` 以一条指令直接写入 2 倍输出，省去中间张量 | 输入输出同一 INT8 量化域，坐标为 `asymmetric`，越界时夹紧。超宽行会报错 |
| LUT、CLIP、CONCAT | 共用一块 512×32 位输入缓存。LUT 预取常量表，CLIP 每次裁剪四通道，拼接的两路分别维护读取位置 | 每个输入块最多 256 字。拼接要求通道 4 对齐、空间形状与量化域相同 |
| 全局平均池化 | 按 NHWC4 顺序读入，交错更新最多 16 组四通道部分和。每个通道用 8 拍完成除法迭代 | 顺序读要求通道数 ≤64 且输入 ≤65,535 字，超出时按通道组跨距读 |
| 最近邻放大 | `UP2` 复用行缓存，将每个源像素复制到 2×2 输出区域 | 输入行距 ≤2,047 字时只读一次输入，超宽行使用逐字路由 |

**片上缓存与系统 SRAM。** Vela 报告的 `sram_memory_used` 统计部署时的系统 SRAM，口径与两种核心的内部缓存不同。例如 High End 下，MobileNetV2 估算需要 1,474.22 KiB 系统 SRAM 和 3,385.38 KiB Flash。TinyNPU 该模型有 3,692,624 B 打包参数，此外还需特征图和描述符空间。参数包与 Vela 的整个 Flash 分配范围也不同。

## 3. 五个相同模型的执行效率

### 3.1 计量口径

复用了[固定版本和 SHA-256](../evaluation/npu/reports/npu_u55_public_vela_summary.json)对应的五个原始模型。TinyNPU 与 Vela 各自从原始 FlatBuffer 转换，两者不能互相执行对方的指令流。所有测试均为 batch=1。

| 系统 | NPU 频率 | INT8 理论峰值 | 内存条件 |
| --- | ---: | ---: | --- |
| TinyNPU P3 | 54 MHz | 1.728 GMAC/s | 32 位 SDRAM，216 MB/s，CPU 27 MHz |
| U55-32 Deep 估算 | 200 MHz | 6.4 GMAC/s | `Ethos_U55_Deep_Embedded`，SRAM 1.6 GB/s，片外 Flash 0.1 GB/s |
| U55-32 High End 估算 | 500 MHz | 16 GMAC/s | `Ethos_U55_High_End_Embedded`，SRAM 4 GB/s，片外 Flash 0.5 GB/s |

两套 Arm 参考系统采用随 Vela 安装的 `Arm/vela.ini`、`Shared_Sram` 和 `Performance`。带宽为配置中的标称十进制值。时钟、带宽和访问延迟同时变化，200 和 500 MHz 均为参考配置值。若乘、加各算一次操作，上表 GMAC/s 乘 2 即为 GOPS。

- **有效 MAC** 按原图的 CONV_2D、DEPTHWISE_CONV_2D 和 FULLY_CONNECTED 累计，每层取权重元素数乘输出位置数，计入补边位置。两侧使用同一分子。池化、激活、重排、额外选择器和 Softmax 不增加分子，执行这些操作花费的周期仍计入分母。
- **有效 MAC/周期** = 原图有效 MAC ÷ NPU 总周期。再除以 32 得到第 1 节图中的峰值占比。它反映完成原图工作的效率，无法直接推断每个乘法器的忙闲。Vela 的 `nn_macs` 另存于 CSV，未混入该指标。
- **总周期** 分别取 P3 实板 NPU 计数器均值与 Vela `cycles_total`。P3 周期包含取指、检查、计算与 DMA 等待。Vela 总周期已计入估算的访存影响，不能直接把各类可能重叠的周期相加。
- **周期比** = P3 周期 ÷ 对应的 Vela 估算周期。数值越小，P3 完成同一工作的相对周期开销越低。对计时范围不同的 KWS 单独说明。

### 3.2 四个视觉模型的 FPGA 实测

四个模型均使用固定图片 `FudanPed00001`。每个模型在 P3 位流上跑两次，取 NPU 计数器的算术平均值，保留半拍精度。[串口原始记录](../evaluation/npu/reports/npu_p3_stream_public_uart.txt)包含位流和固件哈希、输入包 CRC、取指和执行周期、DMA 字数及结果回读。[汇总 CSV](../evaluation/npu/reports/npu_u55_32_efficiency.csv)中的 `p3_source=fpga` 标识这些结果。[板测明细](../evaluation/npu/reports/npu_p3_stream_public_board.csv)还列出两次实测值、流式 RTL 周期及各类优化指令数。全局平均池化使用独立的 GAP 指令。

| 模型 | 原图 MAC | P3 实测周期 | Deep 估算周期 | High End 估算周期 | P3 周期比 Deep / High End |
| --- | ---: | ---: | ---: | ---: | ---: |
| VWW | 7,489,664 | 945,732 | 688,201 | 683,885 | 1.37 / 1.38 |
| ResNet8 | 12,501,632 | 1,119,260 | 706,123 | 705,230 | 1.59 / 1.59 |
| MobileNetV2 | 300,775,552 | 30,914,132.5 | 24,603,652 | 22,962,140 | 1.26 / 1.35 |
| EfficientNet-Lite0 | 385,187,552 | 33,984,689 | 30,327,896 | 28,644,550 | 1.12 / 1.19 |

| 模型 | P3 实测 ms | Deep 估算 ms | High End 估算 ms | P3 DMA 字节 | P3 有效 DMA 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VWW | 17.514 | 3.441 | 1.368 | 779,892 | 44.5 MB/s |
| ResNet8 | 20.727 | 3.531 | 1.410 | 828,764 | 40.0 MB/s |
| MobileNetV2 | 572.484 | 123.018 | 45.924 | 20,268,716 | 35.4 MB/s |
| EfficientNet-Lite0 | 629.346 | 151.639 | 57.289 | 22,854,408 | 36.3 MB/s |

**访存开销。** DMA 字节数取执行期有效读写字数之和乘 4，包含权重、量化参数和特征图，排除取指、CPU 访问和突发中被屏蔽的拍。有效 DMA 吞吐取上述字节数除以整网 NPU 时间，包含计算和等待。35.4～44.5 MB/s 是整网平均值，不能据此判断 SDRAM 忙碌时的带宽利用率。要判断某层是否受访存限制，还需对照该层的计算周期、突发长度、等待和权重重读次数。

**周期与耗时。** 视觉模型耗时只统计 NPU，排除 UART、预处理和 CPU 运行时开销。以 MobileNetV2 为例，P3 的有效 MAC/周期为 9.73，High End 估算为 13.10，周期比约 1.35。High End 的配置时钟又是实板的 9.26 倍，两者推理耗时之比约为 12.47。内存配置、编译策略和图改写也会影响周期比。

### 3.3 ResNet8 的时间花在哪里

**六层普通 3×3 卷积（DENSE3）占 P3 整网周期的 75.0%，贡献了相对 High End 估算值的 94.5% 净周期差。** 其中最值得先优化的是 32×32 特征图上的两层 16→16 卷积。两层合计多用 264,559 拍，占整网净差的 **63.9%**。第一层 RGB 卷积单独统计。

实板提供整网计数。下表用同一输入和指令的[流式 RTL 逐层计数](../evaluation/npu/reports/npu_u55_32_resnet8_layers.csv)拆分开销，RTL 合计 1,119,217 拍，比实板均值少 43 拍，读写字数完全一致。U55-32 一侧取 Vela High End 的逐层 `Op Cycles`，合计与整图估算一致。指令从 0 开始编号，差值为 P3 RTL 减去 Vela 估算。负值会抵消部分正差。

| 原图操作 | P3 指令号 | P3 RTL 周期 | High End 估算周期 | 周期差 |
| --- | --- | ---: | ---: | ---: |
| RGB 3×3，3→16 | 0 | 65,641 | 53,146 | +12,495 |
| 普通 3×3，输出 32×32，16→16 两层 | 1、2 | 466,083 | 201,524 | **+264,559** |
| 普通 3×3，输出 16×16，16→32、32→32 | 4、5 | 216,635 | 128,744 | +87,891 |
| 普通 3×3，输出 8×8，32→64、64→64 | 9、10 | 156,399 | 117,780 | +38,619 |
| 两条捷径的 1×1 步长 2 卷积，P3 各用 DW 采样和 PW | 6+7、11+12 | 66,017 | 27,374 | +38,643 |
| 三次残差 ADD | 3、8、13 | 143,573 | 172,032 | −28,459 |
| GAP、FC、Softmax | 14–16 | 4,869 | 4,630 | +239 |
| **整网** | **0–16** | **1,119,217** | **705,230** | **+413,987** |

**相同的 MAC 数，准备输入的时间相差近 9 倍。** 指令 1 和 10 都执行 2,359,296 个 MAC，点积阶段都是 73,728 拍，达到 32 MAC/周期。指令 1 的输入窗口准备阶段用 127,053 拍，指令 10 只用 14,315 拍。两层总周期分别为 233,002 和 100,493。较小的空间尺寸减少要组装的窗口，更多输出通道也让同一个窗口被更多卷积核复用。

**重叠区域被反复读取。** 指令 1 和 2 各自的输入只有 32×32×16 B，即 4,096 个 32 位字。当前 [DENSE3 取数路径](../rtl/npu/tn_route.sv)按输出位置逐点组装 3×3 窗口，每层实际发出 8,836 次输入读请求，每次 4 字，共 35,344 字，达到输入大小的 **8.63 倍**。每层其余 3,120 个读字用于权重和量化参数。两层合计在 [XWAIT 状态](../rtl/npu/tn_engine.sv)花费 254,195 拍，占这两层周期的 **54.5%**。该状态包含坐标和边界处理、补零、发请求、等待及填充，不能把全部时间都算作 SDRAM 等待。

**卷积优先的部署选项。** [P4 专项板测](npu_p4_dense_zh.md)复用了路由输入缓存，六层 DENSE3 的窗口准备周期从 350,620 降至 141,830。ResNet8 实板两次均值为 **910,410 拍（16.859 ms）**，相对 High End 估算的周期比为 **1.29**。P4 使用不同的位流，独立 CLIP、LUT 和 CONCAT 较慢，本文其余图表统一使用 P3。

### 3.4 KWS 的混合执行计时

P3 从 49×10×1 量化 MFCC 开始，Ibex 为 10×4、步长 2 的首层执行 IM2COL，再提交包含 40→64 PW 的 12 条 NPU 描述符。5 个固定输入各实测两次，取 [10 次板测](../evaluation/npu/reports/npu_p3_stream_uart.txt)的算术平均值。Vela 将含首层的完整原图下放给 U55-32。两侧均排除音频特征提取。

| 实现及阶段 | 时钟 | 平均计数或估算周期 | 耗时 ms |
| --- | ---: | ---: | ---: |
| P3 实板，CPU 展开 | 27 MHz | 250,893.9 | 9.292 |
| P3 实板，NPU 段 | 54 MHz | 320,905.6 | 5.943 |
| **P3 实板，混合执行总计** | **27 MHz 计时器** | **414,198.8** | **15.341** |
| U55-32 Deep，Vela 整图 | 200 MHz | 251,647 | 1.258 |
| U55-32 High End，Vela 整图 | 500 MHz | 250,306 | 0.501 |

[混合运行时](../sdk/bsp/tiny_npu_hybrid.c)在计划校验后开始计时。`cpu_ticks` 包含 CPU 内核、NPU 运行和约 0.106 ms 的调度等开销。CPU 展开占总时间的 60.6%，其优化价值高于继续缩短相同比例的 NPU 段。两个时钟域的计数不能直接相加。CSV 中 `p3_source=fpga_npu_only` 的周期、DMA 和 `p3_ms` 仅对应 NPU 段，`p3_im2col_ms`、`p3_hybrid_ms` 分列 CPU 展开与混合总时间。KWS 不计算整网周期比或 P3 整网 MAC/周期。

## 4. 哪些算子拉开了差距

[20 组固定规格](../evaluation/npu/reports/npu_u55_32_probes.csv)采用相同的 TFLite 定义。TinyNPU P3 取[两次板测](../evaluation/npu/reports/npu_p3_stream_uart.txt)的周期均值，U55-32 采用 High End 系统的 Vela 估算。除 FC 和 Softmax 外，输入空间均为 16×16。周期比小于 1 表示 P3 在该规格下使用的周期较少。

按 P3 实测周期与 High End 估算周期之比降序排列，差距最大的五组依次是**步长 2 的逐点卷积 PW（1.91）、256→256 的 3×3 卷积（1.89）、按通道 MUL（1.55）、64→64 的 3×3 卷积（1.32）和 10 类 Softmax（1.23）**。

优化整网时，还要考虑每次调用相差多少周期以及调用次数。步长 2 的 PW 高出估算 5,361 拍，256→256 的 3×3 卷积高出约 **423 万拍**。如果目标网络包含这两种相同规格且各执行一次，优先优化后者更有价值。

![20 组算子的 P3 实测周期与 U55-32 High End 估算周期之比，从低到高排列。绿色标出 P3 优化的五种算子。](figures/npu_u55_32_probes.svg)

| 算子 | P3 实测周期 | U55-32 估算周期 | 周期比 | P3 DMA 字节 |
| --- | ---: | ---: | ---: | ---: |
| RGB 3×3，3→8，步长 2 | 3,054 | 2,944 | 1.04 | 2,872 |
| PW 16→32 | 21,251 | 19,376 | 1.10 | 13,184 |
| PW 16→32，步长 2 | 11,279 | 5,918 | 1.91 | 9,424 |
| DW 3×3，16 通道 | 13,593 | 15,128 | 0.90 | 8,528 |
| DW 3×3，步长 2 | 5,801.5 | 5,248 | 1.11 | 5,456 |
| DW 5×5，16 通道 | 17,980.5 | 32,136 | 0.56 | 8,784 |
| 普通 3×3，64→64 | 396,078 | 301,096 | 1.32 | 339,968 |
| 普通 3×3，256→256 | 8,972,276.5 | 4,737,736 | 1.89 | 13,650,944 |
| FC 256→10 | 1,554 | 2,544 | 0.61 | 3,484 |
| 同形 ADD | 20,551 | 24,576 | 0.84 | 12,288 |
| 按通道 MUL | 19,008 | 12,288 | 1.55 | 12,288 |
| ReLU6 | 3,364.5 | 8,576 | 0.39 | 8,192 |
| Hard Swish（LUT） | 7,530.5 | 8,896 | 0.85 | 8,448 |
| 全局平均池化 GAP | 1,452 | 1,488 | 0.98 | 4,112 |
| 2×2 均值池化，步长 2 | 2,912.5 | 3,022 | 0.96 | 5,120 |
| 3×3 最大池化，步长 2 | 2,617.5 | 2,814 | 0.93 | 4,384 |
| 沿通道拼接 | 8,699 | 17,152 | 0.51 | 16,384 |
| 最近邻放大 2 倍 | 17,862 | 34,526 | 0.52 | 20,480 |
| 双线性放大 2 倍 | 26,030 | 34,630 | 0.75 | 20,480 |
| Softmax，10 类 | 2,338.5 | 1,894 | 1.23 | 1,072 |

**深度卷积和 PW。** 步长 1 的 DW5 每次完成 102,400 个原图 MAC，P3 达到 5.70 MAC/周期，Vela 估算为 3.19。DW3 从步长 1 切换为步长 2 后，周期比从 0.90 变为 1.11。步长 2 的 PW 还需先做 DW 采样，再运行 PW，周期比达到 1.91。单一形状的结果不能代表整类算子。

**宽卷积。** 256→256 的 3×3 卷积每组有 2,304 个权重字，超过双缓冲的单区容量。P3 每块缓存 12 个输入窗口，供 64 个 OC4 复用。22 块各自重新装载权重和量化记录。仅权重就要读取 `22 × 64 × 2,304 = 3,244,032` 字，占全部 3,396,352 个读字的 **95.5%**。P3 达到 16.83 有效 MAC/周期，High End 估算为 31.87。64→64 的同类卷积符合预取条件，周期比为 1.32。两组的分块和读写量均不同，不能把差异全部归因于预取。

**逐元素操作。** 同形 ADD 和按通道 MUL 都传输 12,288 B，实测分别为 20,551 和 19,008 周期。两组的 Vela 估算相差一倍，因而周期比分别为 0.84 和 1.55。解释周期比时要同时查看绝对周期。

**P3 优化的五个算子。** 五组输入均为 INT8，形状 1×16×16×16，拼接使用两个同形输入。有效输出均与 LiteRT 逐元素相同。下表按 P3 的 54 MHz 和 High End 的 500 MHz 分别换算耗时，U55-32 的周期取自上表。

| 算子 | P3 读字 / 写字 | P3 / 估算周期比 | P3 实测 μs | High End 估算 μs |
| --- | ---: | ---: | ---: | ---: |
| Hard Swish（LUT） | 1,088 / 1,024 | 0.847 | 139.45 | 17.79 |
| 全局平均池化 GAP | 1,024 / 4 | 0.976 | 26.89 | 2.98 |
| ReLU6 | 1,024 / 1,024 | 0.392 | 62.31 | 17.15 |
| 通道拼接 | 2,048 / 2,048 | 0.507 | 161.09 | 34.30 |
| 最近邻放大 2 倍 | 1,024 / 4,096 | 0.517 | 330.78 | 69.05 |

- **查表与路由。** Hard Swish 使用共享的 256 B 查找表。ReLU6 和通道拼接按块读取连续数据，拼接的两路独立推进。五项里 ReLU6 的周期比最低，为 0.392。
- **池化与放大。** GAP 在本例顺序读完 1,024 字，写回 4 字。最近邻和双线性均只读一遍输入，写出 32×32×16 个字节，两者读写量相同。最近邻直接复制像素，双线性需要取相邻点、求和与取整。
- **频率差异。** High End 的参考时钟是 P3 的 9.26 倍。五项的 P3 实测周期都更少，折算到微秒后仍是 High End 的估算时间更短。GAP 的周期差仅为 36 拍，不能据此认定实物芯片性能排序。

## 5. 算子和模型支持广度

### 5.1 用同一份算子表衡量

要从 TinyNPU 的操作码查到 U55 的计算命令，请看 [21 条指令对照表](npu_isa_zh.md#7-arm-ethos-u55-指令对照)。表中区分了计算启动次数和完整命令流的条数。

Vela 5.3.0 的 `--supported-ops-report` 中，U55/U65 共用的 TFLite 候选表有 **55 个算子名**，每项都受数据类型、尺寸、量化及算子特定规则限制。TinyNPU P3 提供 **21 个硬件操作码**，工具链可通过融合、查表、子图改写或多条指令组合实现更多上层算子。

本次 [20 组单算子测试](../evaluation/npu/reports/npu_u55_32_probes.csv)涉及 **13 个不同的 TFLite 算子名**。例如 CONV_2D 有 5 组形状，AVERAGE_POOL_2D 分别测试全局平均和局部均值。样例覆盖数、硬件指令数和编译器候选名称数的含义不同，三者不能直接换算为部署成功率。

**移植时还要区分模型入口。** [ONNX 工具链](npu_toolchain_zh.md)可把通道连续且 4 对齐的 Split 转换成多条 SLICE。TFLite 路径需要独立验证。ONNX 的 2 倍 `Resize` 使用 `linear` 和 `asymmetric` 时，本文使用 `--target p2_p3`，满足量化域、行距和形状约束后生成原生 `BILINEAR2`（操作码 21）。最近邻仍用 `UP2`（操作码 8）。已有的 `UP2 + AVGPOOL` 描述符不会在运行时合并。其他坐标规则需核查 TNHY 的 CPU 内核覆盖范围。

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
| KWS，49×10×1 量化 MFCC | P3 实板验证 CPU 展开加 12 条 NPU 描述符，5 个输入各运行两次，混合执行均值 15.341 ms | 两套配置均完整下放，模型外的音频前处理另计 |
| MobileNetV3-Small 混合精度版本 | 浮点片段需离线量化和改写，尚无该文件的 P3 整网验证 | [该文件的编译记录](../evaluation/npu/reports/npu_p1_vela.csv)显示 FLOAT32 HARD_SWISH 被拒绝。不能外推到其他量化版本 |
| 行人检测、SSD | `ped035` 用 128 条指令，含 11 次拼接和 2 次 UP2。一次合成输入的 [P3 板测](../evaluation/npu/reports/npu_p3_stream_board.csv)为 213.896 ms，三个检测头均匹配，解码与 NMS 另计。SSD 文件未在 TinyNPU 完整验证 | 另测的 SSD MobileNetV2 COCO 文件有 1 个 NPU 子图，CPU 保留 2 个 DEQUANTIZE 和检测后处理。未测试相同的 `ped035` 文件 |
| DeepLabV3 分割 | 513×513 输入、dilation、上采样和大张量需要额外适配，当前无整网板测 | 该文件生成 2 个 NPU 子图，仍有 1 个 RESIZE_BILINEAR 在 CPU。估算系统 SRAM 约 15.8 MiB |
| Inception V1、ResNet-50 | 需重新评估分支存活、卷积规格及常量区。该 ResNet-50 文件仅权重就有约 24.3 MiB，超过板上 8 MiB SDRAM | 对应文件均编译为单一 NPU 子图。ResNet-50 估算 Flash 约 21.1 MiB，目标设备仍要提供足够存储 |
| LSTM、Transformer、生成式模型 | 当前未提供整网部署证据。优先核查动态矩阵乘、归一化、序列长度和状态存储 | 部分算子有候选路径，本次未验证完整模型。没有依据承诺全图加速 |

扩展案例的模型属性和 Vela 子图记录见[模型审计](../evaluation/npu/reports/cnn_u55.csv)。表中只引用对应文件的结论。尤其要区分 UINT8 MobileNetV2 与本次的 TF2 PTQ 文件，权重减零点后能否放进 INT8 会直接影响移植。

### 5.3 功能正确性与准确率

| P3 验证范围 | 结果 | 证据 |
| --- | --- | --- |
| 21 个硬件操作码 | 83 组指令，215 个 RTL 张量共 3,545,540 B 与 C 模型一致。实板回读 391,116 B，输出和 DMA 计数均匹配 | [FPGA 回归](../evaluation/npu/reports/npu_p3_stream_board.csv) |
| 四个视觉模型 | 各 1 个输入、2 次实板推理。共回读 4,040 B，与整数参考逐字节一致 | [视觉模型串口记录](../evaluation/npu/reports/npu_p3_stream_public_uart.txt) |
| KWS | 5 个输入的混合执行仿真与 C 参考逐张量一致。实板 10 次回读共 120 B 均匹配。5 个 Top-1 均与 LiteRT 相同，最大输出差异为 1 LSB | [RTL 与 LiteRT 核对](../evaluation/npu/reports/npu_p3_stream_rtl.csv) |
| 20 组 TFLite 单算子 | 实板 40 次回读共 322,160 B，全部匹配。排除补齐的尾通道后，11 组与 LiteRT 完全一致，9 组最大差异为 1 LSB | [单算子与 KWS 串口记录](../evaluation/npu/reports/npu_p3_stream_uart.txt) |
| ONNX 串联验证 | CLIP → LUT → CONCAT → UP2 → GAP，3 个输入逐层匹配，实板每次读 3,648 字、写 3,074 字 | [串联板测日志](../evaluation/npu/reports/npu_p3_stream_onnx_uart.txt) |

单算子和 KWS 的实板结果均与 [C 模型核对过的 RTL 输出](../evaluation/npu/u55/replay_u55_32.py)逐字节一致，DMA 读写计数相同。单次板测与对应 RTL 的 NPU 周期差绝对值分别不超过 43 拍和 30 拍。回读字节数包含向量对齐填充。上述测试只验证有限输入的实现一致性和量化误差。比较分类准确率、检测 mAP 或分割 mIoU 仍需统一预处理、带标签数据集和两侧实际推理输出。

## 6. FPGA 资源与后续实验

[P3 布局布线](npu_p3_stream_zh.md#验证和-fpga-资源)保留 Ibex 和 Flash XIP，使用 **19,354 / 20,736** 个 Logic、**6,996 / 15,915** 个寄存器、**10,212 / 10,368** 个 CLS、**46 / 46** 个 BSRAM 和 **20 / 24** 个 DSP。NPU 域估算 Fmax 为 54.817 MHz。54 MHz 目标下最小 setup 裕量为 **+0.276 ns**，hold 裕量为 **+0.288 ns**。仍有 `clk_27m_d` 使用通用时钟布线的 `PR1014` 警告，板测覆盖当前单板和工作条件。

这些资源数覆盖整套 SoC。BSRAM 已用满，CLS 仅剩 156 个。扩大权重缓存需要复用或重新分配片上存储。当前数据不能证明两种 NPU 的周期差来自硅面积差异。比较门数、mm² 或 TOPS/W 需要在相同工艺、SRAM 宏、时序约束和负载下取得实现与功耗数据。

1. **视觉分类**　[P4](npu_p4_dense_zh.md) 已在 ResNet8 上验证行复用。对宽卷积尝试调整空间分块和输出通道分组，记录减少权重重读所需的激活存储与端口。
2. **算子调度**　评估步长 2 的 PW 直接按步长读输入，减少额外的 DW 采样与中间张量。对按通道 MUL 测量反复读取同一组系数的开销，评估在已有缓存中保留系数。
3. **语音**　优先测量首层直接读取 MFCC 或硬件展开的收益。对照 9.292 ms 的 CPU 展开时间，同时计入新增流量和调度成本。
4. **跨平台验证**　在 U55-32 目标系统上记录时钟、内存映射、CPU 回退和 PMU 周期，使用相同输入与计时边界验证 Vela 估算。

## 7. 复现对比

在仓库根目录的 Linux 或 WSL 环境中，按 [SDK 应用说明](../sdk/app/u55_models/README.md)准备 Python 3.12、Vela 5.3.0 和 LiteRT。以下步骤使用归档的 P3 记录，重新编译两套 U55-32 参考系统和 High End 单算子，生成 CSV 与图表。运行过程中无需连接开发板。

```bash
export PYTHON="$HOME/fpga-tools/u55-models-app/bin/python"
bash sdk/app/u55_models/run.sh fetch
out=work/u55-compare
mkdir -p "$out"
p=evaluation/npu/u55
"$PYTHON" -B "$p/compare_u55_32.py" > "$out/models.csv"
"$PYTHON" -B "$p/compare_u55_32.py" --probes > "$out/probes.csv"
"$PYTHON" -B "$p/compare_u55_32.py" --chart "$out/models.csv" > "$out/p3.svg"
"$PYTHON" -B "$p/compare_u55_32.py" --probe-chart "$out/probes.csv" > "$out/operators.svg"
cmp "$out/models.csv" evaluation/npu/reports/npu_u55_32_efficiency.csv
cmp "$out/probes.csv" evaluation/npu/reports/npu_u55_32_probes.csv
cmp "$out/p3.svg" docs/figures/npu_u55_32_efficiency.svg
cmp "$out/operators.svg" docs/figures/npu_u55_32_probes.svg
(cd "$out" && "$(dirname "$PYTHON")/vela" --supported-ops-report)
```

[统计脚本](../evaluation/npu/u55/compare_u55_32.py)校验 Vela 版本、参考配置哈希、五个原始模型哈希和编译后子图，并核对 High End 模型的编译产物哈希。单算子使用[固定种子的构图脚本](../evaluation/npu/u55/probes.py)。如需重跑 P3 流式 RTL，安装[验证工具](npu_verification_zh.md)后继续执行以下命令。首次运行会按需获取固定的 KWS 输入。

```bash
"$PYTHON" -B "$p/replay_u55_32.py" --p3 --prepare-board > "$out/p3_rtl.csv"
cmp "$out/p3_rtl.csv" evaluation/npu/reports/npu_p3_stream_rtl.csv
```

省略 `--prepare-board` 可仅做仿真。保留该参数时，脚本在 `work/p1/u55_32_p3` 生成 20 个算子和 5 个 KWS 输入的测试包。以下命令为四个视觉模型生成整数参考，选取固定图片做 C 与流式 RTL 对照，再生成 `p3_first` 测试包。工作目录沿用 `work/p1`，实际硬件配置由 `TN_P2=p3` 和板测参数决定。

```bash
"$PYTHON" -B sdk/app/u55_models/tools/public_board.py --prepare --out work/p3/vision
(
  export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
  export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1
  export TN_P1=full TN_P2=p3 TN_PACKED=1 TN_DUMP_TENSORS=1 TN_DUMP_SDRAM=0 TN_HYBRID=0
  bash dv/run_npu.sh work/p3/vision/{vww,resnet8,mbv2,lite0}__FudanPed00001.cmd
)
python3 -B -m dv.p3_compare --prepare-public
```

要复现 ResNet8 逐层对照，在上面四个视觉模型的仿真命令中增加 `export TN_LAYER_TRACE=1`，保持输入顺序不变以复现 SDRAM 刷新相位。[仿真探针](../evaluation/npu/rtl_trace/probe.sv)逐指令记录各状态占用的周期和 DMA 请求，不改动 FPGA 逻辑。在同一 WSL 环境中运行以下命令，脚本会核对两侧整网总周期及 P3 的读写总量，再输出逐层对照。

```bash
"$PYTHON" -B "$p/compare_u55_32.py" --resnet8-layers work/npu_profile/states.csv > "$out/resnet8_layers.csv"
cmp "$out/resnet8_layers.csv" evaluation/npu/reports/npu_u55_32_resnet8_layers.csv
```

按 [P3 构建步骤](npu_p3_stream_zh.md)生成位流，在 PowerShell 中按实际串口运行两组板测。此操作临时替换 FPGA SRAM 配置并覆盖 SDRAM 测试区，Flash 保持不变。

```powershell
.\sdk\yolo-board.ps1 -P2 p3 -Suite p3_first -Port COM27 -Repeat 2
.\sdk\yolo-board.ps1 -P2 p3 -Suite u55_32_p3 -Port COM27 -Repeat 2
```

回到 WSL。以下命令分别核对两组新板测的原始输出、计数及上传记录。复测结果写入工作区，归档保持不变。

```bash
python3 -B -m dv.p3_compare --public-board > "$out/p3_public_board.csv"
python3 -B -m dv.p3_compare --local-rtl "$out/p3_rtl.csv" > "$out/p3_compare.csv"
```

两组板测日志分别位于 `work/p1/p3_first/board-p2_p3/uart.log` 和 `work/p1/u55_32_p3/board-p2_p3/uart.log`。归档的[视觉模型日志](../evaluation/npu/reports/npu_p3_stream_public_uart.txt)与[单算子和 KWS 日志](../evaluation/npu/reports/npu_p3_stream_uart.txt)包含相同的位流和固件 SHA-256。
