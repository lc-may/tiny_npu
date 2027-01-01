# TinyNPU 与 Arm Ethos-U55-32

[TinyNPU 指令对照](npu_isa_zh.md#7-arm-ethos-u55-指令对照) · [模型来源](npu_u55_models_zh.md) · [同板历史对比](npu_history_zh.md) · [原始汇总](../../../evaluation/npu/reports/npu_p7_summary.csv)

## 1. 五个公开模型

两侧均按 32 MAC/周期的 INT8 峰值比较。TinyNPU 一侧为 Tang Nano 20K 上 54 MHz 的 P6 位流与 P7 程序，另一侧来自 Arm Vela 5.3.0 的 U55-32 编译器估计。两侧从相同的[原始量化模型](../../../evaluation/npu/reports/npu_u55_public_vela_summary.json)出发，分别生成自己的指令和参数。

| 模型 | TinyNPU 实测周期 | NPU 耗时 | Deep 估算周期 | High End 估算周期 | 实测 / Deep | 实测 / High End |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VWW | 945,732 | 17.514 ms | 688,201 | 683,885 | 1.37× | 1.38× |
| ResNet8 | 883,310 | 16.358 ms | 706,123 | 705,230 | 1.25× | 1.25× |
| MobileNetV2 | 29,970,216 | 555.004 ms | 24,603,652 | 22,962,140 | 1.22× | 1.31× |
| EfficientNet-Lite0 | 33,899,647 | 627.771 ms | 30,327,896 | 28,644,550 | 1.12× | 1.18× |
| KWS | 332,787 | 6.163 ms | 251,647 | 250,306 | 1.32× | 1.33× |

[两组参考系统](../../../evaluation/npu/reports/npu_u55_32_efficiency.csv)分别为 Deep Embedded 200 MHz 和 High End Embedded 500 MHz。每个比值等于 TinyNPU 实测周期除以对应估计周期。High End 下，五个模型多用约 18%–38% 的周期。存储带宽、权重编码和软件调度都影响周期，无法从这些数字单独推出 ISA 开销、工艺面积或能耗。

[原始测量](../../../evaluation/npu/reports/npu_p7_board.csv)覆盖三张图各两次以及五个 MFCC 样本各三次。时间由 NPU 周期除以 54 MHz 得到，包含描述符取指至最终 Softmax。未计入串口上传、CPU 输入布局转换、声音特征提取与模型外任务。KWS 采用 P7 重排后的首层。用于比较的有效 MAC 数取原模型工作量。

## 2. 性能差异从哪里来

- ResNet8 的有效吞吐为 14.15 MAC/拍，约为峰值的 44.23%。VWW 只有 7.92 MAC/拍。小通道和尾块无法始终填满全部位置，搬运和后处理也会占用时钟。
- [48 组窗口](../../../evaluation/npu/reports/npu_p7_windows.csv)同时包含普通卷积和深度卷积。两类运算的并行方式和数据复用不同，个别窗口的优势不能推广到全网。
- P7 可用广播和通道视图消除部分中间张量。融合残差会与权重预取争用读通路。MobileNetV2 拆开部分融合后指令数增加，周期减少 0.74%。[配对实测](../../../evaluation/npu/reports/npu_p7_pairs.csv)同时记录指令、访存和周期。
- P7 支持的 34 张定向 ONNX 图和 48 组窗口都是有限样本。U55 的命令流、权重格式、张量步长以及舍入参数有独立约束。两套 ISA 没有逐条二进制兼容关系。

## 3. 硬件与软件边界

| 维度 | TinyNPU P6 硬件和 P7 软件 | Arm Ethos-U55-32 |
| --- | --- | --- |
| INT8 计算核心 | 4 个空间位置 × 4 个输出通道 × 2 个 K 项，16 个 30 位累加器，送入后处理时符号扩展至 INT32 | 满足分块和对齐条件的普通卷积可达 32 MAC/周期。Vela 为不同卷积选择遍历方式和块形状 |
| 深度卷积 | DW、DW5 每个点积发射周期处理 1 个 K 项，最多 **16** 个有效 MAC。RGB 首层 CONV3 同样只用一半乘法器 | 手册表 4-134 和 4-135 给出 INT8 深度卷积 **4** MAC/周期，16 位激活时为 **2**。尾块和不足整组的核会降低利用率 |
| 全连接 | FC 仅处理一个空间位置，双 K 和 4 个输出通道最多贡献 8 个有效 MAC/周期，最后一组可屏蔽尾通道 | 手册将 FC 标为受权重供给限制。实际吞吐受权重编码和内存带宽影响 |
| 精度与量化 | INT8 激活、对称 INT8 权重、输入减零点后用 9 位乘法，30 位部分和及 INT32 bias，逐通道定点乘数和右移。UINT8 边界由转换器处理 | 支持 8 位量化及受约束的有符号 16 位激活 × 8 位权重，后者普通卷积峰值为 16 MAC/周期。支持 32/40 位累加等格式 |
| 特征图和权重 | SDRAM 使用 NHWC4，权重按 4 个输出通道打包。每个物理输出通道另有 12 B 量化记录 | 支持 NHWC、NHCWB16，编译器可重排并无损压缩权重，硬件解码 |
| 局部存储 | 激活 32 KiB、权重 16 KiB、查表 4 KiB、普通卷积行缓存 2 KiB、Softmax 指数表 256×21 bit，合计 54.66 KiB。另有逐元素运算缓冲和 GAP 部分和。窗口单元复用激活 RAM 中的三个 bank，权重双缓冲复用 16 KiB 权重区，队列另计 | Vela 的 U55-32 架构配置为 **16 KiB SHRAM**，用于分块计算中的共享缓冲。两侧数字覆盖的存储功能不同 |
| 存储访问 | CPU 和 NPU 共享 8 MiB SDRAM，32 位单端口，原生 BL4。DMA 有 4 项读描述符队列和 8 字写 FIFO，取指和张量访问共用端口 | 两个 AXI 主接口，可分别安排读写和只读流量。支持 DMA 预取、分块和跨层条带调度，系统 SRAM 与 Flash 由 SoC 提供 |
| 控制与观测 | Ibex 通过 APB 提交 64 B 描述符列表，轮询状态，读取取指、执行、DMA 计数。可追踪 RTL 与 C 模型的逐层结果 | APB 配置，执行专用命令流，提供中断、PMU 事件计数及 TrustZone 集成接口 |
| 模型入口 | 静态 batch=1 ONNX 子集、PyTorch 经 ONNX 导出、INT8 PTQ。公开 TFLite 模型走专用静态转换脚本 | Vela 接收量化 TFLite 或 TOSA。TFLite 路径把可加速子图替换为 `ethos-u` 自定义算子，剩余节点交给运行时 |
| 扩展与回退 | 可修改 C 模型、ABI、RTL 和 SDK。TNHY 在 Ibex 上执行已注册定点内核，未注册的规格会编译失败 | 可调整图、量化和 Vela 目标配置。CPU 节点需要目标运行时提供对应内核，还要预算子图交接和张量存储 |

TinyNPU 的缓存、DMA、计算和后处理详见[硬件设计](npu_design_zh.md)，可用组合与拒绝条件见[指令集](npu_isa_zh.md)。U55 的接口、压缩、数据类型和峰值见 [Arm TRM 第 2、3 章和第 4.8 节](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18#page=108)。Vela 版本与参数见 [5.3.0](https://pypi.org/project/ethos-u-vela/5.3.0/) 和[评估脚本](../../../evaluation/npu/u55/compare_u55_32.py)。

## 4. 厂商实机参考

| 出处 | 平台与配置 | 任务 | 公开测量 |
| --- | --- | --- | ---: |
| [Renesas 模型库](https://github.com/renesas/ruhmi-model-zoo/blob/main/vision/image_classification/mobilenetv2/README.md) | [RA8P1，U55-256](https://www.renesas.com/en/document/mah/ra8p1-group-users-manual-hardware?language=en&r=25568281#page=75)，500 MHz，权重位于外部 SDRAM，激活位于内部 SRAM | Keras MobileNetV2 1.0，224×224，仅 AI 推理 | 15.824 ms |
| [Alif 厂商测量表](https://alifsemi.com/faster-ai-mcu-inferencing-low-power-consumption/) | 高性能子系统，U55-256，400 MHz | INT8 MobileNet V2，224×224 | 20.1 ms |
| [Alif 厂商测量表](https://alifsemi.com/faster-ai-mcu-inferencing-low-power-consumption/) | U55-128，160 MHz / U55-256，400 MHz | MicroNet Medium 关键词识别 | 15.9 / 6.8 ms |

这些数据给出实际产品上的时延范围。两种 MobileNetV2 公开测量与本次 TinyNPU 的 555.004 ms 使用不同处理器、MAC 数、模型包和存储条件。MicroNet Medium 与本仓库的 DS-CNN 模型也不同。厂商数据仅供参考，周期比使用上文同源模型的 U55-32 估算。

## 5. 复核数据

按[验证指南](npu_verification_zh.md)先生成当前程序并校验板测结果，再在仓库根目录执行 `python3 -B -m evaluation.npu.u55.p7_report`。脚本将相同模型、输入和输出校验值配对，在 `work/p7/board/` 写出汇总。旧版 20 组算子对照及图表保存在[归档目录](../../../evaluation/npu/reports/README.md)，它们的 RTL 版本和 KWS 计时边界不同。
