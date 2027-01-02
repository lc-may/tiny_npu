# TinyNPU v2 开发目标与 ISA 决策

[现行 A+B 文档](../../docs/npu/v2/README.md) · [Deep 逐层设计](deep/README.md) · [原始开发计划与完整 ISA 对照](https://github.com/lc-may/tiny_npu/blob/0bc486284e8045c13e5d91812794e02a1ef3037f/npu/md/README.md)

这里保留设计目标、选择依据和未实现项。实现以 [RTL 架构](../../docs/npu/v2/architecture_zh.md)和 [ISA 字段](../../docs/npu/v2/isa_zh.md)为准。历史流水优化的“阶段 A、B”早于本轮 ESP-DL A+B，比较数据时先核对位流摘要。

[目标与基线](#goals) · [性能瓶颈](#performance) · [ISA 对照](#isa) · [RTL 架构](#rtl) · [SRAM 预算](#sram) · [C Model 与编译器](#compiler) · [版本管理](#versions) · [开发阶段与验收](#delivery)

<a id="goals"></a>

## 1. 目标与基线

| 初始目标 | 已验证的结果 | 适用范围 |
|---|---|---|
| 保持 32 路 INT8 MAC | A+B 保留 32 路，另有两路 INT16 点积 | 峰值取决于操作路径与有效通道 |
| 五网逐个达到 U55-32 周期目标 | 早期流水版和紧凑版均达到两档估算 | P7 固定输入，当前 A+B 未沿用该结果验收 |
| NPU 内部存储 <32,000 B | A+B 保守上限 31,356 B | 包含整块 BSRAM、RAM16 和全部 NPU 寄存器 |
| Tang Nano 20K 时序 | NPU / SDRAM 54 MHz、Ibex 27 MHz | [A+B 时序和资源](../../evaluation/npu/v2/reports/v2_ab_resources.csv) |
| 算子参数化与端到端验证 | 变长命令、显式窗口、视图、量化和 D15 扩展 | [55 份 ESP-DL 文件](../../docs/npu/v2/espdl_ab_all_zh.md) 中 33 份纯 NPU，19 份主机协同，3 份浮点暂缓 |

<a id="performance"></a>

## 2. 周期目标与瓶颈

对每个模型分别比较。基本目标为 Deep Embedded，进阶目标为 High End Embedded。固定[模型和量化版本](../../evaluation/npu/reports/npu_u55_public_vela_summary.csv)，Vela 5.3.0 使用 `ethos-u55-32`、`Shared_Sram`、`Performance`。[Vela 估算](../../evaluation/npu/reports/npu_u55_32_efficiency.csv)没有采集 U55 芯片计数器。

| 模型 | [v1 P7 实板均值](../../evaluation/npu/reports/npu_p7_summary.csv) | Deep 估算 | High End 估算 | [v2 slim02 实板最大值](../../evaluation/npu/v2/reports/v2_slim_summary.csv) |
|---|---:|---:|---:|---:|
| VWW | 945,732 | 688,201 | 683,885 | 661,557 |
| ResNet8 | 883,310 | 706,123 | 705,230 | 703,634 |
| MobileNetV2 | 29,970,216 | 24,603,652 | 22,962,140 | 20,688,748 |
| EfficientNet-Lite0 | 33,899,647 | 30,327,896 | 28,644,550 | 25,864,532 |
| DS-CNN KWS | 332,787 | 251,647 | 250,306 | 249,563 |

单位为 NPU 周期。计时从任务启动到最终 Softmax 写回并排空，含取指、等待和后处理。上传、CPU 打包和 KWS 输入重排另列。有效 MAC/拍以原图 Conv、DW 和 FC 工作量计算，排除填充产生的额外乘法。历史[流水版](../../docs/npu/v2/overlap_zh.md)和[紧凑版](../../docs/npu/v2/compact_zh.md)各测 17 份输入、每份三次，整网结果不能外推到每一层或其他位流。

<a id="isa"></a>

## 3. ISA 设计及 U55 详细对照

[v1](../../docs/npu/v1/npu_isa_zh.md) 每次装入完整 64 B 描述符。v2 在前端用可复用的配置字重建 16 字描述符，保留执行器的 22 个基础操作码。以下比较命令语义，编码与 Arm 不兼容。U55 依据 [TRM r2p0 第 4.6 节](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18#page=80)和[仓库中的 Vela 探针](../../evaluation/npu/reports/npu_isa_u55_32.csv)。

| 能力 | Arm Ethos-U55 | TinyNPU v2 A+B 实现 |
|---|---|---|
| 编码与状态 | `cmd0` 一字，`cmd1` 追加一字，`NPU_SET_*` 更新持久配置 | 每次提交清零 D0～D15，SET24 一字、SET32 两字更新 D1～D15，LAUNCH 写 D0 并执行 |
| 输入、第二输入、输出 | `NPU_SET_IFM_*`、`IFM2_*`、`OFM_*`，区域基址与独立步长 | D1～D3 地址、D6～D8 尺寸，主路径为 NHWC4 和固定槽位，部分操作支持通道视图 |
| 权重、缩放与激活 | `WEIGHT_*`、`SCALE_*`、`ACTIVATION*` 分组配置 | D4/D5 指向权重与量化记录，D10 零点、D11 裁剪。RELU6、SILU、LUT 可独立执行 |
| 卷积与采样 | `NPU_OP_CONV`、`DEPTHWISE` 配合核、补边和上采样配置 | CONV3、PW、DENSE3、FC、DW、DW5。DW 和 DENSE3 可启用 F_WINDOW。另有 IM2COL3、UP2、BILINEAR2 |
| 池化和归约 | `NPU_OP_POOL` 等组合 | MAX5、MAXPOOL、AVGPOOL、GAP。SOFTMAX 有独立路径，含行模式 |
| 逐元素 | `NPU_OP_ELEMENTWISE` 配合广播等配置 | ADD、MUL、EW。EW 提供 ADD、SUB、MUL、MIN、MAX，支持右支 H/W/C 广播 |
| 重排和搬运 | 张量寻址及显式 DMA 启动与等待 | CONCAT、SLICE 处理通道。MOVE 属操作码 20 扩展，只搬运或填零对齐整字 |
| 分块和同步 | 输出块、共享缓冲边界、块依赖、DMA / kernel 等待 | 执行器内部选块、预取和重叠计算。LAUNCH 完成才继续译码。END 为末字 |

显式窗口的各轴步长和膨胀率为 1 或 2，四侧补边各 0～7 且小于有效核长。DENSE3 核各轴 ≤16 且 `Kh × Kw × Ci ≤ 2044`，DW 核各轴 ≤8、Ci=Co，有效高度超过 8 时输入宽 ≤114。[边界用例](../../evaluation/npu/reports/npu_p7_boundaries.csv)和[算子组合](../../docs/npu/v2/coverage_zh.md)分别记录编译器接受条件及限制。

样例中 U55 的 PW 16→32 有 2 次计算启动、72 条命令、98 个字。10 类 Softmax 有 27 次计算启动、339 条命令、519 个字。TinyNPU 分别可用一次 PW、SOFTMAX 启动。启动次数不能直接换算成性能。

**尚未实施的提案**包括通用分组卷积指令、任意张量步长、可编程 TILE、显式异步 DMA 和 WAIT、跨层事件依赖。早期拟议助记符不属于当前 ABI `0x544e0200`。

<a id="rtl"></a>

## 4. RTL 微架构

[取指器](../../rtl/npu/v2/frontend/op_dispatch.sv) 每块取至多 16 字，一次提交至多 16,384 字、1,024 次启动。[执行器](../../rtl/npu/v2/compute/tn_engine.sv) 对每条指令组织取数、点积、结果快照、后处理和写回。A+B 将 UP2、MAXPOOL、AVGPOOL 放在串行路由，专用窗口只处理 BILINEAR2。行引擎复用操作码 20，D15 选择行 Softmax、MOVE 或 DOT_S16。

<a id="sram"></a>

## 5. SRAM 预算与容量验证

初始逻辑预算为 27 KiB。现行主要数组包括 16 KiB 激活、8 KiB 权重、2 KiB 行缓存。按[物理容量检查](../../dv/npu/v2/compact_resources.py)计入全部 NPU 存储，`13 × 2304 + 102 × 8 + 4704 / 8 = 31,356 B`。距十进制上限还有 644 B。Ibex 的 SRAM、共享 8 MiB SDRAM 和外部模型工作区单列。[U55 共享缓冲](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18#page=112)的统计边界与此不同。

<a id="compiler"></a>

## 6. C Model、量化与编译工具链

- [编译器](../../docs/npu/v2/codegen_zh.md)和[ESP-DL 工具](../../tools/tinynpu/v2/espdl/README.md)负责图改写、整数参数打包与命令编码。实际路径按模型格式区分。
- [量化](../../docs/npu/v2/quant_exact_zh.md)按算子检查偏置、乘数、移位、舍入和饱和。框架参考误差与三端整数一致性分列。
- [C 模型](../../docs/npu/v2/c_model_zh.md)解码并执行命令、记录结果和 DMA 字数。参见 [MobileNetV2 逐步示例](../../docs/npu/v2/mobilenetv2_zh.md)。[周期模型](../../docs/npu/v2/performance_zh.md)用于设计估算。

<a id="versions"></a>

## 7. Git 分支与目录迁移

`feature/npu-v2` 使用 `rtl/npu/{v1,v2}`、`tools/tinynpu/{v1,v2}` 和 `docs/npu/{v1,v2}`。[v1 索引](../../docs/npu/v1/npu_index_zh.md)与 [v2 索引](../../docs/npu/v2/README.md)分开维护。[v2 构建清单](../../fpga/build.tcl)仍共享部分 v1 模块。v2 构建用 `-Npu -NpuVersion 2`，从 UART 启动，关闭 Flash XIP。

<a id="delivery"></a>

## 8. 开发阶段与验收

历史顺序为[首版与三端流程](../../docs/npu/v2/verification_zh.md)、[流水](../../docs/npu/v2/overlap_zh.md)、[紧凑缓存](../../docs/npu/v2/compact_zh.md)、ESP-DL [P0](../../docs/npu/v2/espdl_p0_zh.md) / [P1](../../docs/npu/v2/espdl_p1_zh.md) / [P2](../../docs/npu/v2/espdl_p2_zh.md)，再到 [A+B 全量核对](../../docs/npu/v2/espdl_ab_all_zh.md)。

每个硬件用例都要比对 C、BL4 RTL 仿真和 FPGA。DV 核对逐次启动和最终内存，板上回读指定结果，异常流核对错误状态、位置和 DMA。发布时分别报告整图、主机协同和暂缓项。待补证据包括现行位流的 P7 五网重测、独立验证集精度及未覆盖形状。
