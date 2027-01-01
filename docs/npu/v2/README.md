# TinyNPU v2 开发与验证

- [32 与 64 MAC、激活 SRAM 扩容对比](../../../evaluation/npu/v2/mac64/README.md)覆盖 17 份 P4 模型。两组原型完成 C 与 RTL 对照，尚未上板。另有[基于 32 MAC 实板周期的主频换算表](../../../evaluation/npu/v2/tinynpu-v2-frequency.html)。

- ESP-DL 的 [P0 算子融合](espdl_p0_zh.md)、[P1 归约与预取](espdl_p1_zh.md)、[P2 动态矩阵、逐行 Softmax 与 UART 启动](espdl_p2_zh.md)均有独立实板报告。P2 完成 33 份整网三端验证，NPU 存储上限 31,337 B。v2 现为 UART 加载至 SRAM，构建时使用 `-Npu -NpuVersion 2`。

- [ESP-DL 转换、模型验证与公开数据对照](espdl_zh.md)覆盖 55 份模型文件，附[单文件转换命令](../../../tools/tinynpu/v2/espdl/README.md)及[受阻模型分析](espdl_rtl_zh.md)。

`feature/npu-v2` 的[紧凑版计算引擎](compact_zh.md)将 NPU 的物理存储上限降至 **31,326 B**，通过 54 MHz 布局布线和 [506 个 C、BL4 DV、FPGA 用例](../../../evaluation/npu/v2/reports/v2_slim_gate.txt)，含重复测量共 546 次实板执行。[五网和 ped035 的实板周期](../../../evaluation/npu/v2/reports/v2_slim_summary.csv)均低于 Vela 5.3.0 对 U55-32 Deep 和 High End 的整网估算。三端一致性、跨框架数值和整网周期分别验收。

- [量化硬件和编译验证](quant_exact_zh.md)说明逐通道 Q31、残差 Q16、平均池化与 LiteRT 的对照边界。
- [紧凑缓存的模型周期](../../../evaluation/npu/v2/reports/v2_slim_dv_models.csv)给出 RGB、DW、DW5 和全图仿真结果。

- [计算流水与 FPGA 实测](overlap_zh.md)列出两阶段周期、资源和复现步骤，含五个公开分类模型及 34 张 ped035 行人检测留出图的 Deep 和 High End 对照。
- [三端验收记录](../../../evaluation/npu/v2/reports/v2_pipe_gate.txt)覆盖 511 次实板执行，包含重复和预期异常。
- [U55 功能覆盖](coverage_zh.md)列出 Vela 表中 55 个名称的受限数学映射、量化规则和框架差异。
- [开发计划与 Arm Ethos-U55-32 ISA 对照](../../../npu/md/README.md)给出分阶段设计和验收条件。
- [面向 U55-32 Deep 的逐层周期设计](../../../npu/md/deep/README.md)给出五模型的实测瓶颈、分块指令、物理存储和流水验证目标。v2.1 仍为提案。
- [v2.0 ISA](isa_zh.md)说明已经上板的命令格式、寄存器、示例与异常语义。
- [v2.0 编译与模型包](codegen_zh.md)说明静态 ONNX 编译、v1 包转换、反汇编与清单核对。
- [流水优化前的三端基线](verification_zh.md)保留首版命令流的 247 例记录、资源占用和测试命令。
- [架构预测](performance_zh.md)给出五个模型、178 层和 70 个配置场景的估计。27 KiB 的数据通路还需实现和实测。
- [v1 文档导航](../v1/npu_index_zh.md)列出 P6 RTL、P7 编译器、C Model 和构建入口。
- [v1 验证指南](../v1/npu_verification_zh.md)和[历史报告](../../../evaluation/npu/reports/README.md)提供迁移前的对照依据。历史板测数据仅适用于记录中列出的版本。

## 每个用例的通过条件

同一个用例的命令流、权重、量化参数与输入必须一致。每次回归记录用例标识、代码版本、输入与模型包校验值、RTL 配置和 FPGA 位流标识。

| 环节 | 核对内容 |
| --- | --- |
| C Model | 记录整数参考输出、可见的中间张量、完成状态和预期错误 |
| DV | 在 RTL 仿真中逐项核对状态和可观测输出，记录 DMA 传输量与周期，并注明存储器模型 |
| FPGA | 在 Tang Nano 20K 实板执行同一用例，核对状态和可读回输出，保留串口日志与实测周期 |

三项均通过才可标记用例通过。缺少任一结果时标记为待验证。异常用例在 C 与 DV 中检查整个内存镜像，在板上检查错误码、位置、读写计数及已完成操作的指定输出。周期预测、DV 周期、实板周期与 [U55-32 Vela 估算](../../../npu/md/README.md#performance)分别记录。

## 版本与下一阶段

| 工作 | 进度 | 尚需完成 |
| --- | --- | --- |
| V2-P0 | `rtl/npu/{v1,v2}`、`tools/tinynpu/{v1,v2}`、`docs/npu/{v1,v2}` 已分开，v1 基础回归 104 组通过 | 共享脚本和历史归档保持原路径，后续继续隔离独立入口 |
| V2-P1 | v1 的读写计数已复核，v2 候选预算和逐层预测可复现 | 用 RTL 验证每个周期的 bank 冲突、写回反压和双缓冲 |
| V2-P2～P5 | 已接通增量配置、22 类操作、整数模型、ONNX 编译入口、SDK 和 FPGA | 统一字段生成、独立算子参考、ONNX/TFLite 共用 IR、通用张量寻址、分组与分块执行 |
| V2-P6～P7 | 已完成组间流水、残差重叠、紧凑缓存、RGB 双乘、DW 行预取和量化扩展 | 继续减少长 K 权重重读和跨距 DW 等待，扩大独立验证集 |

32,000 B 上限覆盖命令、队列、计算引擎和全部 NPU 寄存器。构建时自动检查综合报告、时钟约束及布局布线结果。
