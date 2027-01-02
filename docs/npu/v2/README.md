# TinyNPU v2 文档

当前实现为 Tang Nano 20K **A+B**，命令流 ABI `0x544e0200`。Ibex 运行于 27 MHz，NPU 运行于 54 MHz。两者共享 8 MiB SDRAM。NPU 含 32 个 INT8 乘加通道和两路独立的 INT16 点积，计入全部寄存器后的片上存储上限为 [31,356 B](../../../evaluation/npu/v2/reports/v2_ab_resources.csv)。

**第一次运行**建议从 [MobileNetV2 的 62 次发射](mobilenetv2_zh.md)开始。用同一份图片生成模型包，运行 [C 示例](../../../tools/tinynpu/v2/cmodel/examples/mbv2_trace.c)，再把[逐步输出](../../../evaluation/npu/v2/reports/v2_mbv2_trace.csv)与 RTL 和板测记录对应起来。

## 当前实现

| 要解决的问题 | 入口 |
|---|---|
| 一次提交如何取指、计算、访存和写回 | [RTL 架构与片上存储](architecture_zh.md) |
| 如何编码、设置寄存器和定位错误码 | [命令流、22 个基础操作及扩展](isa_zh.md) |
| C 模型如何解码、执行和记录中间张量 | [接口与执行原理](c_model_zh.md) · [单图示例](mobilenetv2_zh.md) |
| 输出差一个量化码时查哪里 | [偏置、舍入、Q31 与残差](quant_exact_zh.md) |
| 如何转换和检查模型包 | [TFLite 转换](../../../tools/tinynpu/v2/tflite/README.md) · [ONNX 与 v1 包](codegen_zh.md) · [ESP-DL 命令行](../../../tools/tinynpu/v2/espdl/README.md) |
| ST 模型库中哪些模型能运行 | [逐模型核验与 CPU 分工](stm32_modelzoo_zh.md) · [115 条 TFLite 清单](stm32_tflite_zh.md) · [离线筛选](stm32_modelzoo.html) |
| 如何选人脸检测与身份特征网络 | [ST 与 ESP-DL 实测对照、候选框与人脸数计算器](face_compare.html) · [逐包数据](../../../evaluation/npu/v2/reports/v2_face_performance.csv) |
| 怎样把 ST 分段模型改为整图 NPU | [编译器优化与约束](../../../tools/tinynpu/v2/tflite/README.md) · [优化前的 5 个专项实验和 62 条改造建议](stm32_full_npu_zh.md) |
| 如何判断 C、DV 和实板是否通过 | [三端验收](verification_zh.md) · [报告与原始日志](../../../evaluation/npu/v2/reports/README.md) |

## ESP-DL 全库

[运行方式](espdl_zh.md) · [英文对比报告与复现步骤](espdl_comparison.md) · [55 份导出的分工和计时](espdl_ab_all_zh.md) · [离线交互表](espdl_ab_compare.html) · [公开指标来源](espdl_public_zh.md)

| 范围 | 当前结论 | 继续查看 |
|---|---|---|
| 33 份整图 | 17 份 P4 和 16 份 S3 导出。用同一 P4 文件对照 P4 和 S31 | [整图实测与主频换算](espdl_ab_compare_zh.md) |
| 19 份主机协同 | 主机为运行 Python 的 PC。串口调度实测 284 个 NPU 包，设备分段耗时不含主机和传输 | [调度与回放](espdl_staged_zh.md) · [A+B 和 YOLO26](espdl_native_zh.md) |
| 3 份暂缓 | DOAnet 需要浮点与流状态 | [整图限制](espdl_rtl_zh.md) |

专题分析包括 [YOLO](espdl_yolo_zh.md)、[LT-DETRv2](espdl_ltdetr_zh.md)、[音频与 OCR](espdl_audio_ocr_zh.md)、[进一步下放的面积评估](espdl_full_npu_area_zh.md)。54 MHz 为实板频率，320 MHz 仅按周期不变推算。固定样本一致性与数据集精度应分开判断。

## 历史结果与设计提案

- **算子优化**　[最初 31 份板测](espdl_board_zh.md) · [样本核验](espdl_samples_zh.md) · [P0 融合](espdl_p0_zh.md) · [P1 归约与预取](espdl_p1_zh.md) · [P2 动态矩阵与启动](espdl_p2_zh.md) · [P2 的 33 份板测](espdl_p2_board_zh.md)
- **硬件迭代**　[流水重叠](overlap_zh.md) · [紧凑缓存](compact_zh.md) · [阶段 A 面积试验](../../../evaluation/npu/v2/espdl_area/stage_a/README.md) · [64 MAC 原型](../../../evaluation/npu/v2/mac64/README.md)
- **U55-32 对照**　[ISA 与目标](../../../npu/md/README.md) · [算子覆盖](coverage_zh.md) · [周期模型](performance_zh.md) · [Deep 设计提案](../../../npu/md/deep/README.md) · [v1 资料](../v1/npu_index_zh.md)
