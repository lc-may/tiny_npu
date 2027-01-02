# TinyNPU v2 C 模型

- [执行原理与接口](../../../../docs/npu/v2/c_model_zh.md)讲解 [`tn2_decode` 和 `tn2_model_run`](tn2_model.h) 如何把命令流映射到 8 MiB SDRAM、逐次回调和 DMA 计数。
- [MobileNetV2 教程](../../../../docs/npu/v2/mobilenetv2_zh.md)提供编译命令、模型包生成和手算示例。[`mbv2_trace.c`](examples/mbv2_trace.c) 逐字节核对 62 个中间输出，并打印[逐步记录](../../../../evaluation/npu/v2/reports/v2_mbv2_trace.csv)。
- 集成时同时编译 [v2 命令执行器](tn2_model.c)和[共享整数核](../../v1/tn_model.c)。[RTL 测试台](../../../../dv/npu/v2/tb_stream.cpp)使用相同入口，另行测量周期。
