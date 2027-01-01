# TinyNPU v1 文档导航

本文档对应 v1 的实现和测试记录。新版设计与验收要求见 [TinyNPU v2 开发状态](../v2/README.md)。

硬件入口为 [`-Npu`](../../../sdk/fpga-build.ps1)，固定使用 P6 数据通路。ONNX 编译器、P7 C11 参考模型和 RTL 共用 TinyNPU v1 的 22 条指令及 64 字节描述符。

## 从任务选择文档

| 目标 | 入口 | 对应实现 |
| --- | --- | --- |
| 理解 CPU、总线、NPU 与 SDRAM 的连接 | [SoC 架构](../../architecture_zh.md) | [SoC 顶层](../../../rtl/soc_top.sv) · [FPGA 顶层](../../../rtl/fpga/fpga_top.sv) |
| 追踪一条指令的取数、计算和写回 | [硬件设计](npu_design_zh.md) | [指令前端](../../../rtl/npu/v1/op_dispatch.sv) · [执行器](../../../rtl/npu/v1/tn_engine.sv) · [DMA](../../../rtl/npu/v1/tn_mem_dma.sv) |
| 查描述符位域、寻址、窗口和量化限制 | [配置与 ABI](npu_config_zh.md) · [指令集](npu_isa_zh.md) | [SDK 头文件](../../../sdk/include/tiny_npu_ops.h) · [几何校验](../../../rtl/npu/v1/tn_geometry.sv) |
| 用 C11 计算预期输出和 DMA 字数 | [P7 C 模型](npu_c_model_zh.md) | [公开接口](../../../tools/tinynpu/v1/tn_model.h) · [实现](../../../tools/tinynpu/v1/tn_model.c) |
| 编译 ONNX、查参数或从 Python 调用 | [使用手册](../../../tools/tinynpu/v1/README.md) · [命令行参数](../../../tools/tinynpu/v1/README.md#命令行参数) · [Python 接口](../../../tools/tinynpu/v1/README.md#python-接口) | [命令行](../../../tools/tinynpu/v1/__main__.py) · [编译流程](../../../tools/tinynpu/v1/pipeline.py) |
| 理解 ONNX 到指令的映射、部署模型或启用 CPU 回退 | [编译器设计与部署](npu_toolchain_zh.md) · [混合执行](npu_hybrid_zh.md) | [指令编码](../../../tools/tinynpu/v1/encoding.py) · [混合运行时](../../../sdk/bsp/tiny_npu_hybrid.c) |
| 构建位流、加载固件和运行应用 | [使用指南](npu_usage_zh.md) · [SDK](../../../sdk/README.md) | [构建 Tcl](../../../fpga/build_npu.tcl) · [驱动](../../../sdk/bsp/tiny_npu.c) · [板测脚本](../../../sdk/yolo-board.ps1) |
| 跑回归、复核计数和实板结果 | [验证指南](npu_verification_zh.md) | [C 与 RTL 对照](../../../dv/run_tn_model.sh) · [硬件回归](../../../dv/run_p6.sh) · [软件回归](../../../dv/run_p7.sh) |
| 对照 Ethos-U55 | [ISA 映射](npu_isa_zh.md#7-arm-ethos-u55-指令对照) · [性能口径](npu_vs_u55_32_zh.md) · [公开模型](npu_u55_models_zh.md) | [模型应用](../../../sdk/app/u55_models/README.md) · [配对报告](../../../evaluation/npu/u55/p7_report.py) |
| 查看过去各阶段的改动与测量 | [P0–P7 简史](npu_history_zh.md) | [原始报告目录](../../../evaluation/npu/reports/README.md) |

## 最短验证路径

在仓库根目录执行 `bash dv/run_tn_model.sh` 可只用主机 C 编译器和 Python 3 验证整数模型。加上 `--rtl` 可逐张量核对 BL4 仿真。上板前用 `.\sdk\fpga-build.ps1 -Npu` 生成 `fpga/npu/impl/pnr/tangnano20k_npu.fs`。板测会覆盖 FPGA 配置 SRAM 和 SDRAM 测试缓冲，具体命令见[使用指南](npu_usage_zh.md)。
