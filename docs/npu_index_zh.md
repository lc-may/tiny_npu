# TinyNPU 文档总览

本文档集合以当前工作区的 RTL、SDK、构建脚本和仿真入口为依据。目标平台为 Tang Nano 20K，使用 Ibex RV32IMC、8 MiB SDRAM，以及可选的 TinyNPU 加速器。`-P2 p1` 在 `-P2 p0` 的基础上加入 P1.1～P1.4 访存优化，`-P2 p2` 进一步加入池化行缓存和原生双线性放大，`-P2 p3` 加速查表、全局平均池化、裁剪、通道拼接和最近邻放大。`-P2 p4` 将路由输入缓存改作普通 3×3 卷积行缓存，保留 GAP 和最近邻加速。`-P2 p5` 新增五种二元运算、按轴广播和通道视图。`-P2 p6` 支持矩形卷积、分轴步长与膨胀率，以及残差、裁剪和 SiLU 的组合。CPU 为 27 MHz，NPU 与 SDRAM 控制器为 54 MHz。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [设计说明](npu_design_zh.md) | SoC 集成、跨时钟域、指令前端、DMA、运算阵列、缓存、后处理和各算子实现 |
| [配置与 ABI](npu_config_zh.md) | FPGA 变体和宏、寄存器、64 字节描述符、张量与参数布局、量化参数及限制 |
| [TinyNPU v1 指令集](npu_isa_zh.md) | 22 个操作码与 C 模型、测试向量的对照，指令编码、定点运算和融合残差示例 |
| [C11 参考模型](npu_c_model_zh.md) | 主机独立调用、22 个操作码、逐层结果、DMA 计数和实板验证流程 |
| [使用指南](npu_usage_zh.md) | 构建工具、SDK API、模型准备、模拟运行、空间分块和板级下载 |
| [验证指南](npu_verification_zh.md) | 测试入口、当前代码的验证结果、FPGA 静态时序与历史实测证据 |
| [P0 数据复用与 DMA 优化](npu_p0_zh.md) | `-P2 p0` 的宏、分块和写队列、42 组回归及四个视觉网络的同样本板测 |
| [P1.1～P1.4 访存优化](npu_p1_memory_zh.md) | 原生 BL4、请求合并、双缓冲、DMA 调度、布局布线及 47 组实板回归 |
| [P2.1～P2.4 窗口优化](npu_p2_window_zh.md) | 行缓存、2×2 均值池化、3×3 最大池化、原生双线性放大及 67 组板测 |
| [P3 五算子优化](npu_p3_stream_zh.md) | Hard Swish、GAP、ReLU6、CONCAT、最近邻放大，附 C/RTL 校验与复现命令 |
| [P4 普通 3×3 卷积优化](npu_p4_dense_zh.md) | 短行复用、长行请求合并、宽卷积权重预取及 ResNet8 逐层分析 |
| [P5 逐元素运算、广播和通道视图](npu_p5_ew_zh.md) | 量化器共享、按轴广播、拼接与切片消除、P4 对照、FPGA 资源和实板结果 |
| [P6 卷积窗口与算子融合](npu_p6_windows_zh.md) | 48 组 U55-32 窗口对照、融合顺序、整机资源、实板性能及 KWS 全 NPU 执行 |
| [P7 纯软件优化和 FPGA 实测](npu_p7_software_zh.md) | 沿用 P6 位流，自动广播、视图与残差调度、KWS 打包、历史和 U55 对照 |
| [模型工具链](npu_toolchain_zh.md) | PyTorch/ONNX 导出、PTQ、AOT 编译、整数/RTL 对比、部署计划及实现路线 |
| [CPU/NPU 混合执行](npu_hybrid_zh.md) | 算子路由、共享内存分配、TNHY 计划、定点 CPU 内核及 Ibex Runtime |
| [公开 U55 模型移植](npu_u55_models_zh.md) · [SDK 应用操作](../sdk/app/u55_models/README.md) | 公开量化 TFLite 模型、Vela 兼容性核验、静态转换、SDK 应用及 FPGA 实测 |
| [TinyNPU P3 与 Arm Ethos-U55-32 对比](npu_vs_u55_32_zh.md) | 硬件与模型覆盖、四个视觉网络和 KWS 混合执行的 P3 板测、20 组单算子实测、两套系统的 Vela 估算 |
| [SoC 地址映射](memory_map.md) | CPU 可见的存储和外设地址 |
| [通用 SoC/XIP 手册](architecture_zh.md) | 基础 SoC、启动和 FreeRTOS 软件架构，范围为 XIP 构建 |

## 主要源码入口

| 层次 | 源码 |
| --- | --- |
| FPGA 顶层及 SoC 集成 | [fpga_top.sv](../rtl/fpga/fpga_top.sv)、[soc_top.sv](../rtl/soc_top.sv)、[soc_pkg.sv](../rtl/soc_pkg.sv) |
| RTL 加速器 | [rtl/npu](../rtl/npu)、[APB/DMA 顶层](../rtl/npu/apb_tiny_npu.sv)、[指令调度](../rtl/npu/op_dispatch.sv)、[执行器](../rtl/npu/tn_engine.sv) |
| ABI 与驱动 | [tiny_npu_ops.h](../sdk/include/tiny_npu_ops.h)、[tiny_npu.h](../sdk/include/tiny_npu.h)、[驱动](../sdk/bsp/tiny_npu.c)、[空间分块](../sdk/bsp/tiny_npu_tile.c) |
| FPGA 与固件构建 | [fpga-build.ps1](../sdk/fpga-build.ps1)、[P0 Tcl](../fpga/build_p2_p0.tcl)、[SDK Makefile](../sdk/Makefile) |
| 验证与模型准备 | [run_npu.sh](../dv/run_npu.sh)、[tb_npu.cpp](../dv/tb_npu.cpp)、[evaluation/npu](../evaluation/npu)、[yolo-board.ps1](../sdk/yolo-board.ps1) |

## 版本与评估数据

基础 NPU、YOLO、P1 及 P2 仍可按独立构建配置生成。实际可用操作码、缓存容量和融合规则取决于位流对应的编译宏，因此使用文档前需要确认选择的配置。[FPGA 配置](npu_config_zh.md)列出了具体功能差异。

各阶段的原始 CSV、UART 日志、模型对照和生成的实验报告保存在 [evaluation/npu/reports](../evaluation/npu/reports/README.md)。其中的周期、资源和准确性数据对应记录内的变体与测试条件。查阅当前实现和模型工具链请使用本页列出的 NPU 文档。

修改 RTL、SDK ABI 或构建配置时，应同步核对设计说明、配置说明和使用指南相关章节，更新验证结果时使用相应测试的实际输出。
