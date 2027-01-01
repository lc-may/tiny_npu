# TinyNPU 评估结果与实验记录

当前入口见 [P6 硬件与 P7 编译器](../../../docs/npu/v1/npu_index_zh.md)、[整网汇总](npu_p7_summary.csv)、[历史对比](npu_p7_history.csv)和 [U55 分析](../../../docs/npu/v1/npu_vs_u55_32_zh.md)。

本目录保存 NPU 开发各阶段的 CSV、UART 原始记录、静态报告及交互式评估结果。记录对应当时指定的 RTL 构建变体、测试向量及测试流程。当前设计、ABI 和操作步骤见 [NPU 文档总览](../../../docs/npu/v1/npu_index_zh.md)。

| 文件前缀 | 内容 |
| --- | --- |
| `npu_board*`、`npu_mac_sim*`、`npu_rtl_profile*` | 早期基础 NPU 板测、MAC 仿真及执行分析记录 |
| `npu_step*`、`npu_dw_pw*`、`owlet_*` | 迭代优化实验、DW/PW 利用率及结构预算 |
| `cnn_*`、`npu_mbv2*`、`npu_resnet8*` | 固定模型与算子测试、Vela 对照、逐层与调度数据 |
| `npu_p1_*`、`npu_p2_*` | P1/P2 各阶段仿真、资源和板测结果 |
| [P1 访存 RTL 对照](npu_p1_memory_rtl.csv)、[指令板测](npu_p1_memory_board.csv) | [P1.1～P1.4](../../../docs/npu/v1/npu_history_zh.md) 的 47 组指令、[取指压力测试](npu_p1_memory_fetch.txt)和[板测日志](npu_p1_memory_uart.txt) |
| [P1 公开网络板测](npu_p1_memory_public_board.csv)、[串口日志](npu_p1_memory_public_uart.txt) | 同一组输入的两轮 P1 板测、P0 实板基线及 P1 流式 RTL 周期 |
| [P2 指令回归](npu_p2_window_board.csv)、[串口日志](npu_p2_window_uart.txt) | [P2.1～P2.4](../../../docs/npu/v1/npu_history_zh.md) 的 67 组实板测试，附 [ONNX 三算子串联日志](npu_p2_window_onnx_uart.txt) |
| [P6 卷积窗口与融合](../../../docs/npu/v1/npu_history_zh.md) | [整机资源](npu_p6_resources.csv)、[48 组窗口与 Vela 对照](npu_p6_windows.csv)、[U55 融合命令流](npu_p6_fusion.csv)、[实测明细](npu_p6_board.csv)、[P5/P6 对照](npu_p6_board_pairs.csv)、[串口日志](npu_p6_board_uart.txt) |
| [P7 纯软件优化](../../../docs/npu/v1/npu_history_zh.md) | [整网与 U55-32](npu_p7_summary.csv)、[历史](npu_p7_history.csv)、[实板配对](npu_p7_pairs.csv)、[全部运行](npu_p7_board.csv)、[串口日志](npu_p7_board_uart.txt)、[输入打包](npu_p7_pack.csv)、[窗口](npu_p7_windows.csv)、[边界](npu_p7_boundaries.csv)、[组合图](npu_p7_graphs.csv) |
| [P4 普通 3×3 卷积](../../../docs/npu/v1/npu_history_zh.md) | [ResNet8 逐层周期](npu_p4_dense_resnet8.csv)、[视觉网络板测](npu_p4_dense_public_board.csv)、[视觉网络串口日志](npu_p4_dense_public_uart.txt) |
| [P4 指令回归](npu_p4_dense_board.csv) | [103 组实板记录](npu_p4_dense_board_uart.txt)、[算子与 KWS 板测对照](npu_p4_dense_compare.csv)、[RTL 明细](npu_p4_dense_rtl.csv)、[算子与 KWS 串口日志](npu_p4_dense_uart.txt) |
| [P3 五算子优化](../../../docs/npu/v1/npu_history_zh.md) | [实测对照](npu_p3_stream_compare.csv)、[RTL 与 LiteRT](npu_p3_stream_rtl.csv)、[算子及 KWS 日志](npu_p3_stream_uart.txt)、[视觉模型仿真](npu_p3_stream_vision_rtl.csv) |
| [P3 指令回归](npu_p3_stream_board.csv) | [回归串口日志](npu_p3_stream_board_uart.txt)、[ONNX 串联板测](npu_p3_stream_onnx_uart.txt)，复核入口见 [p3_compare.py](../../../dv/p3_compare.py) |
| [P2 单算子板测](npu_p2_window_probes.csv)、[RTL](npu_p2_window_rtl.csv)、[串口日志](npu_p2_window_probes_uart.txt) | 两种池化和 2 倍双线性放大与 P1 的同输入对照，含 Vela High End 估算周期 |
| [P0 RTL 对照](npu_p0_compare.csv)、[板测](npu_p0_board.csv)、[视觉模型](npu_p0_public_board.csv) | [P0 优化](../../../docs/npu/v1/npu_history_zh.md)的 42 组测试与四个网络用时，附[算子日志](npu_p0_uart.txt)和[模型日志](npu_p0_public_uart.txt) |
| [npu_c_model.csv](npu_c_model.csv)、[UART 日志](npu_c_model_uart.txt) | [C11 参考模型](../../../docs/npu/v1/npu_c_model_zh.md)、RTL 和 P2 full_pipe 实板的 34 组输出及计数对比 |
| `npu_hybrid_fpga_*` | TNHY 混合 Runtime 实体 FPGA 回归、各模式 UART 与 CPU/NPU 时间统计 |
| `npu_u55_public_*`、`npu_u55_kws_*` | 固定公开模型 U55 Vela 编译、TinyNPU 转换、参考数值与 FPGA 实测记录 |
| [P2 视觉模型实测](npu_p2_window_public_board.csv)、[串口日志](npu_p2_window_public_uart.txt) | 四个公开视觉网络的两次板测、RTL 周期、局部池化与双线性指令数，用[验证脚本](../../../dv/p2_compare.py)核对 |
| [P3 视觉模型板测](npu_p3_stream_public_board.csv)、[串口日志](npu_p3_stream_public_uart.txt) | 四个视觉模型各跑两次。记录逐次周期、输出 CRC、DMA 字数及优化指令数，使用与单算子和 KWS 相同的位流和固件 |
| [ResNet8 逐层周期](npu_u55_32_resnet8_layers.csv) | P3 流式 RTL 和 Vela High End 逐层对照，含普通 3×3 卷积的窗口准备周期和输入读请求。当时的[复现步骤](https://github.com/lc-may/tiny_npu/blob/599735b004140c9f7c2433ebb811dc8a06c64340/docs/npu/v1/npu_vs_u55_32_zh.md#7-复现对比)随旧代码归档 |
| [TinyNPU 与 U55-32 指令对照](npu_isa_u55_32.csv) | [当前 22 个操作码的对应关系](../../../docs/npu/v1/npu_isa_zh.md#7-arm-ethos-u55-指令对照)，该 CSV 为新增 EW 前的归档，含 27 组 Vela 5.3.0 编译样例的计算启动序列、命令条数和字数 |
| [五模型效率](npu_u55_32_efficiency.csv)、[20 组单算子](npu_u55_32_probes.csv)、[P3 流式 RTL](npu_p3_stream_rtl.csv)、[单算子与 KWS 串口日志](npu_p3_stream_uart.txt) | 记录 P3 的四个视觉网络、混合 KWS 和 20 组算子。[统计脚本](../u55/compare_u55_32.py)使用归档数据。现行[回放脚本](../u55/replay_u55_32.py)使用统一的 NPU 硬件，最新整网比较见[性能文档](../../../docs/npu/v1/npu_vs_u55_32_zh.md) |
| `yolo_*` | 检测仿真与实物照片的历史评估 |

常用记录入口包括 [P2 FPGA 资源及位流 SHA-256](npu_p2_fpga.csv)、[P2 板测明细](npu_p2_board.csv)、[P2 full_pipe RTL 回归](npu_p2_full_pipe_rtl.csv)、[P2 full_pipe 串口记录](npu_p2_full_pipe_p2_final_uart.txt) 和 [20 个固定规格对照](npu_p2_probes.csv)。

2026-12-29 的 CPU/NPU 混合执行板测包含混合、CPU-only、TNHY 纯 NPU 和原纯 NPU 四种路径。24 次输出均匹配 C 参考。[板测明细](npu_hybrid_fpga_board.csv) · [耗时汇总](npu_hybrid_fpga_summary.csv) · [混合 Runtime 说明](../../../docs/npu/v1/npu_hybrid_zh.md)。

公开 U55 模型移植实验独立重新编译五个固定 TFLite 模型，均生成一个 Ethos-U55-32 子图。四个视觉模型和 KWS 两种部署路径共 44 次 TinyNPU 实体 FPGA 推理，输出 12,360 B 与整数参考逐字节一致。[Vela 编译明细](npu_u55_public_vela_summary.csv) · [板测明细](npu_u55_public_board.csv) · [耗时及误差汇总](npu_u55_public_summary.csv) · [概率码输出](npu_u55_public_outputs.csv) · [复现说明](../../../docs/npu/v1/npu_u55_models_zh.md)。

交互页面保留各次评估的测试条件。[CNN 对照](cnn_u55.html)、[指令表探索器](npu_explorer.html)、[DW/PW 性能记录](npu_dw_pw.html)、[早期三步优化](npu_steps.html)、[行人检测实物结果](yolo_ped.html)。

报告脚本从本目录读取 CSV 并将生成结果写入本目录。入口见 [U55 审计](../u55/audit.py)、[P2 报告](../u55/p2_report.py)、[P2 回放](../u55/p2_pipe_replay.py)、[指令表生成](../operators/program.py) 和 [DW/PW 报告](../rtl_trace/dw_pw_report.py)。
