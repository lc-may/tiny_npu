# TinyNPU v2 回归数据

[板测分析与复现命令](../../../../docs/npu/v2/overlap_zh.md) · [算子覆盖](../../../../docs/npu/v2/coverage_zh.md) · [首版记录](../../../../docs/npu/v2/verification_zh.md)

| 前缀 | 数据 |
|---|---|
| [v2_slim_resources.csv](v2_slim_resources.csv) | [紧凑版](../../../../docs/npu/v2/compact_zh.md)资源核算、时序和位流 SHA-256 |
| [v2_slim_gate.txt](v2_slim_gate.txt)、[v2_slim_summary.csv](v2_slim_summary.csv) | 同一位流的 11 套三端回归，506 个用例、546 次实板执行和模型周期 |
| [v2_slim_equivalence.csv](v2_slim_equivalence.csv)、[v2_slim_layers.csv](v2_slim_layers.csv) | 历史输入及输出核对、DMA 读量变化、逐条 LAUNCH 平均仿真周期 |
| `v2_ring`、`v2_q31`、`v2_exact`、`v2_add16` | 缓存边界、舍入对照、六份精确量化输入及 786,432 对独立 ADD 的三端结果 |
| [v2_slim_dv.csv](v2_slim_dv.csv)、[模型均值](v2_slim_dv_models.csv) | C 与 BL4 仿真逐例统计、模型与 RGB、DW、DW5 分组周期 |
| [v2_slim_dv_groups.csv](v2_slim_dv_groups.csv) | 原图五网 175 个语义组与 U55-32 Deep 估算、阶段 B 仿真的逐组差值 |
| [v2_quant_exact.csv](v2_quant_exact.csv) | C 模型、NumPy 和 LiteRT 数值核对，含 ADD 全输入验证 |
| `v2_full`、`v2_benchmark`、`v2_fpga` | 原始 v2.0 命令流与 v1 执行器 |
| `v2_overlap_*`、`v2_yolo` | 阶段 A，快照与提前发射 |
| `v2_pipe_*` | 阶段 B，重叠写回和残差计算 |
| [v2_pipe_coverage.json](v2_pipe_coverage.json) | 55 个受限映射、测试包、算子与模型覆盖清点 |
| `v2_extensions`、`v2_math` | 阶段 B，量化、静态形状和组合算子 |
| `v2_pruned` | VWW 等价图，单列验证裁剪前后输出 |
| `v2_yolo_all` | ped035 留出集，检测头与主机解码结果 |
| `v2_yolo_all_litert`、`v2_yolo_all_vela`、`v2_yolo_all_layers` | 同权重 TFLite 数值比较、编译周期估算和 55 组 DV 对照 |
| `v2_rounding_study` | Lite0 和 ResNet8 的主机舍入诊断，未上板 |
| `v2_avgpool` | 全部有序 INT8 输入对、ResNet8 池化层及单改池化的整网三端测试 |

同一前缀的 CSV 主表每次上板一行。重复上板会复用同一输入的 DV 结果。统计 DV 均值要按 case 去重。输入摘要包含命令、参数、偏移、模型输入、输出金标和用例定义。正常完成状态为 2，异常用例核对预期错误码和已经退休的命令数。计数器单位为 NPU 时钟周期，读写量单位为 32 位字。

- `_dv.txt`、`_simulated.json`、`_uart.txt` 分别保留仿真日志、源码与逐例摘要、实板串口记录。
- `_profile.csv` 是仿真启动边界采样。索引 −1 记录末尾等待或错误退出。计数器的语义见[测试台](../../../../dv/npu/v2/tb_stream.cpp)。
- `_layers.csv` 与[语义分组表](../design/deep_groups.csv)使用相同边界。逐组数据为 DV 周期，未采集 Arm 芯片逐层计数器。
- `_summary.csv` 对照 P7 和 Vela。`_delta.csv` 对照流水改造前的 v2.0，负值表示周期缩短。
- `_fpga.csv` 保留布局布线后的资源、时序与完整 .fs 标识。`_detections.csv` 从实板原始检测头恢复预测框并核对留出集。

在项目根目录运行 `python3 -B -m dv.npu.v2.gate --archive-only` 可按阶段 B 的固定源码摘要复核[当时的实板结果](v2_pipe_gate.txt)。当前版本的仿真回放检查用 `python3 -B -m dv.npu.v2.compact_dv`，需要本地测试包与仿真结果。完成三端回归后使用 `python3 -B -m dv.npu.v2.compact_gate --current-build --require-local` 检查当前源码、输入包、板测和时序。
