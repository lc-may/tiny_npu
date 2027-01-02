# ESP-DL 分段执行与实板验证

[模型总览](espdl_zh.md) · [转换和推理示例](../../../tools/tinynpu/v2/espdl/README.md) · [A+B 逐模型结果](espdl_ab_all_zh.md)

`espdl` 优先编译整图。传入 `--staged` 后，整图无法映射时才尝试主机协同。PC 运行 Python 图、准备权重和中间张量，Ibex 负责提交指令。模型带浮点或未支持的图节点时仍可能被拒绝。

## 如何选择调度

| CLI 参数 | 适用场景 | 如何分工 |
|---|---|---|
| `native` | A+B 上评估能下放多少计算 | 采用连续 INT8 子图、空间切块、动态矩阵乘，并使用两路宽位点积、逐行 Softmax 与量化 |
| `native-uart` | 复现 A+B 实板子集 | 在 `uart` 基础上保留动态矩阵乘、适配的 Softmax 与量化、有限宽位投影。代码名 `native_uart` |
| `compute` | 与 P2 计算优先路径对照 | 优先最长可编译子图，另处理切块、动态矩阵乘等 |
| `wide` | 复核 P2 的宽位分解 | 额外将适配的宽位稠密乘加分成 INT8 部分积，主机重构 |
| `uart` | 复核 P2 串口分工 | 限制连续 INT8 子图流量，另运行 TDNN 一维切块、OCR 数位拆分等适配路径 |

[分段器](../../../tools/tinynpu/v2/espdl/segments.py)从 S8 Conv 或 Gemm 开始，最多检查连续 32 个节点。候选段只允许一个外部激活输入和一个仍被后续使用的输出，避免切断残差支路。两种串口策略按指令、参数、输入和输出字节数分配默认 512 KiB 预算，在不重叠的候选段中最大化 Conv/Gemm 的 MAC。预算只约束这批候选段，后加的独立路径另计。宽位投影可能多次发送同一展开窗口，完整 `native` 包很大。

## 验收范围

[全库记录](../../../evaluation/npu/v2/reports/v2_ab_all_models.csv)中 19 份协同图共 5,807 个节点。乘加覆盖率只统计显式 Conv、Gemm、MatMul 的逻辑 MAC，未包含自定义 Attention 内部点积、重排、查表和通信。

- **计算优先**　`native` 在 C 模型下放 [3,040 个节点](../../../evaluation/npu/v2/reports/v2_ab_native_nodes.csv)，覆盖上述 MAC 的 100%。主机仍执行 2,767 个节点和分段调度。
- **串口实测**　`native-uart` 下放 439 个节点，覆盖 5.34% 的 MAC。[284 个包](../../../evaluation/npu/v2/reports/v2_ab_uart_map.csv)逐包比对 C 模型、BL4 仿真和板上状态、DMA 计数及全部 13,315,636 B 回读。主机从原始样本重算各段入口，核对指令、参数和输入后注入实测输出，再核对后续各段和最终张量。周期只包含板上 NPU 段。

## 复现

[准备源文件](espdl_zh.md#复现)后，按[全库复核](espdl_ab_all_zh.md#复核)复测四组 A+B 分段。只评估计算优先调度时，执行 `python -B -m evaluation.npu.v2.espdl.ab_scan --check`，无需保存全套展开包。

P2 的 [96 个程序包](../../../evaluation/npu/v2/reports/v2_stage_models.csv)属于旧的 `uart` 调度，共回读 3,821,492 B。[逐节点分工](../../../evaluation/npu/v2/reports/v2_stage_nodes.csv)保留了 `compute`、`wide` 和 `uart` 三种方案。可用 `python -B -m dv.npu.v2.staged_gate` 复查归档。

## 实时串口推理

[实时执行器](../../../tools/tinynpu/v2/espdl/live.py)交替执行主机和 FPGA 算子，每段先校验 CRC 与状态，读取实际输出后再生成下一段。先在 WSL 运行 `python -B -m dv.npu.v2.staged packages` 生成含 TDNN 的默认 `compute` 包。Windows Python 需有 NumPy 和 pyserial。准备匹配的位流和 `sdk/out/tn2test.frame`，按实际端口替换 COM27。命令会重新加载 FPGA 易失 SRAM，输出需用新路径。

```powershell
python -B -m tools.tinynpu.v2.espdl.live work/espdl/staged/p4_sv_tdnn_tiny_3s --port COM27 --check --out work/tdnn-live.npz
```

默认使用包内样本，`--input` 可传原图形状和类型的量化 `.npy`。[TDNN 3 秒实时记录](../../../evaluation/npu/v2/reports/v2_stage_live_tdnn.txt)为 P2 的额外实验，5 个程序组共 7,009,626 个 NPU 周期，未计入上面的 96 或 284 个包。
