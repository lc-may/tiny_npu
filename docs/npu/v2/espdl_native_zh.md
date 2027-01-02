# A+B 在 YOLO26n 上的计算覆盖

[55 份总表](espdl_ab_all_zh.md) · [调度策略](espdl_staged_zh.md) · [YOLO 语义检查](espdl_yolo_zh.md)

四份 YOLO26n 都能分段执行，每份 102 个卷积和 4 个矩阵乘均能下放。PC 仍需组装张量、处理宽位查表等节点。`bus.jpg` 的三尺度框与分类输出共 24 个张量，按实际板卡回读重放后与 C 路径一致。

## 计算覆盖与实板验证

| 每份模型的分工 | 512 | 640 |
|---|---:|---:|
| 图节点 | 309 | 308 |
| P2 计算优先调度已下放 | 186 | 170 |
| A+B `native` 下放 | 217 | 201 |
| A+B `native` 主机 | 92 | 107 |
| A+B `native-uart` 实板下放 | 57 | 46 |
| 实板段占全图显式卷积和矩阵乘 MAC | 10.25% | 9.24% |

- **`native`**　在 C 模型执行 75 个 INT8 卷积、21 个宽位普通卷积、6 个宽位 DW、4 个动态矩阵乘及 2 组 Softmax 和量化。主机展开窗口、重排矩阵、构造动态权重，并执行 21 个宽位 LUT 和其余[主机节点](../../../evaluation/npu/v2/reports/v2_ab_nodes.csv)。
- **`native-uart`**　限制 INT8 子图的串口流量。除动态矩阵乘和 Softmax 组合外，27 个宽位卷积中仅下放 P5 框回归末层 1×1 投影。宽位点积按输出通道对重复发送输入，全量传输代价很高。
- **实板数据**　[110 个包](../../../evaluation/npu/v2/reports/v2_ab_y26.csv)共 262 次发射、4,673,792 B 回读。按[逐模型周期](../../../evaluation/npu/v2/reports/v2_ab_models.csv)除以 54,000，512 和 640 分别约为 411 和 615 ms。只计 `native-uart` 实际执行的 NPU 段。另 15 份协同图的板测见[全库验证](espdl_ab_all_zh.md)。

## 实现与取舍

[ISA](isa_zh.md) · [生成器](../../../tools/tinynpu/v2/espdl/native.py) · [RTL](../../../rtl/npu/v2/compute/tn_softmax.sv) · [C 模型](../../../tools/tinynpu/v2/cmodel/tn2_model.c)

- **A**　二维 MOVE 按整字搬运，支持带符号步进。图内布局仍由主机参与，MOVE 另有独立测试。末轴 Softmax 接 QuantizeLinear 时，生成器要求行宽 4 至 400 且为 4 的倍数，INT8 输入指数为 −3，输出指数为 −8、−9 或 −11，量化零点为 0。指数表比例 4,069,486 由[全域误差搜索](../../../dv/npu/v2/native_table.py)选定。整数参考要求逐码一致，浮点量化边界允许差 1 码。
- **B**　两路有符号 INT16 点积，使用 48 位累加和偏置。W8A16 权重先做符号扩展。每包至多 224 行，K ≤ 4,095，还须满足输入槽容量。主机按输出通道对准备数据。
- **资源**　[整机布局布线](../../../evaluation/npu/v2/reports/v2_ab_resources.csv)比 P2 多 730 LUT、153 FF 和 2 DSP。NPU 存储上限含寄存器共 31,356 B。整机只余 18 个 CLS，54 MHz 最小建立裕量 +0.004 ns，需逐次检查新布局。双线性插值保留窗口缓存，最近邻 UP2 和局部池化改走共享逐点路径。部分旧用例读次数增加，不能沿用 P2 周期。

## 回归与复现

[新增功能 34 项](../../../evaluation/npu/v2/reports/v2_native.csv) · [兼容性 55 项](../../../evaluation/npu/v2/reports/v2_ab_compat.csv) · [异常 28 项](../../../evaluation/npu/v2/reports/v2_ab_invalid.csv) · [19 份协同图的 C 记录](../../../evaluation/npu/v2/reports/v2_ab_native_c.csv)

仅复核归档时运行 `python -B -m dv.npu.v2.native_gate`。重做下列测试时，先按[源文件准备](espdl_zh.md#复现)安装依赖，在 WSL 的新工作目录生成用例。兼容性测试还需 [P7 回归](../v1/npu_verification_zh.md)的 `work/p1/tn_model_p7` 和 `work/p1/p7_ew`。已生成以下测试包时可直接执行仿真。若缺少 P7 数据，先安装 [ONNX 工具依赖](../../../tools/tinynpu/requirements.txt)，依次运行 `bash dv/run_tn_model.sh`、`python -B -m tools.tinynpu.elementwise_selftest` 和 `python -B -m dv.p7_board --prepare --groups ew`。

```bash
python -B -m dv.npu.v2.native_table
python -B -m dv.npu.v2.native
python -B -m dv.npu.v2.native_regression
python -B -m dv.npu.v2.native_errors
for group in y11 y26 vision tdnn; do python -B -m dv.npu.v2.staged native "$group"; done
python -B -m dv.npu.v2.staged prepare y26 --native-board
bash dv/npu/v2/run.sh v2_native v2_ab_compat v2_ab_invalid v2_ab_y26
```

在 Windows PowerShell 中构建整机。按实际端口替换 COM27，每次复测使用新标签。以下操作下载到 FPGA 易失 SRAM，测试数据写入 SDRAM。

```powershell
.\sdk\fpga-build.ps1 -Npu -NpuVersion 2
foreach ($name in 'v2_native','v2_ab_compat','v2_ab_invalid','v2_ab_y26') {
    .\dv\npu\v2\regression.ps1 -Suite $name -ResumeAfterDV -Port COM27 -RunTag ab02
}
```

回到 WSL 执行 `python -B -m dv.npu.v2.staged verify y26 --native-board --tag ab02`，标签需与 PowerShell 一致。重建 YOLO26 专项归档时，先确认 `v2_ab_resources.csv` 对应本次位流，变更时由 `python -B -m dv.npu.v2.compact_resources` 的输出更新，再运行 `python -B -m dv.npu.v2.native_gate --write`。另做[全库复核](espdl_ab_all_zh.md#复核)时，整图和其他三组分段记录也须使用同一位流。
