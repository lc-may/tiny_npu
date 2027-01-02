# P2 的 COCO-320、W8A16 与 UART 启动

[ESP-DL 总览](espdl_zh.md) · [P2 逐模型板测](espdl_p2_board_zh.md) · [当前 A+B 结果](espdl_ab_all_zh.md)

P2 对应提交 `de8ff13`。在 [P0](espdl_p0_zh.md) 和 [P1](espdl_p1_zh.md) 基础上增加 YOLO11n COCO-320 的 P4、S3 两份整图。原 31 份整图的 54 MHz 实板总周期从[基线](espdl_board_zh.md)的 578,215,835 降至 445,635,954，累计减少 22.93%。33 份合计 590,752,183 周期，回读 1,215,560 B 与 C 模型一致。其余模型的后续进展见[分段验证](espdl_staged_zh.md)。

## YOLO11n 320 的动态权重与逐行 Softmax

[注意力编译器](../../../tools/tinynpu/v2/espdl/attention.py)只识别经过形状、指数、常量和拓扑检查的 PPQ 图。主机将 320×320 RGB 折叠为 160×160×12，再一次提交整图。

1. 将 10×10×256 的 QKV 拆成两头。每头 Q、K、V 宽度分别为 32、32、64。K 用置换矩阵和 PW 重排，V 用切片与树形拼接重排。
2. 动态 PW 从暂存槽读取 OC4 右矩阵，完成 `[100,32] × [32,100]`。用 LUT 缩放 89/64 并舍入到 INT8。
3. Q20 行 Softmax 减去行最大值、查表、求和、逐位除法，输出 Q0.7。再执行 `[100,100] × [100,64]`。中间矩阵留在设备侧。该模式与 [A+B 的 Q22 路径](espdl_native_zh.md)分别编码。

[两份整图](../../../evaluation/npu/v2/reports/v2_opt_320.csv)各发射 284 次。P4 的 [BL4 逐指令记录](../../../evaluation/npu/v2/reports/v2_opt_320_profile.csv)中，4 次动态 PW 和 2 次行 Softmax 合计约 0.72% 周期。DENSE3 占 40.33%，CONCAT 和 SLICE 占 19.24%。矩阵重排开销分散在静态 PW、切片与拼接中。

## W8A16 的适用范围

[compile_w8a16](../../../tools/tinynpu/v2/graph/w8a16.py) 把有界投影拆成 10 条 INT8 操作，展开高低字节与权重后合并结果。它与 A+B 原生宽位点积是两条独立路径。[37 项专项实测](../../../evaluation/npu/v2/reports/v2_opt_p2.csv)中有 6 个投影用例，包括 LT-DETRv2 权重配合合成输入。[扩展测试](../../../evaluation/npu/v2/reports/v2_opt_w16_extended.csv)仅在主机执行。完整 LT-DETRv2 仍需[主机协同](espdl_ltdetr_zh.md)。

## 去掉 v2 的 Flash XIP

v2 板级工程复位后等待 UART 启动，应用装入从 `0x20000000` 开始的片内 SRAM，断电后需重载。P2 [UART 位流](../../../evaluation/npu/v2/reports/v2_opt_p2_resources.csv)相对[保留 XIP 的对照](../../../evaluation/npu/v2/reports/v2_opt_p2_xip_resources.csv)少用 6 个引脚和 43 个寄存器，布局后 CLS 多用 12 个。P2 的 NPU 存储上限为 31,337 B。

## 复现与审计

仅核对归档时，在当前分支运行 `python -B -m dv.npu.v2.optimization_gate`。它检查 P0、P1 和 P2 各自的源码签名、C/DV/实板结果、位流和预期故障。

**给当前 A+B 生成整图输入包**　在 WSL 仓库根目录[准备固定源文件](espdl_zh.md#复现)，再执行以下命令。已有相同包时加 `--check` 在临时目录重编核对。六组为 `v2_opt_qsmall`、`v2_opt_q224`、`v2_opt_q416`、`v2_opt_qocr`、`v2_opt_qlarge` 和 `v2_opt_320`。生成后转到 [A+B 整图复核](espdl_ab_compare_zh.md#复核)。

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m dv.npu.v2.optimization --p2
```

**重做历史 P2 实验**　在 `de8ff13` 独立工作区执行上述准备和生成步骤，再运行下列专项和 BL4 仿真。不要将 P2 的归档更新命令用于 A+B 位流。

```bash
python -B -m tools.tinynpu.v2.isa.selftest
python -B -m dv.npu.v2.attention
python -B -m dv.npu.v2.w8a16
python -B -m dv.npu.v2.w8a16 --extended --report work/opt/w16_current.csv
python3 -B -m dv.npu.v2.suite bundle v2_opt_p2 v2_attention v2_opt_w16
bash dv/npu/v2/ibex_rf.sh
bash dv/npu/v2/uart/uart_boot.sh
TN_SIM_JOBS=2 TN_CASE_JOBS=2 bash dv/npu/v2/run.sh v2_opt_320 v2_opt_p2 \
  v2_opt_qsmall v2_opt_q224 v2_opt_q416 v2_opt_qocr v2_opt_qlarge
```

PowerShell 使用实际端口和新标签。下载至 FPGA 易失 SRAM，回归会更新该工作区的 `v2_opt_*` 记录。用同一次下载的位流生成资源报告。

```powershell
.\sdk\fpga-build.ps1 -Npu -NpuVersion 2
.\dv\npu\v2\regression.ps1 -Suite v2_opt_p2 -Port COM27 -RunTag p2test -ResumeAfterDV
.\dv\npu\v2\espdl_regression.ps1 -P2 -Port COM27 -RunTag p2test -ResumeAfterDV
```

最后在 WSL 下从本次构建和运行记录生成资源、任务语义和实板统计。基线与 P2 报表分开保存。

```bash
python3 -B -m dv.npu.v2.compact_resources > work/opt/p2_build.csv &&
  cp work/opt/p2_build.csv evaluation/npu/v2/reports/v2_opt_p2_resources.csv
python3 -B -m evaluation.npu.v2.espdl.compare --p2 --require-complete --check
python -B -m evaluation.npu.v2.espdl.semantics --p2 --board
python3 -B -m dv.npu.v2.optimization_gate --local
```

在保留工作目录时可用 `python3 -B -m evaluation.npu.v2.espdl.export --p2 converter` 导出独立转换工具。将末参数换为 `packages` 或 `verification` 分别导出 33 份模型包或验证记录。ZIP 及 SHA-256 校验文件位于 `work/espdl/release/`，权重与生成包不随源码提交。
