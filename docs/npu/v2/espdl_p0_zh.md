# P0 激活融合与张量视图

[ESP-DL 总览](espdl_zh.md) · [P1](espdl_p1_zh.md) · [当前 A+B 周期](espdl_ab_compare_zh.md)

P0 对应提交 `f64f2d8`，基线为 `914cbef`。以下数字只比较这两个版本。31 个包的输入和最终输出摘要一致，[C 模型](../../../evaluation/npu/v2/reports/v2_opt_p0_c.csv)的 LAUNCH 总数从 4,673 降至 4,266，数据读写量减少 13.25%，未计命令流。

## 数据路径与边界

| 改写 | 为什么省周期 | 保留的边界 |
|---|---|---|
| [PReLU](../../../tools/tinynpu/v2/espdl/prelu.py) | 用 1×1 DW 共用量化乘法器，按 MAC 符号选择正、负分支系数。154 层各一次发射 | 两支无法共用移位时保留分解。前驱卷积的 INT8 舍入与饱和仍独立 |
| [通道视图](../../../tools/tinynpu/v2/espdl/views.py) | PW 直接读取母张量，14 份 ESPDet 省去 32 个 CONCAT 和 58 个 SLICE | 需检查通道对齐、母张量生命周期和输出头 |
| [激活查表](../../../tools/tinynpu/v2/espdl/activation.py) | 单消费者 PW/DW 在 POST 舍入和裁剪后查 256 B 表，省去中间写回及重读 | P0 仅匹配相邻消费者，查表复用行缓存，描述符约束见 [ISA](isa_zh.md) |

## 实板与 DV

[5 份三端记录](../../../evaluation/npu/v2/reports/v2_opt_p0.csv)共回读 321,636 B。P4 MNP 从 45 次发射降至 23 次，FPGA 从 950,285 降至 376,029 周期，降幅 60.43%。P4 行人检测只命中两处短张量 LUT，单次差值 0.02% 不足以判断稳定收益。该版仍带 XIP，[存储上限](../../../evaluation/npu/v2/reports/v2_opt_p0_resources.csv)为 31,330 B。

## 复现与证据

在 `f64f2d8` 的独立工作区[准备固定输入](espdl_zh.md#复现)，先在 WSL 生成并仿真，再用 PowerShell 下载至易失 SRAM。按实际端口和新标签调整。仅核对历史记录可在当前分支运行 `python -B -m dv.npu.v2.optimization_gate`。

```sh
python -B -m dv.npu.v2.optimization v2_opt_p0 p4_human_face_detect_mnp_s8_v1 p4_pedestrian_detect_pico_s8_v1 p4_espdet_pico_224_224_cat s3_human_face_detect_mnp_s8_v1 p4_pp_ocr_v6_rec_s8 --all
bash dv/npu/v2/ibex_rf.sh
bash dv/npu/v2/run.sh v2_opt_p0
```

```powershell
.\dv\npu\v2\regression.ps1 -Suite v2_opt_p0 -Rebuild -ResumeAfterDV -Port COM27 -RunTag p0test
```

[逐指令 DV](../../../evaluation/npu/v2/reports/v2_opt_p0_profile.csv) · [UART 日志](../../../evaluation/npu/v2/reports/v2_opt_p0_uart.txt) · [仿真指纹](../../../evaluation/npu/v2/reports/v2_opt_p0_simulated.json)
