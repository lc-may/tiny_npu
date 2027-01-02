# P1 归约、残差和小通道访存

[P0](espdl_p0_zh.md) · [P2](espdl_p2_zh.md) · [当前 A+B 周期](espdl_ab_compare_zh.md)

P1 对应提交 `13f4659`。[31 份 C 记录](../../../evaluation/npu/v2/reports/v2_opt_p1_c.csv)的最终物理输出与 `914cbef` 基线一致。相对 P0，总发射数从 4,266 降至 3,276，读写合计从 413,361,576 B 降至 397,596,792 B。

## 如何减少工作量

1. **[空间归约](../../../tools/tinynpu/v2/espdl/reduction.py)**　复用 GAP 的四路 24 位有符号累加器和除法器。在保留维度的 NHWC 空间轴上，先求和，按约分后的比例缩放并舍入一次。55 处改用单次发射，避免为缩放均值构造大量拼接、切片和卷积。
2. **[PW 残差](../../../tools/tinynpu/v2/espdl/residual.py)**　匹配单消费者的线性 PW 和同形 Add。残差会限制预取与写回。[19 对小图](../../../evaluation/npu/v2/reports/v2_opt_p1_pairs.csv)中，输入通道 480、576 和 960 的融合版本更慢。按该批测量取 384 通道阈值，95 处候选融合 83 处。
3. **查表和访存**　按唯一消费者追踪跨分支 LUT，额外折叠 61 处，动态门控仍执行独立 Mul。连续小通道 PW 扩大读请求，无补边 1×1 DW 提前取数。具体指令边界见 [ISA](isa_zh.md)。

## 同一输入的周期变化

[6 份 P4 整图](../../../evaluation/npu/v2/reports/v2_opt_p1.csv)和 [12 项归约](../../../evaluation/npu/v2/reports/v2_opt_reduce.csv)在 54 MHz 实板分别回读 322,140 和 3,392 B。OCR 相对 P0 从 18,690,375 降至 12,683,109 周期，MNP 从 376,029 降至 372,697 周期。该版仍带 XIP，[存储上限](../../../evaluation/npu/v2/reports/v2_opt_p1_resources.csv)为 31,335 B。

## 实现代价和复现

在 `13f4659` 的独立工作区[准备源文件](espdl_zh.md#复现)。WSL 生成和仿真后在 PowerShell 使用实际端口和新标签。仅复核归档可在当前分支执行 `python -B -m dv.npu.v2.optimization_gate`。

```sh
python -B -m dv.npu.v2.optimization v2_opt_p1 p4_human_face_detect_mnp_s8_v1 p4_mobilenetv2_0_5_128_128_gesture p4_person_reid_feat_osn_s8_v1 p4_pedestrian_detect_pico_s8_v1 p4_espdet_pico_224_224_cat p4_pp_ocr_v6_rec_s8 --all
python -B -m dv.npu.v2.scaled_reductions v2_opt_reduce
python -B -m dv.npu.v2.espdl_residual
bash dv/npu/v2/run.sh v2_opt_p1 v2_opt_reduce
```

```powershell
.\dv\npu\v2\regression.ps1 -Suite v2_opt_p1 -Rebuild -ResumeAfterDV -Port COM27 -RunTag p1test
.\dv\npu\v2\regression.ps1 -Suite v2_opt_reduce -ResumeAfterDV -Port COM27 -RunTag rtest
```

[逐指令 DV](../../../evaluation/npu/v2/reports/v2_opt_p1_profile.csv) · [整图 UART](../../../evaluation/npu/v2/reports/v2_opt_p1_uart.txt) · [归约 UART](../../../evaluation/npu/v2/reports/v2_opt_reduce_uart.txt)
