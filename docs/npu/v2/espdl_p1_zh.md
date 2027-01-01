# P1 缩短空间归约、残差和小通道访存

P1 继承 [P0](espdl_p0_zh.md) 的数据路径。31 份原始 ESP-DL 包重新编译后，C 模型与 NumPy 核对 3,168 个保留张量，全部物理输出的 SHA-256 与 `914cbef` 一致。6 个 P4 整网与 12 个归约边界用例都通过了 C、BL4 DV 和 54 MHz FPGA，分别读回 322,140 和 3,392 B。

## 同一输入的周期变化

| P4 模型 | 基线 FPGA | P0 FPGA | P1 DV | P1 FPGA | 相对基线降幅 | P1 LAUNCH |
|---|---:|---:|---:|---:|---:|---:|
| MNP | 950,285 | 376,029 | 372,602 | 372,697 | 60.78% | 23 |
| MobileNetV2 手势 | 3,163,476 | — | 3,027,049 | 3,027,047 | 4.31% | 57 |
| ReID OSNet | 11,111,463 | — | 9,158,784 | 9,158,788 | 17.57% | 189 |
| 行人检测 | 7,172,170 | 7,170,739 | 6,596,606 | 6,596,935 | 8.02% | 103 |
| ESPDet 224 猫 | 8,092,407 | 7,738,448 | 7,731,342 | 7,731,447 | 4.46% | 134 |
| PP-OCR v6 识别 | 19,333,632 | 18,690,375 | 12,683,069 | 12,683,109 | 34.40% | 66 |

每份仅测一次，破折号表示 P0 未单独做该模型的板测。P1 对 OCR 在 P0 基础上再省 6,007,266 周期，MNP 再省 3,332 周期。两者都跑纯 NPU 指令流，CPU 负责装载和发起执行。计数器不包含 UART 或后处理。

| 同一批 31 份包 | P0 | P1 |
|---|---:|---:|
| 总 LAUNCH | 4,266 | 3,276 |
| 命令流字节 | 144,824 | 107,800 |
| C 模型读写总字节 | 413,361,576 | 397,596,792 |
| 单条带缩放的空间归约 | 0 | 55 |
| MAC 后查表 | 11 | 72 |
| PW 残差融合 | 0 | 83 |

## 如何减少工作量

**空间归约。** 复用 GAP 的四路有符号 24 位累加器和逐位除法器。D15=`0x00524544` 开启扩展，D12 的 0 至 15 位为非零除数、16 至 18 位为左移、19 位选择半值向正无穷。先累加，按约分后的比例计算并舍入一次，最后饱和到 INT8。编译器用 H×W 和 1 分别作为 Mean 和 Sum 的原始除数，支持 NHWC 空间轴 [1,2] 且保留维度。Mean 超出表示范围时沿用分解，Sum 超范围时显式拒绝。旧 GAP 仍可用。ReID 不再需要用大批拼接、切片和卷积模拟缩放均值。

**残差与门控。** 仅融合无预激活、输出单消费者的线性 PW 与紧邻的同形 Add。F_ADD 复用后处理器，交换左右操作数时保留 Q16 舍入模式。对 19 种真实形状分别测量拆分和融合后的小图，输入通道不超过 384 的 16 种均变快。480、576、960 通道分别多耗 3,812、8,731、99,850 周期，原因是残差路径限制权重预取及提前写回。因此 95 个候选仅融合 83 个。阈值是本批 BL4 调度下的经验值。

对跨分支的 MAC 与 LUT 按生产者和唯一消费者关系匹配，不要求指令相邻。额外折叠 61 处查表，包括送往门控乘法的分支。55 次动态 EW Mul 仍保留独立乘法，未将动态门值假设为常量。

**小通道和 DW。** 对连续、无视图跨距的 PW，当剩余至少 32 个像素、每像素少于 64 个字且银行偏移小于 512 时，一次请求 32 个像素。尾部和不满足条件的块沿用短请求。无补边的 1×1 DW 可在上一行输出期间预取下一行。乘法器仍为 32 路，收益来自减少读请求及等待。另补齐 P0 融合 LUT 基址必须处于主参数区的硬件检查。

## 实现代价和复现

全片 10,163/10,368 CLS、30 BSRAM、18.75 DSP，setup +0.049 ns、hold +0.215 ns。NPU 保守存储为 31,335 B，比 P0 多 5 B。CPU 寄存器堆的 24 个 RAM16 单独计入全片。仍有 `clk_27m_d` 通用布线 PR1014 告警。P1 位流仍带 XIP。

使用与 P0 相同的 ESP-DL 提交和新工作目录。用下列命令生成两组样本。独立的 `espdl_residual` 可加 `--sim` 给出 BL4 仿真器路径，重跑 19 对小图。表中小图筛选在加入长读请求前进行，最终取舍另由整网回归验证。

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

[31 包 C 记录](../../../evaluation/npu/v2/reports/v2_opt_p1_c.csv) · [19 对残差小图](../../../evaluation/npu/v2/reports/v2_opt_p1_pairs.csv) · [整网三端数据](../../../evaluation/npu/v2/reports/v2_opt_p1.csv) · [归约三端数据](../../../evaluation/npu/v2/reports/v2_opt_reduce.csv) · [整网逐指令 DV](../../../evaluation/npu/v2/reports/v2_opt_p1_profile.csv) · [整网 UART](../../../evaluation/npu/v2/reports/v2_opt_p1_uart.txt) · [归约 UART](../../../evaluation/npu/v2/reports/v2_opt_reduce_uart.txt) · [资源及位流](../../../evaluation/npu/v2/reports/v2_opt_p1_resources.csv)
