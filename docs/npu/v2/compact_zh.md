# 紧凑缓存、量化与实测（slim02 归档）

`slim02` 在[流水阶段 B](overlap_zh.md)后首次以 13 块 NPU BSRAM 通过存储目标。其 FPGA 位流摘要以 `c3192d48d083` 开头。后续 ESP-DL A+B 调整了窗口路由并增加扩展运算，现行实现与实测见[架构](architecture_zh.md)和[三端验证](verification_zh.md)。

[11 套三端回归](../../../evaluation/npu/v2/reports/v2_slim_gate.txt)全部通过。506 个用例包含 493 个正常完成和 13 个预期错误。加上原图五网及剪枝模型的重复测量，实板共执行 546 次，读回 2,647,500 B。全部使用同一份位流和固件，运行标识为 `slim02`。可查阅[实板汇总](../../../evaluation/npu/v2/reports/v2_slim_summary.csv)、[逐条启动对照](../../../evaluation/npu/v2/reports/v2_slim_layers.csv)及[输入和输出一致性记录](../../../evaluation/npu/v2/reports/v2_slim_equivalence.csv)。

## 整网实板周期

[五网实板原始数据](../../../evaluation/npu/v2/reports/v2_slim_bench.csv)共 17 份输入，每份重复 3 次。下表对照[阶段 B 的同一批输入](../../../evaluation/npu/v2/reports/v2_pipe_bench.csv)。周期取整到最接近的整数，变化按未取整均值计算。**51 次执行全部低于对应的 Deep 和 High End 估算**。最小余量出现在 KWS，距 Deep 2,084 拍，距 High End 743 拍。

| 模型 | 次数 | 阶段 B 均值 | slim02均值 | 变化 | slim02最大 | Deep 估算 | High End 估算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet8 | 9 | 693,160 | 703,575 | +1.50% | 703,634 | 706,123 | 705,230 |
| VWW | 9 | 669,962 | 661,543 | −1.26% | 661,557 | 688,201 | 683,885 |
| DS-CNN KWS | 15 | 249,520 | 249,457 | −0.03% | 249,563 | 251,647 | 250,306 |
| MobileNetV2 | 9 | 20,368,081 | 20,687,734 | +1.57% | 20,688,748 | 24,603,652 | 22,962,140 |
| EfficientNet-Lite0 | 9 | 24,155,710 | 25,863,642 | +7.07% | 25,864,532 | 30,327,896 | 28,644,550 |
| ped035 行人检测 | 34 | 6,839,710 | 6,821,993 | −0.26% | 6,822,372 | 8,827,575 | 8,790,603 |

[ped035](../../../evaluation/npu/v2/reports/v2_slim_yolo.csv) 的 34 张留出图单列，三个检测头合计回读 699,720 B，与 C、DV 逐字节相同。[NMS](../../../evaluation/npu/v2/reports/v2_slim_yolo_detections.csv) 得到 101 个预测框，命中 84 个标注中的 69 个。参照为[同权重 Vela 估算](../../../evaluation/npu/v2/reports/v2_yolo_all_vela.csv)。

[剪枝 VWW](../../../evaluation/npu/v2/reports/v2_slim_pruned.csv)单独运行 9 次，平均 429,962 拍，最大 429,983 拍。剪枝减少了模型实际计算量，五网对照使用原始 VWW。

## 单算子实板周期

按 [阶段 B 实板记录](../../../evaluation/npu/v2/reports/v2_pipe_full.csv)与[紧凑版实板记录](../../../evaluation/npu/v2/reports/v2_slim_full.csv)的同名输入逐项比较。以下每条均是一条 LAUNCH 的完整提交，测量包含取指和启动。247 项中有 59 项的 DMA 读字数改变，包含 43 项在计划里声明了读数的用例和 16 项原计划未声明读数的用例。所有写入量和输出哈希保持不变。

| 单算子测试 | 阶段 B 实板 | slim02实板 | 相对变化 |
| --- | ---: | ---: | ---: |
| `conv_rgb` | 738 | 604 | −18.16% |
| `dw3` | 654 | 568 | −13.15% |
| `dw5` | 709 | 706 | −0.42% |
| `p0_k2052` | 42,833 | 104,610 | +144.23% |
| `p0_k4068` | 42,639 | 72,304 | +69.57% |
| `p0_dense256` | 7,345,900 | 27,978,600 | +280.87% |

## 布局布线和存储核算

[整机资源报告](../../../evaluation/npu/v2/reports/v2_slim_resources.csv) 记录 19,791 Logic、10,264 CLS、30 BSRAM 和 18.75 DSP。NPU / CPU 运行在 54 / 27 MHz，Fmax 为 54.704 / 30.900 MHz，最小 setup / hold 裕量 +0.238 / +0.288 ns。

| NPU 层级 | 数量 | 保守容量 |
| --- | ---: | ---: |
| BSRAM | 13 × 2,304 B | 29,952 B |
| 分布式 RAM | 102 个 RAM16，实际配置 812 B | 816 B |
| 寄存器 | 4,460 bit | 558 B |
| **总上限** | **严格小于 32,000 B** | **31,326 B** |

## C 与 BL4 RTL 仿真

[逐例报告](../../../evaluation/npu/v2/reports/v2_slim_dv.csv) 共 9,591 次 LAUNCH，核对 208,196,104 B 中间输出。[模型均值](../../../evaluation/npu/v2/reports/v2_slim_dv_models.csv) 按输入去重。[175 个语义组](../../../evaluation/npu/v2/reports/v2_slim_dv_groups.csv) 中 100 组平均 DV 周期高于 Deep 估算，比流水阶段 B 多 7 组。

Lite0 的第 42、46、50、54 次启动按零起始索引计数，均为 7×7×1,152 输入的 PW。每个像素占 288 个 32 位字。X 库从 2,048 字缩至 1,024 字后每块只能容纳 12 个像素，49 个像素需要 5 次装入权重和参数，阶段 B 只需 2 次。第 54 层输出 320 通道，数据量从 186,240 增到 465,600 个权重和参数字，相对阶段 B 增长 526,534 拍，比 Deep 估算高 509,242 拍。

## SRAM 和调度

- X 为 4 × 1,024 个 32 位字，共 16 KiB。PW 的四个像素交错分库，DW 和 RGB 采用行环形缓冲。
- W 为 2 × 1,024 个 32 位字，共 8 KiB，按相邻 K 配对。LUT、Softmax 在路由期间复用偶数库。另有 2 KiB 的 3×3 行缓存。
- RGB 每个采样点分两拍计算 R/G 和 B，一组 3×3 点积从 27 拍降到 18 拍。`p0_dense256` 的 K 为 2,304，超出 2,048 字权重容量，重复装载使周期显著增加。

## 验收方法

对照 [10 个缓存边界](../../../evaluation/npu/v2/reports/v2_ring.csv)、[8 个 Q31 对照](../../../evaluation/npu/v2/reports/v2_q31.csv)、[12 个独立 ADD](../../../evaluation/npu/v2/reports/v2_add16.csv) 和[精确量化整网及边界](../../../evaluation/npu/v2/reports/v2_exact.csv)可复核 slim02 位流。全输入验证包含 786,432 个 ADD 输入对，整网逐字节对照 LiteRT 的范围为两种模型各三张图。另有 [31 项扩展](../../../evaluation/npu/v2/reports/v2_slim_extras.csv)、[66 项数学映射](../../../evaluation/npu/v2/reports/v2_slim_math.csv)和 [70 项池化回归](../../../evaluation/npu/v2/reports/v2_slim_avg.csv)，包含全部 65,536 对有符号 INT8 二元平均值。

[用例准备](../../../dv/npu/v2/compact.py) 保留输入与输出金标，使用 C 模型重算分块后的 DMA。BL4 DV 逐次核对结果，板端检查声明输出和计数器。原图五网与 ped035 分别取最慢实板周期对照 Vela 5.3.0 的 Deep 和 High End 估算。该判断只覆盖上述工作负载。

## 复跑

历史结果可从 [11 套回归记录](../../../evaluation/npu/v2/reports/v2_slim_gate.txt) 和[实板汇总](../../../evaluation/npu/v2/reports/v2_slim_summary.csv) 复查。`compact_gate` 使用工作树的源码摘要，在 A+B 上读取 slim02 会报告 `stale simulation`。当前版本的归档复核用[三端验证命令](verification_zh.md)。

若要重建历史工作负载，需在独立工作区准备[阶段 B](overlap_zh.md)输入、P7 模型及 LiteRT、NumPy。下列命令沿用历史套件名，避免覆盖已有数据。将 `PY` 指向安装 [U55 依赖](../../../sdk/app/u55_models/tools/requirements.txt) 的解释器。

```bash
export OPENBLAS_NUM_THREADS=1
PY=~/fpga-tools/tn-u55-5.3.0/bin/python
python3 -B -m dv.npu.v2.compact slim full bench yolo extras math avg pruned
"$PY" -B -m dv.npu.v2.ring v2_ring
"$PY" -B -m dv.npu.v2.q31 v2_q31
"$PY" -B -m dv.npu.v2.q31 v2_exact --gap-raw --add16
"$PY" -B -m dv.npu.v2.q31 v2_add16 --all-pairs
"$PY" -B -m dv.npu.v2.q31 --verify-exact
"$PY" -B -m tools.tinynpu.v2.graph.add16_selftest
```

在 PowerShell 中运行 `.\dv\npu\v2\compact_regression.ps1 -Rebuild -Port COM27 -RunTag repeat01` 会重新构建、下载并生成报告。使用实际串口和新标识。此脚本包含历史周期和资源门槛，复跑的结果只适用于所构建的版本。
