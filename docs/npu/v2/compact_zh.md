# TinyNPU v2 紧凑缓存、量化和实板周期

本轮在 [阶段 B](overlap_zh.md) 的 32 路 INT8 MAC 上改动了片上存储、卷积取数和量化通路。命令流使用原有 SET24、SET32、LAUNCH 和 END。原图性能回归保持图、权重、量化表、输入和输出不变。新的 [Q31 和 ADD16 数值验证](quant_exact_zh.md)单独统计。

**验收结果**　[11 套三端回归](../../../evaluation/npu/v2/reports/v2_slim_gate.txt)全部通过。506 个用例包含 493 个正常完成和 13 个预期错误。加上原图五网及剪枝模型的重复测量，实板共执行 546 次，读回 2,647,500 B。全部使用同一份位流和固件，运行标识为 `slim02`。可查阅[实板汇总](../../../evaluation/npu/v2/reports/v2_slim_summary.csv)、[逐条启动对照](../../../evaluation/npu/v2/reports/v2_slim_layers.csv)及[输入和输出一致性记录](../../../evaluation/npu/v2/reports/v2_slim_equivalence.csv)。

## 整网实板周期

[五网实板原始数据](../../../evaluation/npu/v2/reports/v2_slim_bench.csv)共 17 份输入，每份重复 3 次。下表对照[阶段 B 的同一批输入](../../../evaluation/npu/v2/reports/v2_pipe_bench.csv)。周期取整到最接近的整数，变化按未取整均值计算。**51 次执行全部低于对应的 Deep 和 High End 估算**。最小余量出现在 KWS，距 Deep 2,084 拍，距 High End 743 拍。

| 模型 | 次数 | 阶段 B 均值 | 本版均值 | 变化 | 本版最大 | Deep 估算 | High End 估算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet8 | 9 | 693,160 | 703,575 | +1.50% | 703,634 | 706,123 | 705,230 |
| VWW | 9 | 669,962 | 661,543 | −1.26% | 661,557 | 688,201 | 683,885 |
| DS-CNN KWS | 15 | 249,520 | 249,457 | −0.03% | 249,563 | 251,647 | 250,306 |
| MobileNetV2 | 9 | 20,368,081 | 20,687,734 | +1.57% | 20,688,748 | 24,603,652 | 22,962,140 |
| EfficientNet-Lite0 | 9 | 24,155,710 | 25,863,642 | +7.07% | 25,864,532 | 30,327,896 | 28,644,550 |
| ped035 行人检测 | 34 | 6,839,710 | 6,821,993 | −0.26% | 6,822,372 | 8,827,575 | 8,790,603 |

[ped035](../../../evaluation/npu/v2/reports/v2_slim_yolo.csv) 是 YOLOv5 风格的行人检测模型。34 张 PennFudan 留出图各运行 1 次，单独计数。每张图三个检测头共 20,580 B，合计 699,720 B，逐字节核对通过。[按实板原始输出解码和 NMS](../../../evaluation/npu/v2/reports/v2_slim_yolo_detections.csv)得到 101 个预测框，命中 84 个标注中的 69 个，精确率 68.32%，召回率 82.14%。Arm 周期来自[同权重 Vela 对照](../../../evaluation/npu/v2/reports/v2_yolo_all_vela.csv)。

[剪枝 VWW](../../../evaluation/npu/v2/reports/v2_slim_pruned.csv)单独运行 9 次，平均 429,962 拍，最大 429,983 拍。剪枝减少了模型实际计算量，五网对照使用原始 VWW。

## 单算子实板周期

按 [阶段 B 实板记录](../../../evaluation/npu/v2/reports/v2_pipe_full.csv)与[紧凑版实板记录](../../../evaluation/npu/v2/reports/v2_slim_full.csv)的同名输入逐项比较。以下每条均是一条 LAUNCH 的完整提交，测量包含取指和启动。247 项中有 59 项的 DMA 读字数改变，包含 43 项在计划里声明了读数的用例和 16 项原计划未声明读数的用例。所有写入量和输出哈希保持不变。

| 单算子测试 | 阶段 B 实板 | 本版实板 | 相对变化 |
| --- | ---: | ---: | ---: |
| `conv_rgb` | 738 | 604 | −18.16% |
| `dw3` | 654 | 568 | −13.15% |
| `dw5` | 709 | 706 | −0.42% |
| `p0_k2052` | 42,833 | 104,610 | +144.23% |
| `p0_k4068` | 42,639 | 72,304 | +69.57% |
| `p0_dense256` | 7,345,900 | 27,978,600 | +280.87% |

对照 [10 个缓存边界](../../../evaluation/npu/v2/reports/v2_ring.csv)、[8 个 Q31 对照](../../../evaluation/npu/v2/reports/v2_q31.csv)、[12 个独立 ADD](../../../evaluation/npu/v2/reports/v2_add16.csv) 和[精确量化整网及边界](../../../evaluation/npu/v2/reports/v2_exact.csv)可复核当前位流。全输入验证包含 786,432 个 ADD 输入对，整网逐字节对照 LiteRT 的范围为两种模型各三张图。另有 [31 项扩展](../../../evaluation/npu/v2/reports/v2_slim_extras.csv)、[66 项数学映射](../../../evaluation/npu/v2/reports/v2_slim_math.csv)和 [70 项池化回归](../../../evaluation/npu/v2/reports/v2_slim_avg.csv)，包含全部 65,536 对有符号 INT8 二元平均值。

## 布局布线和存储核算

Gowin V1.9.11.03 Education，GW2AR-18C，默认布局选项 1、布线选项 0。[布局布线报告](../../../evaluation/npu/v2/reports/v2_slim_resources.csv)记录的位流 SHA-256 为 `c3192d48d0833efb7686da720212d10934c2b44d813836f5f52d55e8d1ce4b9a`。NPU 和 CPU 约束分别为 54 MHz 和 27 MHz，报告上限为 54.704 MHz 和 30.900 MHz，最小建立、保持裕量分别为 +0.238 ns 和 +0.288 ns。Gowin 仍提示 PR1014，`clk_27m_d` 按约束使用通用布线。全 SoC 使用 19,791 个逻辑单元、10,264 / 10,368 个 CLS、30 块 BSRAM 和 18.75 个 DSP。

| NPU 层级 | 数量 | 保守容量 |
| --- | ---: | ---: |
| BSRAM | 13 × 2,304 B | 29,952 B |
| 分布式 RAM | 102 个 RAM16，实际配置 812 B | 816 B |
| 寄存器 | 4,460 bit | 558 B |
| **总上限** | **严格小于 32,000 B** | **31,326 B** |

硬上限剩余 674 B。计入完整原语及寄存器后的上限高于初始的 27 KiB 设计预算。构建脚本在下载前调用[容量检查](../../../dv/npu/v2/compact_resources.py)，交叉核对综合层次、RAM16 宽度和布线结果，拒绝超过上限、旧布线报告或时序不合格的位流。

## C 与 BL4 RTL 仿真

[逐例报告](../../../evaluation/npu/v2/reports/v2_slim_dv.csv)记录 9,591 次 LAUNCH、208,196,104 B 张量比对以及源码、输入、输出统计和逐层数据的摘要。[模型汇总](../../../evaluation/npu/v2/reports/v2_slim_dv_models.csv)按不同输入平均，下表四舍五入到整拍。旧版为阶段 B 仿真。Arm 对照来自 Vela 5.3.0，均为估算。

| 模型 | 输入数 | 旧版 DV | 本版 DV | 变化 | 本版最大 | U55-32 Deep | 最大值距 Deep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet8 | 3 | 693,125 | 703,524 | +1.50% | 703,533 | 706,123 | 2,590 |
| VWW | 3 | 669,966 | 661,549 | −1.26% | 661,553 | 688,201 | 26,648 |
| DS-CNN KWS | 5 | 249,506 | 249,506 | 0.00% | 249,567 | 251,647 | 2,080 |
| MobileNetV2 | 3 | 20,367,896 | 20,687,514 | +1.57% | 20,687,517 | 24,603,652 | 3,916,135 |
| EfficientNet-Lite0 | 3 | 24,155,498 | 25,863,670 | +7.07% | 25,863,857 | 30,327,896 | 4,464,039 |
| ped035 检测器 | 34 | 6,839,916 | 6,821,618 | −0.27% | 6,822,159 | 8,827,575 | 2,005,416 |

**RGB 首层**　ResNet8 从 42,404 降到 36,460 拍，VWW 从 62,650 降到 56,532 拍。MobileNetV2、Lite0 和 ped035 的首层分别节省 9.96%、9.94% 和 9.89%。KWS 没有 RGB 首层。

**DW**　单算子 `dw3` 从 650 降到 572 拍，VWW 的 DW 合计从 275,970 降到 272,632 拍。KWS 保持 128,067 拍，MobileNetV2 的 DW 增加 465 拍，Lite0 的 DW 与 DW5 合计增加 305 拍。小尺寸测试的收益无法直接推广到高通道跨距访问。

**逐层差距**　固定阶段 B 的 [175 个对照组](../../../evaluation/npu/v2/reports/v2_slim_dv_groups.csv)及 END 计数归属后，100 组的平均 DV 周期高于对应的 Deep 估算，阶段 B 为 93 组。按模型拆开，VWW 为 22/30，ResNet8 为 7/12，MobileNetV2 为 35/62，Lite0 为 26/59，KWS 为 10/12。总周期达标仍有部分算子较慢。

Lite0 的第 42、46、50、54 次启动按零起始索引计数，均为 7×7×1,152 输入的 PW。每个像素占 288 个 32 位字。X 库从 2,048 字缩至 1,024 字后每块只能容纳 12 个像素，49 个像素需要 5 次装入权重和参数，阶段 B 只需 2 次。第 54 层输出 320 通道，数据量从 186,240 增到 465,600 个权重和参数字，相对阶段 B 增长 526,534 拍，比 Deep 估算高 509,242 拍。

**回退项**　输入块减小后需反复加载部分权重。Lite0 第一份输入的 DMA 读数从 3,949,174 增至 5,281,334 字。`p0_dense256` 的固定 3×3 内积长度为 2,304，超出 2,048 个权重字的容量，读数从 3,396,352 增至 18,105,088 字，周期从 7,345,900 增至 27,978,597。后续应优先处理长 K 的分段权重复用和 DW 跨距读，避免提前量化部分和。

## SRAM 和调度

| 部件 | 组织 | 行为 |
| --- | --- | --- |
| X | 4 × 1,024 × 32 bit，共 16 KiB | PW 以四个像素交错分库。DW 和 RGB 将每行映射到环形缓冲。 |
| W | 2 × 1,024 × 32 bit，共 8 KiB | 相邻两个 K 共用一个读周期。K ≤ 1,024 时两个 OC4 组可以交错读写，K ≤ 2,048 时单组常驻。 |
| 3×3 窗口行缓存 | 512 × 32 bit，共 2 KiB | 沿用独立行缓存。Cin 在 144～224 的固定 3×3 还可跨输出组复用展开后的输入块。 |
| LUT 和 Softmax 表 | 与 W 的偶数库复用 | 在独立路由命令期间写入和读取。下一条 MAC 命令重装权重。 |
| 向量 FIFO | 两个 16 × 32 bit 分布式 RAM | 保留两组操作数的预订和释放顺序。 |

X、W 和独立行缓存的可寻址数据合计 26 KiB。物理验收按每块 18 Kibit 的完整容量收费，所有分布式 RAM 按每个原语 8 B 计算，再加上整个 `u_soc/u_npu` 层次的触发器位数向上取整。这样控制寄存器和流水寄存器也计入上限。CPU、启动 ROM 和外部 SDRAM 单列，32,000 B 限制适用于 NPU 内部。

环形行缓存按补边宽度和有效窗口高度选择 4×256、8×128 或 16×64。超出单库行数时用两个库组分页，每拍计算两个像素。双行窗口可使用每行 2,047 个字，三行 MAXPOOL 在行距超过 1,024 个字时转入标量路径。[边界用例](../../../dv/npu/v2/ring.py)覆盖 DW5、扩张 DW、MAXPOOL 及 PW 权重分界。固定 3×3 的 Cin 超过 224 时逐抽头读入数据，保留宽累加器，最后一次性量化。

RGB 3×3 每个采样点先计算 R 和 G，再计算 B 并屏蔽第二路。每组点积从 27 个发射周期降至 18 个。固定 3×3 的非残差 DW 和 RGB 在本行最后一组采样完成后即可请求下一行，等待 DMA 确认时继续后处理。跨距读取、残差、显式窗口、DW5 和小尾块对收益的影响要分开观察。

## 验收方法

1. [准备脚本](../../../dv/npu/v2/compact.py)在新目录复制已验证的阶段 B 包。C 模型重算紧凑分块下的 DMA 读数，检查状态、错误位置、写入量和原始金标。验证器恢复原读数后重新计算包摘要，证明命令和数据仍与基线相同。
2. BL4 RTL 仿真按 LAUNCH 对照 C 输出、DMA、状态及出错位置。逐层周期含命令调度，END 尾部计入最后一层。FPGA 计数器记录整个提交的周期，包含取指、执行和启动开销。
3. FPGA 通过 JTAG 加载 SRAM，经 UART 加载 FreeRTOS 固件和测试数据。读回声明的输出、状态和计数器，再检查心跳、模拟摘要、位流和固件的 SHA-256。未写 Flash。中间层按 C 和 DV 对照，实板逐字节核对返回的输出头。
4. 采用同源模型的 Vela 5.3.0 U55-32 Deep 和 High End 周期估算，逐模型检查所有重复中的最大周期。此对照无法给出 Arm 芯片实测延时、能耗或全算子等价结论。CPU 预处理、检测框解码、NMS、UART 和启动时间不计入 NPU 周期。

## 复跑

在仓库根目录使用 WSL。准备操作只创建新包。需要本机已有阶段 B 的七组输入、P7 模型、LiteRT 与 NumPy，前置数据见[流水回归](overlap_zh.md)和[逐张量核验](quant_exact_zh.md)。已有 `work/p1` 输入包时跳过制包。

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

在 Windows PowerShell 中运行下一步。每次使用新的运行标识，串口与板卡一致。加 `-ResumeAfterDV` 时仍会逐组检查模拟签名。完整复跑会更新本轮报告。

```powershell
.\dv\npu\v2\compact_regression.ps1 -Rebuild -Port COM27 -RunTag repeat01
```

若已完成当前版本的 DV 和构建，只需等待板卡重连并执行全部实板回归。下面的命令会等待最多 600 秒，检测到指定串口和唯一的 GW2AR-18C 后开始下载。加 `-Finalize` 会在所有测试成功后执行文末的检测框与三端核验步骤。

```powershell
.\dv\npu\v2\compact_regression.ps1 -ResumeAfterDV -Port COM27 -WaitForDeviceSeconds 600 -Finalize
```

已有本地模拟文件时，可在 WSL 中单独运行 `python3 -B -m dv.npu.v2.compact_dv` 复查 C 和 DV 结果。首次生成报告时使用 `--write`。仿真结果不代替板测。实板完整回归后，用同一个运行标识核对检测框并汇总。最后一步只需要代码和已归档的完整三端报告。

```bash
"$PY" -B -m dv.npu.v2.yolo v2_slim_yolo --all --audit-tag repeat01
python3 -B -m dv.npu.v2.compact_gate --current-build --require-local
python3 -B -m dv.npu.v2.compact_gate
```
