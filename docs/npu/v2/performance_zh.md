# P7 五网的架构估算（历史设计）

[perf_model](../../../tools/tinynpu/v2/perf_model/) 用 P7 工作负载估计 27 KiB 候选设计，供比较分块和调度策略。此处的 P1 指早期架构研究，与后来的 ESP-DL P1 优化分开。实际执行路径见 [A+B 架构](architecture_zh.md)，不同位流的实测见[验证记录](verification_zh.md)。

## 1. 五网络结果

以下单位为周期。P7 板测用 v1 执行器，候选列来自 Python 模型，U55-32 两列来自 Vela 编译估算。三组数值都不能当成当前 A+B 的实测。

| 模型 | P7 板测 | 候选 资源下界 | 候选 平均流水估计 | 候选 压力情形 | U55 Deep | U55 High End | 估计有效 MAC/拍 |
|---|---:|---:|---:|---:|---:|---:|---:|
| VWW | 945,732 | 361,659 | 393,499 | 591,326 | 688,201 | 683,885 | 19.03 |
| ResNet8 | 883,310 | 432,814 | 457,425 | 564,763 | 706,123 | 705,230 | 27.33 |
| MobileNetV2 | 29,970,216 | 13,873,996 | 14,655,609 | 21,275,892 | 24,603,652 | 22,962,140 | 20.52 |
| EfficientNet-Lite0 | 33,899,647 | 16,847,595 | 19,267,191 | 26,323,207 | 30,327,896 | 28,644,550 | 19.99 |
| DS-CNN KWS | 332,787 | 116,891 | 134,698 | 186,118 | 251,647 | 250,306 | 19.72 |

[整网 CSV](../../../evaluation/npu/v2/perf/summary.csv) 使用原图有效 MAC，包含取指至 Softmax 写回。压力情形把可隐藏时间减半，每次 SDRAM 授权多等 4 拍。表中排除 CPU 打包，KWS 另外要把 490 B MFCC 重排成 600 B，[历史实测](../../../evaluation/npu/reports/npu_p7_pack.csv)折合 8,053.56 个 54 MHz 周期。图像采用已打包 RGBX，未测打包耗时。

## 2. 先核对 v1

[解码器](../../../tools/tinynpu/v2/perf_model/workload.py) 从 17 份 P7 输入提取[唯一命令形状和地址](../../../evaluation/npu/v2/perf/workload.csv)，仅覆盖五网使用的九类操作码。[v1 模型](../../../tools/tinynpu/v2/perf_model/baseline.py) 按 OC4 遍历、权重与量化记录重载、残差和三遍 Softmax 还原 DMA。39 次[板测](../../../evaluation/npu/reports/npu_p7_board.csv)的读写字节均吻合，估计周期低 1.352%～6.305%。这个误差范围仅适用 v1 基线。

## 3. 片上资源与读端口

候选逻辑容量为输入 16 KiB、权重和量化 8 KiB、写回和部分和 2 KiB、队列和控制 1 KiB。这是逻辑预算。现行物理占用见 [A+B 整块核算](../../../evaluation/npu/v2/reports/v2_ab_resources.csv)。

- PW、DENSE 假设每拍 4 个位置 × 4 个输出 × 2 个 K，DW 每拍 4 位置 × 4 通道 × 1 tap。FC 单位置最多 8 MAC/拍。
- 输入列按 `floor(x/Sx) mod 4` 分库，行宽补齐到 `4×Sx` 的倍数。[端口实验](../../../evaluation/npu/v2/perf/banks.csv)中，输入宽 17、输出宽 9、步长和膨胀为 2 时，行占用由 20 列增至 24 列，额外读周期由 6 降至 0。

## 4. 分块和周期算法

1. [分块搜索](../../../tools/tinynpu/v2/perf_model/schedule.py) 逐层枚举空间块、OC4 组数、单双缓冲、激活或权重优先。只处理完整 K。DW 输出只有能完整驻留且后继 PW 独占、无视图、收益为正时才保留。
2. [端口模型](../../../tools/tinynpu/v2/perf_model/resources.py) 按 32 字授权、1 KiB 页和写回边界切分。读写串行，共用 SDRAM 端口，读写每字 1 拍，授权分别加 6、7 拍，刷新按每 360 拍占 5 拍折算。
3. 先扣除点积与量化的重叠，再扣除可隐藏 DMA，另计启动、调度和排空。资源下界取单端口服务、含冲突的发射和后处理三项最大值再加命令字数。[逐层结果](../../../evaluation/npu/v2/perf/layers.csv)中 `cmd_B` 为每个 MAC 层额外预留两个配置字，实际 v2 编码长度见 `v20_cmd_B` 的整网汇总。

## 5. 风险与下一步

[14 组配置扫描](../../../evaluation/npu/v2/perf/sweep.csv)每次重新选块，各项收益不能直接求和。

| 变化 | VWW | ResNet8 | MobileNetV2 | Lite0 | KWS |
|---|---:|---:|---:|---:|---:|
| 关闭流水重叠 | 726,722 | 649,071 | 25,779,236 | 30,731,757 | 228,236 |
| 禁用双缓冲预取 | 502,337 | 494,873 | 17,910,721 | 22,463,171 | 145,517 |
| 取消 DW→PW 本地驻留 | 407,646 | 458,841 | 14,655,609 | 19,267,191 | 135,498 |
| IFM 和权重各 12 KiB | 397,362 | 457,670 | 14,647,789 | 18,197,566 | 134,698 |

关掉重叠后 VWW、MobileNetV2、Lite0 的估计周期均超过 Deep。模型未逐拍跟踪 FIFO 反压、刷新或 CPU 争用。后续[逐层设计](../../../npu/md/deep/README.md)和[历史实测](compact_zh.md)可用于检查这些假设。

## 6. 复现

在仓库根目录使用 Python 3.10 或更新版本。前两条命令只需要已归档的 CSV，不访问 FPGA，也不写工作目录。

```bash
python3 -B -m tools.tinynpu.v2.perf_model.selftest
python3 -B -m tools.tinynpu.v2.perf_model
```

有本地 P7 成品时，以下命令重新校验所有样本的命令流，并逐项核对已归档 CSV。追加 `--out <目录>` 可将五个 CSV 写到指定目录供对照。

```bash
python3 -B -m tools.tinynpu.v2.perf_model --from-p7 work/p1
```
