# P7 计算流水与 FPGA 周期（历史记录）

这里的 A、B 指早期两轮流水优化。`v2_overlap_*` 和 `v2_pipe_*` 先于[紧凑缓存](compact_zh.md)和[现行 ESP-DL A+B](architecture_zh.md)。同一批 P7 图、权重和 17 份输入各测 3 次。阶段 B 的 51 次实测均低于 Vela 5.3.0 对 U55-32 Deep、High End 的周期估算。

## 1. 原图实板数据

三个版本均使用 54 MHz NPU 时钟与 27 MHz CPU 时钟。表中除最大值外均为实板均值四舍五入到整拍，降幅按未取整的基线和最终均值计算。阶段 A 将点积和后处理重叠，阶段 B 增加跨组写回和残差流水。三次测试的原始记录分别为 [v2.0 基线](../../../evaluation/npu/v2/reports/v2_benchmark.csv)、[阶段 A](../../../evaluation/npu/v2/reports/v2_overlap_bench.csv)、[阶段 B](../../../evaluation/npu/v2/reports/v2_pipe_bench.csv)。

| 模型 | 基线 | 阶段 A | 阶段 B | B 最大值 | Deep 估算 | B / Deep | B 降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| VWW | 945,866 | 747,906 | 669,962 | 669,987 | 688,201 | 0.9735 | 29.17% |
| ResNet8 | 883,687 | 709,346 | 693,160 | 693,212 | 706,123 | 0.9816 | 21.56% |
| MobileNetV2 | 29,971,447 | 22,893,878 | 20,368,081 | 20,368,139 | 24,603,652 | 0.8278 | 32.04% |
| EfficientNet-Lite0 | 33,900,848 | 26,194,633 | 24,155,710 | 24,155,742 | 30,327,896 | 0.7965 | 28.75% |
| DS-CNN KWS | 332,839 | 252,030 | 249,520 | 249,603 | 251,647 | 0.9915 | 25.03% |

[同输入核对](../../../evaluation/npu/v2/reports/v2_pipe_bench_delta.csv) 排除了命令、权重、输入、金标和频率变化。阶段 B 对 Deep 的五网几何平均比值为 0.9102。KWS 最慢一次距 Deep 和 [High End](../../../evaluation/npu/v2/reports/v2_pipe_bench_summary.csv) 分别仅 2,044 和 703 拍。若计入 CPU 重排，KWS 均值约 257,574 拍，超过两个估算值。表中排除上传、预处理和主机后处理。

## 2. 关键改动

- 阶段 A 在 CAPTURE 时保存前组 16 个累加值并清零工作累加器。同一 OC4、同一行和输入块内，下一组可在前组量化期间发射。
- 阶段 B 逐行释放结果槽，尾字等待写 FIFO 时允许下一组使用空槽。完整四行且右支到达时，可在最后一个 POST 标签后启动 JOIN。短尾和右支未就绪时仍需等待。
- 这些变化保留命令格式与算子语义，逐项映射见[覆盖表](coverage_zh.md)。

[阶段 B 的 247 例回归](../../../evaluation/npu/v2/reports/v2_pipe_full.csv)含 235 个正常用例和 12 个预期错误。C 与 RTL 核对 18,602,192 B 中间结果，FPGA 回读 954,444 B。按[163 个单发射用例](../../../evaluation/npu/v2/reports/v2_pipe_full_delta.csv)与首版比较，实板有 102 例缩短、27 例不变、34 例增加，合计减少 459,220 拍。最大回退为 `p0_one_group` 的 56 拍。单次运行包含刷新和起始相位差异，不将小幅波动全部归因于流水。

| 单发射实板用例 | 基线周期 | 阶段 B 周期 | 变化 |
|---|---:|---:|---:|
| `p0_pw_c4` | 79,536 | 47,916 | −39.76% |
| `p4_dense_32x32_16_16_s1` | 149,859 | 124,070 | −17.21% |
| `p0_one_group` | 31,819 | 31,875 | +0.18% |

## 3. 逐层与存储边界

[逐次发射记录](../../../evaluation/npu/v2/reports/v2_pipe_bench_profile.csv)来自 BL4 RTL 仿真，每个输入只模拟一次。索引 −1 表示 END 或错误尾段。分组时与原探针对齐，将 END 归入最后一层。dot_cycles 表示 K 发射拍数，ahead_cycles 是其中与前组后处理并行的部分，captures 是快照次数。它们与总时间有重叠，不能相加。

[175 个语义组](../../../evaluation/npu/v2/reports/v2_pipe_bench_layers.csv) 中 93 组高于 Deep 估算。MobileNetV2 与 Lite0 的第 4 号 DW 各多 229,576 拍，RGB 首层各多约 194,000 拍。不能从整网达标推断每个算子达标。

[阶段 B 的布局布线](../../../evaluation/npu/v2/reports/v2_pipe_fpga.csv)采用 `place_option 1` 后 NPU Fmax 为 54.332 MHz，整机用 19,369 Logic、7,356 个寄存器、10,164 CLS 和 46 BSRAM。NPU 占 29 块，其中操作数为 32 KiB 激活和 16 KiB 权重，超过 32,000 B 目标。

## 4. 额外模型实验

- VWW 在 P7 量化之后删除对后继输出无贡献的通道。三份输入的保留通道逐层与原始 C 结果核对，仍用原图 4 B 分类向量验收。[九次板测](../../../evaluation/npu/v2/reports/v2_pruned.csv)平均 435,527 拍，范围 435,431～435,565。模型权重与逻辑 MAC 数变化，本结果不计入原图周期表。
- [ped035 的 34 张留出图](../../../evaluation/npu/v2/reports/v2_yolo_all.csv) 平均 6,839,710 拍，只计至三个检测头写回。[55 个语义组](../../../evaluation/npu/v2/reports/v2_yolo_all_layers.csv)中 15 组高于 Deep 估算。跨框架精度和 NMS 见 [ped035 检测器](coverage_zh.md#ped035-检测器)。

## 5. 三端验收与复现

[验收记录](../../../evaluation/npu/v2/reports/v2_pipe_gate.txt)覆盖阶段 B 的 511 次 FPGA 执行，包含 247 次基础回归、51 次五网测试、3 次检测器对比、34 次检测器留出集测试、9 次 VWW 裁剪测试、[31 次量化与形状扩展](../../../evaluation/npu/v2/reports/v2_extensions.csv)、[66 次数学与布局扩展](../../../evaluation/npu/v2/reports/v2_math.csv)和 [70 次平均池化测试](../../../evaluation/npu/v2/reports/v2_avgpool.csv)。其中有重复输入、交叉样本和 12 次预期错误。每份输入先通过 C 和 DV 核对，再复用对应的 DV 结果进行板测。

在仓库根目录运行下列命令，第一条以阶段 B 冻结的源码摘要审计，第二条核对算子清单。都不需要连接 FPGA。

```bash
python3 -B -m dv.npu.v2.gate --archive-only
python3 -B -m dv.npu.v2.coverage
```

用现行 RTL 重跑五网时，先按 [P7 指南](../v1/npu_verification_zh.md) 准备 `work/p1/p7_{vww,resnet8,mbv2,lite0,kws}`。在 WSL 重新生成测试包，使 C 模型按现有缓存重新核算 DMA。直接复制早期计划会沿用旧的读写预期。

```bash
python3 -B -m dv.npu.v2.suite prepare benchmark v2_p7_check
bash dv/npu/v2/run.sh v2_p7_check
```

接着按[三端流程](verification_zh.md)上板，使用 `-Suite v2_p7_check -Repeat 3`。新位流的周期另行报告。
