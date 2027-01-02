# TinyNPU v2 三端验证

A+B 的 55 份 ESP-DL 导出文件中，**33 份整图在 NPU 执行，19 份由主机协同，3 份浮点暂缓**。以 [v2_ab_all_models.csv](../../../evaluation/npu/v2/reports/v2_ab_all_models.csv) 的 `scope`、`suite`、`bitstream_sha256` 识别范围和版本。[报告索引](../../../evaluation/npu/v2/reports/README.md) 列出全部原始数据。

## 1. 实际覆盖

| 同一 A+B 位流的测试 | C + BL4 RTL + FPGA | FPGA 回读 | 检查重点 |
|---|---:|---:|---|
| [整图](espdl_ab_compare_zh.md) | 33 包 | 1,215,560 B | 17 份 P4、16 份 S3，核对全部输出头 |
| [主机协同](espdl_ab_all_zh.md) | 284 包 | 13,315,636 B | YOLO26、YOLO11、其他视觉、TDNN 各 110、97、67、10 包 |
| [扩展](../../../evaluation/npu/v2/reports/v2_native.csv) | 34 例 | 18,360 B | 新指令的定向用例 |
| [兼容](../../../evaluation/npu/v2/reports/v2_ab_compat.csv) | 55 例 | 35,380 B | 既有计算路径 |
| [异常](../../../evaluation/npu/v2/reports/v2_ab_invalid.csv) | 28 例 | 8 B | 核对异常状态、位置及出错前的 DMA |

每个包的 DV 对照中间结果，FPGA 回读指定输出。分段回读含段间张量。主机协同的 [C 模型优先下放](espdl_native_zh.md) 与串口实测分工不同，前者覆盖的节点数不能用来解释后者的耗时。表中每份模型使用固定样本，只证明所测输入的一致性。

## 2. 五模型周期

P7 五网和 ESP-DL 使用不同模型包，不能按同名模型拼接周期。P7 的 17 份输入每份上板三次，比较基准是 [Vela 对 U55-32 Deep / High End 的估算](../../../evaluation/npu/reports/npu_p7_summary.csv)。这些记录来自更早的 RTL。

| 历史版本 | 实测与归档 |
|---|---|
| [joint01](../../../evaluation/npu/v2/reports/v2_full.csv) | 首版 247 例，235 正常、12 预期异常。15 个边界、3 个静态 ONNX、52 个窗口与融合、68 个定向图样本、104 个 v1 算子、5 个模型。DV 核对 18,602,192 B，板端 954,444 B |
| [bench01](../../../evaluation/npu/v2/reports/v2_benchmark_summary.csv) | 初版五网均未达 Deep 或 High End，MobileNetV2 实板均值 29,971,447 拍 |
| [计算流水](overlap_zh.md) → [紧凑缓存](compact_zh.md) | 后续五网实测均通过当时门槛。P7 五网在当前 A+B 的周期需重新测量 |

[同一批 104 个 v1 算子](../../../evaluation/npu/v2/reports/v1_baseline.csv) 迁移到首版 v2 后，输出及 DMA 字数一致。指令从 15,104 B 减至 9,060 B，实板总周期从 21,404,205 增至 21,407,540。

## 3. 判定规则

1. [打包与审计](../../../dv/npu/v2/suite.py) 固定输入、参数、命令、期望输出和源码摘要。每次使用相同的包，板上复用驻留数据时检查 CRC。
2. [C 模型](c_model_zh.md) 每次发射后记录快照。测试台检查参考输出、状态、索引和 DMA 字数。C 模型不提供执行周期。[MobileNetV2 实例](mobilenetv2_zh.md)展示如何复现快照并核对周期。
3. [BL4 RTL 测试台](../../../dv/npu/v2/tb_stream.cpp) 逐次对照写回结果，结束时比较完整 8 MiB 镜像。成功时还检查 PC 和 `cycles = fetch + exec + 已完成启动数`。
4. [板测](../../../dv/npu/v2/regression.ps1) 核对 UART 记录、状态、索引、DMA 和回读结果。正常完成状态为 2。非法流按预期错误码判定，部分访问出错前允许已发生的 DMA。
5. DV 与板端周期分别报告。实测按从启动到结束的 NPU 计数，包含取指、执行与等待，排除主机准备和 UART 传输。54 MHz 耗时为 `board_cycles / 54000` 毫秒。分段周期之和只反映板上部分。

## 4. FPGA 实现

[A+B 布局布线数据](../../../evaluation/npu/v2/reports/v2_ab_resources.csv) 对应位流摘要前缀 `58c56e6b9ec4`。SoC 用 20,519 Logic、6,831 个寄存器、10,350 CLS、30 BSRAM、126 RAM16 和 20.75 DSP。NPU / CPU 运行在 54 / 27 MHz，静态 Fmax 分别为 54.010 / 36.180 MHz，最小 setup / hold 裕量 +0.004 / +0.227 ns。

[NPU 层级](architecture_zh.md) 按整块和全部寄存器计费，`13 × 2304 + 102 × 8 + 4704 / 8 = 31,356 B`，距 32,000 B 上限还有 644 B。早期 [v2_fpga.csv](../../../evaluation/npu/v2/reports/v2_fpga.csv) 的 46 块整机 BSRAM 对应首版。

## 5. 在本机复现

在仓库根目录安装 [ESP-DL 依赖](../../../tools/tinynpu/v2/espdl/requirements.txt)。以下命令只读归档，无需连接开发板。第一条覆盖扩展、兼容、异常和 YOLO26，第二条核对纯 NPU，第三条汇总全量覆盖，三者范围有重叠。

```bash
python -B -m dv.npu.v2.native_gate
python -B -m evaluation.npu.v2.espdl.pure --check
python -B -m evaluation.npu.v2.espdl.ab_coverage --check
```

要重跑三端，先按 [SDK](../../../sdk/README.md) 准备 WSL Ubuntu2204、Verilator、GCC、RISC-V 工具链和 Gowin。最小边界套件无需模型缓存，在 WSL 中运行。

```bash
python3 -B -m dv.npu.v2.suite prepare boundary v2_smoke_check
bash dv/npu/v2/run.sh v2_smoke_check
```

然后在 PowerShell 中将 COM27 换成实际串口，释放 UART 和 JTAG。以下命令重新构建并替换板上 SRAM 配置及 SDRAM 内容，Flash 保持不变。

```powershell
.\dv\npu\v2\regression.ps1 -Suite v2_smoke_check -Port COM27 -Rebuild -ResumeAfterDV
```

省略 `-ResumeAfterDV` 会先跑 C 和 RTL。使用新的套件名以保留既有报告，原始数据在 `work/p1/<套件>/board-npu_v2-<标识>/`。完整模型示例见 [MobileNetV2](mobilenetv2_zh.md)。
