# TinyNPU v2.0 三端验证基线

本文保存引入计算流水之前的位流、回归和周期。后续结果见[流水优化与 FPGA 实测](overlap_zh.md)和[紧凑缓存及量化验证](compact_zh.md)。

**首批功能回归 247/247 通过**。其中 235 组成功完成，12 组返回预期错误。板卡为 Tang Nano 20K，GW2AR-18C，串口 COM27。开发分支 `feature/npu-v2` 从 `10052ef` 和当时的本地工作区开始。每次上板通过 JTAG 加载 FPGA SRAM、经 UART 加载测试固件并写入 SDRAM，未改写 Flash。测试结束收到 FreeRTOS 心跳。

[逐例数据](../../../evaluation/npu/v2/reports/v2_full.csv) · [C Model 和 DV 日志](../../../evaluation/npu/v2/reports/v2_full_dv.txt) · [输入和模拟结果摘要](../../../evaluation/npu/v2/reports/v2_full_simulated.json) · [实板日志](../../../evaluation/npu/v2/reports/v2_full_uart.txt)

## 1. 实际覆盖

| 用例 | 数量 | C 与 RTL 逐张量核对 B | 实板读回 B | 内容 |
| --- | ---: | ---: | ---: | --- |
| 命令流边界 | 15 | 8,208 | 24 | 跨块 SET32、状态清零、16,384 字和 1,024 次启动上限、截断、非法地址、版本错误、出错后恢复 |
| 静态 ONNX 编译 | 3 | 1,788 | 24 | 同一分类器的三个验证输入，重新校准、量化、优化并生成 v2 包 |
| 窗口与融合 | 52 | 157,952 | 149,760 | 48 组窗口与 4 组残差融合对照 |
| 定向 ONNX 图 | 68 | 802,944 | 339,968 | 34 张图，每张两个样本 |
| v1 操作语义 | 104 | 3,617,060 | 462,636 | 22 个操作码，236 次启动，含多输出图 |
| 五个公开模型 | 5 | 14,014,240 | 2,032 | 每个模型第一个 P7 输入，包含最终 Softmax |
| **合计** | **247** | **18,602,192** | **954,444** | 同一 v2.0 位流，运行标识 `joint01` |

除直接编译的分类器、手写边界流以外，命令由 P6/P7 现有用例转码。每条正常流反解出的描述符与原始字节一致。v1 迁移后另在原 P6 位流上复测 [104 个用例](../../../evaluation/npu/v2/reports/v1_baseline.csv)，见 [v1 串口日志](../../../evaluation/npu/v2/reports/v1_baseline_uart.txt)。迁移前后的对应 RTL 张量字节数、周期及读写统计相同。v1 与 v2 的 104 份实板输出逐字节相同，DMA 读写字数保持一致。

这 104 组的命令从 15,104 B 减至 9,060 B，减少 40.02%。实板总周期从 21,404,205 升至 21,407,540，增加 0.016%。目前取指、译码、启动及执行仍然串行，命令压缩尚未转化为整网加速。

## 2. 五模型周期

追加回归 `bench01` 用 P7 的全部 17 份输入，每份经过一次 C 和 BL4 DV，再上板运行三次。**51/51 次通过**，共读回 18,360 B。首批 247 组中的五个单样本与这批有重合，未计入本表。v1 取同一批输入的历史板测均值，视觉模型每份两次，KWS 每份三次。通过 [比较脚本](../../../dv/npu/v2/compare.py)逐样本核对反解描述符 SHA-256、输入和输出 CRC32、启动数、输出长度、数据 DMA 计数及频率。

| 模型 | 板测次数 | v1 周期 | v2 DV 周期 | v2 FPGA 周期 | 实板最小～最大 | v2 / Deep | v2 / High End |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VWW | 9 | 945,732 | 945,868 | 945,866 | 945,863～945,872 | 1.374 | 1.383 |
| ResNet8 | 9 | 883,310 | 883,663 | 883,687 | 883,644～883,720 | 1.251 | 1.253 |
| MobileNetV2 | 9 | 29,970,216 | 29,971,447 | 29,971,447 | 29,971,441～29,971,452 | 1.218 | 1.305 |
| EfficientNet-Lite0 | 9 | 33,899,647 | 33,900,851 | 33,900,848 | 33,900,843～33,900,853 | 1.118 | 1.184 |
| DS-CNN KWS | 15 | 332,787 | 332,834 | 332,839 | 332,784～332,879 | 1.323 | 1.330 |

周期为任务启动至写回和结束，含命令取指、译码和 Softmax，排除主机上传和 CPU 侧输入准备。表中均值取整，比较使用未取整数据。分母采用 [Arm Vela 5.3.0 对 U55-32 的估算](../../../evaluation/npu/reports/npu_p7_summary.csv)，未使用 U55 硬件计数器。五模型相对 Deep、High End 的几何平均比值分别为 1.254 和 1.289，两个门槛均为 **0/5 达标**。当前 v2.0 相对 v1 的实板周期增加 0.004%～0.043%。这些样本只核验回归一致性，无法替代独立验证集精度。

[五模型汇总](../../../evaluation/npu/v2/reports/v2_benchmark_summary.csv) · [51 次明细](../../../evaluation/npu/v2/reports/v2_benchmark.csv) · [模拟摘要](../../../evaluation/npu/v2/reports/v2_benchmark_simulated.json) · [C 和 DV 日志](../../../evaluation/npu/v2/reports/v2_benchmark_dv.txt) · [UART 日志](../../../evaluation/npu/v2/reports/v2_benchmark_uart.txt)

## 3. 判定规则

1. [用例准备](../../../dv/npu/v2/suite.py)检查包类型、命令区、长度、CRC32、启动数及转换结果。相邻样本复用常量时，C 和 DV 仍按完整输入初始化每个用例，板端对驻留数据复查 CRC，损坏时重新传输。
2. [C11 模型](../../../tools/tinynpu/v2/cmodel/tn2_model.c)从命令流逐条解码。每次启动保留输出快照，核对最终参考文件、状态、索引和预期读写量。当前整数内核与 v1 共享，完整独立的 v2 算子参考仍待开发。
3. [Verilator 测试台](../../../dv/npu/v2/tb_stream.cpp)运行带 BL4 和 SDRAM 引脚模型的 RTL。每次启动完成即比对输出张量，结束时逐字节比对完整 8 MiB 内存镜像，并核对状态、索引及 DMA。出错前完成的写回也要匹配。成功用例还核对 PC 和周期计数恒等式。
4. [板测](../../../sdk/yolo-board.ps1)要求同一份模拟记录，检查 ABI 和提交字数。实板回读指定输出头并与参考字节比较，检查完成或错误状态、索引、读写量、时钟和心跳。无已完成输出的错误用例检查状态、位置和 DMA 计数。板端未回读全部中间张量或整个 SDRAM。
5. 审计复核源码、输入、参考及 DV 文件摘要，逐项比较 UART 记录、板端 JSON、输出原始字节和 DV 统计。真实 SDRAM 刷新相位和 CPU 访问会影响周期，因此独立报告 DV 和板端周期。软件单测和架构推演只作辅助检查，不计入三端通过数。

## 4. FPGA 实现

以下资源和时序取自本轮[布局布线数据](../../../evaluation/npu/v2/reports/v2_fpga.csv)。两批 v2 测试使用同一份位流、固件和相同的 RTL 与 C 源码摘要。

| 项目 | Gowin V1.9.11.03 Education 结果 |
| --- | --- |
| 逻辑 / 寄存器 / CLS | 19,285 / 20,736，6,863 / 15,915，10,108 / 10,368 |
| BSRAM / SSRAM (RAM16) / DSP | 整机 46 / 46，86，18.75 / 24。综合层级中 NPU 占用 29 块 BSRAM |
| MAC 阵列 | 32 个 MULT9X9 和 32 个 PADD9 |
| NPU 与 SDRAM / CPU | 约束 54 / 27 MHz，布局布线报告 Fmax 54.068 / 33.719 MHz |
| 最小 setup / hold 裕量 | +0.024 / +0.213 ns。保留 PR1014 警告，`clk_27m_d` 使用通用布线 |
| 位流 SHA-256 | `67e1a84eb8ae502f615ea9d06ea0d3b49f346d5ccfdcf9b9d6c52fdbca398712` |
| tn2test 固件 SHA-256 | `7e36ce719baa32159376f8f0004c9964a709fe3f8de7c407faa9c4140a21b53a` |

v2.0 仍保留 v1 执行核心的主要数组 55,968 B，另有 64 B 命令缓冲和队列等。当前 **NPU 本地存储超过 32,000 B**。片上资源接近器件上限，后续优先替换重复行存储并验证分库，再增加预取和流水。候选容量与周期见[架构模型](performance_zh.md)。

## 5. 在本机复现

以下命令均从仓库根目录执行。使用 Windows PowerShell、WSL `Ubuntu2204`、Gowin、RISC-V GCC、宿主 C/C++ 编译器和 Verilator。v1 保持 `fpga/npu/` 构建目录，v2 使用同级 `fpga/npu_v2/`，沿用 TCL 和 ROM 的相对路径。v1 和 v2 共享 SoC、内存控制器与测试装载器，每次只选择一个版本。

**已有完整 P7 工作区时**，确认存在 `work/p1/tn_model_p7`、`work/p1/p6_onnx`、`work/p7/latest_graphs.txt` 和五个 `work/p1/p7_<模型>`。缺数据时先按 [v1 验证指南第 3 节](../v1/npu_verification_zh.md)准备公开模型并运行 `run_p6.sh --models` 和 `run_p7.sh --models`。若缺窗口包，可在 WSL 用以下命令补齐。

```bash
"$TN_PY" -B -m dv.p6_board --prepare --onnx "$(cat work/p6/onnx/latest.txt)"
```

**生成用例**时用新的套件名，`TN_PY` 指向安装了 [ONNX 依赖](../../../tools/tinynpu/v1/requirements.txt)的解释器。

```bash
export TN_PY="$HOME/miniconda3/envs/llm/bin/python"
bash dv/npu/v2/prepare.sh v2_check
python3 -B -m dv.npu.v2.suite prepare benchmark v2_models_check
```

**运行三端验证**时保持 JTAG 和 UART 空闲。以下 PowerShell 命令会替换板上运行中的 SRAM 配置及 SDRAM 内容。首次构建或 RTL 变更时使用 `-Rebuild`。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File dv/npu/v2/regression.ps1 -Suite v2_check -Port COM27 -Rebuild
powershell.exe -NoProfile -ExecutionPolicy Bypass -File dv/npu/v2/regression.ps1 -Suite v2_models_check -Port COM27 -Repeat 3
wsl.exe -d Ubuntu2204 -- python3 -B -m dv.npu.v2.compare v2_models_check
```

只排查仿真或在 FPGA 中断后续跑时可分开执行。先在 WSL 运行 `bash dv/npu/v2/run.sh v2_check`，之后在 PowerShell 调用同一回归入口并加 `-ResumeAfterDV` 和未用过的 `-RunTag`。缺少模拟结果或摘要不符时拒绝上板。各次原始数据位于 `work/p1/<套件>/board-npu_v2-<标识>/`。通过后将 CSV、模拟摘要和串口记录保存到 `evaluation/npu/v2/reports/`，同名套件报告保留最近一次审计结果。

**最小边界回归**只需在 WSL 执行 `python3 -B -m dv.npu.v2.suite prepare boundary v2_smoke_check`，再把三端脚本的 `-Suite` 换成 `v2_smoke_check`。它不依赖完整模型缓存。本机用这条流程从头复跑了 [15 组边界用例](../../../evaluation/npu/v2/reports/v2_smoke.csv)，[板端日志](../../../evaluation/npu/v2/reports/v2_smoke_uart.txt)显示最后一次异常恢复后裁剪输出正确，随后收到心跳。该复跑与首批边界用例重合。
