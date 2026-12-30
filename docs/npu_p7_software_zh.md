# TinyNPU P7 纯软件优化与 FPGA 实测

[文档总览](npu_index_zh.md) · [编译器使用](npu_toolchain_zh.md) · [P6 硬件](npu_p6_windows_zh.md) · [整网结果](../evaluation/npu/reports/npu_p7_summary.csv) · [逐项配对](../evaluation/npu/reports/npu_p7_pairs.csv) · [逐次读数](../evaluation/npu/reports/npu_p7_board.csv) · [串口日志](../evaluation/npu/reports/npu_p7_board_uart.txt)

P7 使用编译目标 `p2_p7`，沿用 **`-P2 p6` 位流、原 22 个操作码、64 B 描述符和 C 模型**。本次没有改动 P6 RTL，也没有减小 Ibex SRAM。最大的整网收益来自 KWS 输入重排，其次是 ResNet8 残差调度。VWW 的程序未变。MobileNetV2 和 EfficientNet-Lite0 的净收益均低于 1%。

## 1. 同一位流的新旧程序

Tang Nano 20K，NPU 54 MHz，Ibex 27 MHz，外部 BL4 SDRAM。每个视觉模型用三张图片，各版各执行两次。KWS 五个量化 MFCC 输入，各版各三次。表中为 NPU 硬件周期均值，显示到整拍。时间包含取指、计算、访存等待和写回，排除 UART、主机转换、输入打包及 CPU 调度。

| 网络 | 同板基线 → P7 指令 | 基线周期 | P7 周期 | P7 时间 | 周期变化 | 减少 DMA 字节 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VWW | 30 → 30 | 945,731 | 945,732 | 17.514 ms | 持平 | 0 |
| ResNet8 | 17 → 14 | 910,409 | 883,310 | 16.358 ms | −2.98% | 57,344 |
| MobileNetV2 | 56 → 63 | 30,194,929 | 29,970,216 | 555.004 ms | −0.74% | −181,888 |
| EfficientNet-Lite0 | 61 → 59 | 33,984,692 | 33,899,647 | 627.771 ms | −0.25% | 213,248 |
| KWS | 12 → 12 | 399,336 | 332,787 | 6.163 ms | −16.67% | 19,840 |

视觉模型的同板基线使用仓库的原始公开模型包，KWS 基线使用 P6 纯 NPU 程序。P6 已有的 16 条 ResNet8 单处融合程序也用相同的 FudanPed00001 输入复测两次，平均 895,755.5 拍。P7 在该输入为 883,327 拍，较这版少 **1.39%**。表中 2.98% 使用 17 条原程序为基准。

- **MobileNetV2** 拆开七处原有的 PW + ADD，使下一组权重预取重新生效。虽然多了 181,888 B 逻辑 DMA，净周期仍下降约 22.5 万拍。
- **EfficientNet-Lite0** 只融合两处。首图增加了强制融合的对照。全部九处都融合可减到 52 条，实测约 3,435 万拍，反而慢于原程序。减少指令、减少访问和减少时延必须分别验证。
- **VWW** 的两版命令逐字节相同。六次 P7 结果范围为 945,730–945,736 拍，均值的一拍差处于重复波动内。

## 2. 历史与 U55 对照

### 相同输入的历史记录

[历史数据](../evaluation/npu/reports/npu_p7_history.csv)固定为 FudanPed00001，逐项核对最终输出 CRC32。下表单位为千拍，P6 基线列取本次同板运行原程序。历史 P6 曾单独测试 ResNet8 优化版，该记录另列在 CSV。跨版本变化包含硬件差异。

| 模型 | P0 | P1 | P2 | P3 | P4 | P5 | P6 基线 | P7 | P7 相对 P0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VWW | 1,113.7 | 952.6 | 952.6 | 945.7 | 945.7 | 945.9 | 945.7 | 945.7 | −15.08% |
| ResNet8 | 1,420.8 | 1,122.5 | 1,122.5 | 1,119.3 | 910.4 | 910.5 | 910.4 | 883.3 | −37.83% |
| MobileNetV2 | 33,616.0 | 30,946.9 | 30,946.9 | 30,914.1 | 30,914.1 | 30,915.5 | 30,194.9 | 29,970.2 | −10.85% |
| EfficientNet-Lite0 | 38,884.2 | 34,018.2 | 34,018.2 | 33,984.7 | 33,984.7 | 33,986.8 | 33,984.7 | 33,899.6 | −12.82% |

### 相同原始模型，U55-32 Vela 估计

复用[公开模型及版本指纹](../evaluation/npu/reports/npu_u55_public_vela_summary.json)和 [Vela 5.3.0 的两组 U55-32 结果](../evaluation/npu/reports/npu_u55_32_efficiency.csv)。Deep 参考系统 200 MHz，High End 500 MHz，均为 Shared SRAM、Performance。有效 MAC 只累计原图 Conv、DW、FC，除以实测周期后再除以 32 得峰值百分比。两侧的内存、频率和执行环境不同。

| 模型 | P7 有效 MAC/拍 | P7 峰值占比 | Deep 估计周期 | High End 估计周期 | P7 / Deep | P7 / High End |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VWW | 7.92 | 24.75% | 688,201 | 683,885 | 1.37× | 1.38× |
| ResNet8 | 14.15 | 44.23% | 706,123 | 705,230 | 1.25× | 1.25× |
| MobileNetV2 | 10.04 | 31.36% | 24,603,652 | 22,962,140 | 1.22× | 1.31× |
| EfficientNet-Lite0 | 11.36 | 35.51% | 30,327,896 | 28,644,550 | 1.12× | 1.18× |
| KWS | 7.98 | 24.95% | 251,647 | 250,306 | 1.32× | 1.33× |

这里的比较只说明完成同一原始工作量的周期差距。KWS 从已量化特征开始，软件重排单列。未实测 U55-32 芯片，不能据此换算相同芯片工艺下的速度或能效。

### 厂商公开的 U55 实机数据

| 出处 | 平台与配置 | 任务 | 公开测量 |
| --- | --- | --- | ---: |
| [Renesas 模型库](https://github.com/renesas/ruhmi-model-zoo/blob/main/vision/image_classification/mobilenetv2/README.md) | [RA8P1，U55-256](https://www.renesas.com/en/document/mah/ra8p1-group-users-manual-hardware?language=en&r=25568281#page=75)，500 MHz，权重位于外部 SDRAM，激活位于内部 SRAM | Keras MobileNetV2 1.0，224×224，仅 AI 推理 | 15.824 ms |
| [Alif 厂商测量表](https://alifsemi.com/faster-ai-mcu-inferencing-low-power-consumption/) | 高性能子系统，U55-256，400 MHz | INT8 MobileNet V2，224×224 | 20.1 ms |
| [Alif 厂商测量表](https://alifsemi.com/faster-ai-mcu-inferencing-low-power-consumption/) | U55-128，160 MHz / U55-256，400 MHz | MicroNet Medium 关键词识别 | 15.9 / 6.8 ms |

这些数据给出实际产品上的时延范围。两种 MobileNetV2 公开测量与本次 TinyNPU 的 555.004 ms 使用不同处理器、MAC 数、模型包和存储条件。MicroNet Medium 与本仓库的 DS-CNN 模型也不同。这里不将厂商数字当作同模型 U55-32 测量，也不据此报告倍速。

## 3. KWS 输入与 CPU 打包

10×4 步长 2 的单通道入口原来以四个物理通道承载一个有效值。P7 将相邻两行两列按左上、右上、左下、右下顺序打包成一个字。奇数补边像素在软件填入输入零点，其余整对补边交给硬件。对应的权重坐标一起变换。

| 项目 | P6 | P7 |
| --- | ---: | ---: |
| 物理输入 | 49×10×4 | 25×6×4 |
| 输入字节 | 1,960 | 600 |
| 首层卷积 | 10×4，步长 2 | 5×2，步长 1 |
| 首层 INT8 权重 | 10,240 B | 2,560 B |
| 全网参数 | 37,776 B | 30,096 B |
| Ibex 单独打包均值 | 296.148 µs | 149.140 µs |
| 提交到完成平均时间 | 7.404 ms | 6.171 ms |
| 两段均值之和 | 7.700 ms | 6.320 ms |

[打包程序](../dv/p7_pack.c)使用相同 490 B 的已量化 MFCC 输入，在 27 MHz Ibex 上从 SDRAM 读、向 SDRAM 写。五个输入各十轮交替执行两条路径，共 50 对，校验 128,000 B。测量排除串口、构造输入和结果校验。打包单项减少 49.64%。[打包计数](../evaluation/npu/reports/npu_p7_pack.csv)和[固件日志](../evaluation/npu/reports/npu_p7_pack_uart.txt)独立于 NPU 计时。**两段均值相加估算减少 17.92%，并非单次连续测量**。不包含从音频生成 MFCC 的时间。

[历史 P4 混合路径](npu_p6_windows_zh.md)从提交到完成约 15.341 ms，P6 去掉了 CPU 展窗，P7 进一步减少空通道计算。五个输入的 60 个保留张量与 P6 都逐字节相同。单独的随机首层对照 `kws1` 在 [EW 补齐测试](../evaluation/npu/reports/npu_p7_board.csv)中为 105,989 拍，使用 P7 输入重排后为 39,474 拍，少 62.76%。该数字只针对首层。

## 4. 编译器与微图

### 组合图与边界覆盖

- [34 张 ONNX 小图](../evaluation/npu/reports/npu_p7_graphs.csv)从 P6 的 27/34 增至 P7 的 34/34。两组校准输入共 54 对既有输出、282,624 B 全部相同。两次使用相同校准样本的误差和余弦值仅供回归，无独立数据集准确率结论。
- 新增通道 ADD、行广播 ADD/MUL、空间门控 MUL、同形 SUB/MIN/MAX。MIN/MAX 前按需插入重量化 LUT。反向 SUB 采用 `q′ = −1 − q`、`z′ = −1 − z` 的精确反射表与 ADD，避开 −128 取负溢出。它仍有一次额外张量访问。59 个板测包括 7 张图、40 个二元右广播组合、7 个左广播 SUB、5 个不规则通道用例。
- [30 组边界](../evaluation/npu/reports/npu_p7_boundaries.csv)从 P6 的 10/30 增至 P7 默认的 17/30。对于三个需要 16 倍权重的 DW 变换，显式使用 `--max-weight-expansion 16` 后共 20/30 通过。预算针对补齐前的逻辑权重，不保证 SDRAM 总量。剩余限制包括超长窗口、内积溢出、步长 3、补边 8 和单维超过 224。另有 6 个对照，其中步长 4 和膨胀 4 的普通卷积与 DW 共 4 个通过。所有 24 个可执行边界或对照均已上板。定向用例通过率不代表网络支持率。
- [48 组常规窗口](../evaluation/npu/reports/npu_p7_windows.csv)的指令、参数与 P6 相同。本次普通卷积合计 1,708,719 拍，DW 254,508 拍，各为 U55-32 High End 估计值的 2.19 和 0.65 倍。较历史 P6 共多 24 拍，未观察到基础算子整体加速。7×7 普通卷积残差的融合版为 307,163 拍，P7 选择拆分，实测 294,392 拍，少 4.16%。7×7 DW 仍选择融合。

### 消除中间张量

[视图与激活对照](../evaluation/npu/reports/npu_p7_pairs.csv)使用固定兼容量化域，每个配置测一次。共享 LUT 按无符号字节索引逐项合成。量化不兼容、输出仍可见、通道视图与残差字段冲突或槽容量不足时保留必要的中间结果。

| 子图 | 描述符 | 板测周期 | 变化 |
| --- | ---: | ---: | ---: |
| 双 DW → Concat | 3 → 2 | 60,316 → 27,182 | −54.93% |
| 普通卷积和 DW → Concat | 3 → 2 | 84,431 → 51,297 | −39.24% |
| PW → Slice → DW | 3 → 2 | 51,439 → 34,851 | −32.25% |
| PW → Split → 双 DW → Concat | 6 → 3 | 114,737 → 48,425 | −57.79% |
| PW → Q4.4 SiLU | 2 → 1 | 36,528 → 11,652 | −68.10% |
| PW → LUT → LUT | 3 → 2 | 62,206 → 36,528 | −41.28% |

ped035 用一个合成输入和三张照片，逐次读取三个检测头。原始 128 条程序平均 11,431,260 拍，P7 自动合并 29 处 SiLU 和 4 处拼接，95 条程序平均 10,716,542 拍，少 6.25%，每次少搬 297,920 B。已有的 P5 手工 95 条程序在同一位流上平均 10,716,538 拍。**此处的收益是实现自动生成，和此前手工方案的速度基本相同。** 未计入 CPU 检测框解码、NMS 或图像预处理。

## 5. 软件入口与约束

```bash
python -m tools.tinynpu compile input.onnx --target p2_p7 \
  --calibration calibration.npy --validation validation.npy --out work/p1/my_p7
python -m tools.tinynpu verify work/p1/my_p7
```

- [ONNX 前端](../tools/tinynpu/lower.py)和[后端校验](../tools/tinynpu/backend.py)保留逻辑通道数，并对 MAC 不使用的输入通道逐采样点检查零权重。EW 要求至少一个动态输入有完整形状，两路同秩。图内的任意转置、动态矩阵乘、任意归约和宽位中间结果仍有限制。
- [窗口改写](../tools/tinynpu/p7_windows.py)复用膨胀率 1 或 2，必要时在权重中插零。两轴步长 4 可拆为步长 2 的卷积和 1×1 步长 2 的采样。分组展开默认限制为 6 倍。两端 FP32 检查使用同一 ORT 优化级别，避免不相干的内核重排影响长内积比较。
- [单通道打包](../tools/tinynpu/p7_input.py)适用于输入独占、核的两个边长为偶数、步长均为 2、无膨胀的普通卷积入口。应用应检查 `manifest.json` 的 `input.layout`，使用 [quantize_input](../tools/tinynpu/pipeline.py) 的 `layout` 参数打包，或直接使用生成的样本。
- [残差调度](../tools/tinynpu/p7_schedule.py)比较跳过中间写读的收益和丢失权重预取的开销。检查两路单消费者、输出存活和槽可分配性。`--no-fuse-residual` 可禁用。旧单输出分类包的 `optimize_commands` 还可拆开已融合而代价较高的残差。[17 组 BL4 标定](../evaluation/npu/reports/npu_p7_cost.csv)均选中低周期方案，样本用于建立规则，不代表未知模型上的命中率。
- [视图与 LUT](../tools/tinynpu/p7_view.py)在分配后跟踪不同写入版本，固定外部输出地址，检查整个父张量的存活区间。VIEW 的逐层跟踪保存父张量，DMA 只计实际写入的通道。P7 编译目标仍要求纯 NPU 包。公开模型使用已有静态转换包，另经 [分类排程](../dv/p7_models.py)、[检测图处理](../dv/p7_view.py)或 [KWS 重排](../dv/p7_kws.py)执行，和通用 ONNX 入口分别验证。

## 6. 复现与原始数据

正式板测使用 P6 SRAM 临时配置，无 Flash 写入。位流 SHA-256 为 `b3552a5c93327d85deee64584988f1922fc23a4542192b82b19d774bb62ed90b`。按[原布局布线报告](../evaluation/npu/reports/npu_p6_resources.csv)，整机 Logic 19,064，LUT 14,870，寄存器 6,817，CLS 10,028，BSRAM 46/46，DSP 18.75，Ibex SRAM 32 KiB。因使用同一位流，这些资源相对 P6 均无变化。原有 PR1014 通用布线告警和 +0.105 ns 的最小 setup 裕量也未改变。

| 实板套件 | NPU 执行数 | 读回 B |
| --- | ---: | ---: |
| 四个视觉分类模型，含额外排程对照 | 52 | 26,264 |
| KWS | 30 | 360 |
| 视图、LUT 和 ped035 | 24 | 320,688 |
| 逐元素、门控和通道尾部 | 59 | 75,364 |
| 常规窗口、残差和边界 | 76 | 380,288 |
| 合计 | **241** | **802,964** |

八个套件均通过。校验每次命令、输入、权重上传 CRC、最终输出字节、状态、频率、DMA 字数、周期分解和 FreeRTOS 心跳。正式测试无 CRC 重传。逐层输出在 C 与 RTL 比对，FPGA 只读回保留的输出头。独立的 Ibex 打包测量未重复计入。未测全部数据集精度、芯片功耗或持续温度稳定性。

本轮先完成八个 NPU 套件，再测 Ibex 打包。两段日志均已完整保存。最后另行尝试恢复常规测试固件，JTAG 报告 P6 SRAM 配置成功，但 COM27 未再应答加载握手，未能确认恢复后的 FreeRTOS 心跳。恢复尝试没有计入性能样本，全程没有写 Flash。

### 仿真和上板

依赖见[模型工具链](npu_toolchain_zh.md)。仅跑软件和微图 RTL 时使用 `bash dv/run_p7.sh`。完整模式还需按 [P6 模型准备](npu_p6_windows_zh.md)生成 `work/p6/kws`、`work/p6/resnet`，保留 [P5 检测输入](npu_p5_ew_zh.md)及 `work/p1/p2_public` 的四个视觉模型各三张图。使用 Linux 或 WSL，在仓库根目录运行。

```bash
export TN_PY=/path/to/onnx-env/bin/python
bash dv/run_p7.sh --models
```

[脚本](../dv/run_p7.sh)汇集各专项测试。本次按模块运行并交叉核对。公开模型的首张图每模型三套指令同时做 BL4 RTL 检查，其余图片走 C 和板测。上板需选择实际串口，程序覆盖测试 SDRAM。为便于最后停在常规固件，可先运行独立打包测试，再运行八组 NPU 测试。

```powershell
.\dv\p7_pack.ps1 -Port COM27
foreach ($suite in 'p7_resnet8','p7_vww','p7_mbv2','p7_lite0') {
    .\sdk\yolo-board.ps1 -Port COM27 -P2 p6 -Suite $suite -Repeat 2
}
.\sdk\yolo-board.ps1 -Port COM27 -P2 p6 -Suite p7_kws -Repeat 3
foreach ($suite in 'p7_view','p7_ew','p7_windows') {
    .\sdk\yolo-board.ps1 -Port COM27 -P2 p6 -Suite $suite
}
```

在仓库根目录使用同一批已生成的包和固件校验原始读回文件并生成报告。

```bash
"$TN_PY" -B -m dv.p7_board
python3 -B -m dv.p7_pack --check
python3 -B -m evaluation.npu.u55.p7_report
```

[板测检查](../dv/p7_board.py)输出 `work/p7/board/runs.csv` 和 `uart.txt`。[对比脚本](../evaluation/npu/u55/p7_report.py)从这些文件与既有历史报告生成同目录的 `summary.csv`、`history.csv`、`pairs.csv` 和 `windows.csv`。另见[打包计数](../evaluation/npu/reports/npu_p7_pack.csv)、[自动编译 34 图](../evaluation/npu/reports/npu_p7_graphs.csv)、[边界拒绝原因](../evaluation/npu/reports/npu_p7_boundaries.csv)和[公开模型校验](../evaluation/npu/reports/npu_p7_models.csv)。
