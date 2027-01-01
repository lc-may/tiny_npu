# 公开 Ethos-U55 模型移植与 TinyNPU FPGA 验证

五个公开模型共用 [SDK 移植应用](../../../sdk/app/u55_models/README.md)。本文记录原始模型、转换和精度核验。当前 P7 的整网周期与公开 U55 结果见[性能对比](npu_vs_u55_32_zh.md)，完整回归和输入准备见[验证流程](npu_verification_zh.md)。

## 1. 模型与目标平台

目标是将可由 Arm Ethos-U55 执行的公开预训练量化网络转换为 TinyNPU ABI v1 指令列表、权重和量化参数，并在 Tang Nano 20K 的 `-Npu` 硬件上执行。板上 CPU 为 Ibex RV32IMC（27 MHz），NPU 和 SDRAM 控制器为 54 MHz，可用 SDRAM 为 8 MiB。

| 模型 | 固定公开来源 | 输入形状（NHWC） | 输出类别 | 原 TFLite 节点数 |
| --- | --- | --- | ---: | ---: |
| VWW | [MLCommons Tiny](https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/training/visual_wake_words/trained_models/vww_96_int8.tflite) | 1×96×96×3 INT8 | 2 | 31 |
| ResNet8 | [MLCommons Tiny](https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/training/image_classification/trained_models/pretrainedResnet_quant.tflite) | 1×32×32×3 INT8 | 10 | 16 |
| DS-CNN KWS | [MLCommons Tiny](https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/training/keyword_spotting/trained_models/kws_ref_model.tflite) | 1×49×10×1 INT8 | 12 | 13 |
| TF2 MobileNetV2 1.0 | [Google Coral](https://github.com/google-coral/test_data/blob/104342d2d3480b3e66203073dac24f4e2dbb4c41/tf2_mobilenet_v2_1.0_224_ptq.tflite) | 1×224×224×3 UINT8 | 1001 | 68 |
| EfficientNet-Lite0 | [LiteRT Community / MediaPipe](https://huggingface.co/litert-community/MediaPipe-ImageClassifier-EfficientNet-Lite0/blob/a41ac2f251fb8f9e1f0d8cc12eea427d1c379cbc/efficientnet_lite0_int8.tflite) | 1×224×224×3 UINT8 | 1000 | 64 |

前四个模型通过 Git blob SHA-1 与文件长度校验，EfficientNet-Lite0 通过固定 SHA-256 校验。各模型的原始文件 SHA-256、来源路径和提交版本记录于 [Vela 编译明细](../../../evaluation/npu/reports/npu_u55_public_vela_summary.csv)。本次移植处于 INT8 PTQ 之后的部署阶段，直接复用已有量化网络的权重、bias、activation scale 和 zero point。

### Arm U55 兼容性验证

使用 Arm Vela 5.3.0、`ethos-u55-32`、`Ethos_U55_High_End_Embedded`、`Shared_Sram` 和 `Performance` 重新编译五个原始模型。每个生成的 TFLite 文件均实际包含 1 个 `ethos-u` custom op、0 个剩余 CPU 节点。编译结果复跑的二进制 SHA-256 一致。Vela 报告来自参考配置的编译器估算，本次任务的实体硬件测试使用 TinyNPU。

| 模型 | U55 NPU 子图 | U55 CPU 节点 | Vela 估算 SRAM（KiB） | Vela 估算 Flash（KiB） |
| --- | ---: | ---: | ---: | ---: |
| VWW | 1 | 0 | 72.73 | 75.14 |
| ResNet8 | 1 | 0 | 63.69 | 77.31 |
| KWS | 1 | 0 | 21.78 | 30.28 |
| MobileNetV2 | 1 | 0 | 1474.22 | 3385.38 |
| EfficientNet-Lite0 | 1 | 0 | 1474.22 | 4352.47 |

## 2. 转换与优化

```mermaid
flowchart TD
    A[固定版本原始量化 TFLite] --> B[Vela U55-32 编译及子图审计]
    A --> C[解析 FlatBuffer 算子、常量和量化参数]
    C --> D[形状与量化语义检查、等价变换和融合]
    D --> E[SDRAM 静态布局及 NHWC4 参数打包]
    E --> F[TinyNPU 描述符及板测 manifest]
    F --> G[C 整数参考与 BL4 RTL 比对]
    G --> H[UART 上传及 FPGA 推理]
    A --> I[LiteRT BUILTIN_REF]
    I --> J[最终分类概率对应比较]
    H --> J
```

TinyNPU 转换入口读取原始 TFLite FlatBuffer。Vela 负责独立兼容性核验，Vela 生成的 Ethos-U 命令流属于其自身 ABI。TinyNPU 使用自己的 64 字节描述符。四个视觉网络由 [public_board.py](../../../sdk/app/u55_models/tools/public_board.py)、[public_cnn.py](../../../sdk/app/u55_models/tools/public_cnn.py) 和 [vww.py](../../../sdk/app/u55_models/tools/vww.py) 实现静态 lowering，关键词网络由 [kws_board.py](../../../sdk/app/u55_models/tools/kws_board.py) 实现。应用源码、模型工具及操作步骤集中于 [sdk/app/u55_models](../../../sdk/app/u55_models/README.md)。

- 原 INT8 权重按每 4 个输出通道进行打包，bias 保留 INT32。每输出通道的 requant 乘数由 `input_scale × weight_scale / output_scale` 转换到硬件定点格式，并核对零点、取值范围和累加器范围。
- UINT8 视觉模型的首个量化转换使用代数等价的 `q_int8 = q_uint8 − 128`。最终 INT8 Softmax 输出转换回 UINT8 时执行 `q_uint8 = q_int8 + 128`。
- SAME_UPPER padding、ReLU/ReLU6 clamp、可融合的 PW+ADD、GAP、空间 stride 和 NHWC4 静态 tensor liveness 依据具体图映射。Reshape 仅改变视图时移除描述符。1×1、stride 2 的采样通过单位 DW 选择器再接 PW。1×1 空间、类别数未对齐的 PW 采用带尾部 mask 的 FC。
- EfficientNet-Lite0 的 5×5 depthwise 使用 `DW5`，部分参数放在第二常量区，使完整参数与中间张量同时放入 8 MiB SDRAM。
- 所有五个模型完整计算至原始 Softmax，使用 `TN_SOFTMAX` 和基于 logits scale 与 beta 生成的指数查找表。输出为 scale=1/256、zero point=−128 的 INT8 码，未对齐类别数按 4 通道打包并保留有效类别数。

### KWS 首层几何适配

输入为 `[1,49,10,1]` 的已量化 MFCC。原始卷积使用 10×4 核、步长 2，SAME_UPPER 补边为上 4、下 5、左 1、右 1。

- [P6 纯 NPU 路径](../../../dv/p6_kws.py)可直接用带窗口字段的 DENSE3。单通道输入按 NHWC4 补齐，首层权重占 10,240 B。
- [P7 路径](../../../dv/p7_kws.py)把相邻 2×2 输入打包为四通道，转换成 25×6×4 输入与 5×2、步长 1 的卷积，首层权重降至 2,560 B。其余 11 条指令继续在 NPU 执行。
- SDK 的原始 TFLite 示例保留两种兼容计划。每个输出位置展开为 40 个 tap，越界填输入零点 83，得到 `[1,25,5,40]`，再执行 40→64 的 PW。二者用来对照主机和 Ibex 执行输入展开的代价。

| 计划 | 输入上传 | 执行方式 |
| --- | ---: | --- |
| `u55_kws` | 5,000 B | 主机展开后，板上执行 12 条 NPU 描述符 |
| `u55_kws_hybrid` | 1,960 B | 490 B 原始量化 MFCC 按 NHWC4 打包，板上 CPU 执行通用 `TN_HYBRID_IM2COL`，随后执行相同的 12 条 NPU 计算 |

混合计划包含 2 个 stage、12 条 NPU 描述符，总长 960 B。原始特征从 `TN_A`（`0x30390000`）输入，CPU 把展开后的张量写入 `TN_B`（`0x304d0000`），NPU 在 A/B 两槽之间执行完整网络，最终 12 字节输出位于 `TN_B`。参数共 30,096 B，地址 `0x30000000`。CPU/NPU 交接由 TNHY Runtime 统一调度，见 [混合执行文档](npu_hybrid_zh.md)。原始输入特征、主机展开与板上展开的对应关系由独立 Python/C 参考和 RTL 验证。

## 3. 验证输入及数值比较方法

视觉网络使用三张公开 [Penn-Fudan Pedestrian](https://www.cis.upenn.edu/~jshi/ped_html/) 照片 `FudanPed00001`、`FudanPed00006` 和 `PennPed00002`。先做 224×224 双线性等比例 letterbox（灰度填充 114），再按各模型输入尺寸选择采样点、转换量化码与补齐通道。每个模型使用与 LiteRT 软件参考相同的有效输入量化码。

KWS 输入是来自公开 [EEMBC EnergyRunner `kws01`](https://github.com/eembc/energyrunner/tree/cf7c2f2634608a7c0ea7458ab7cb3379f2863424/datasets/kws01) 数据集的原始 490 字节 INT8 MFCC 特征，共五个样本（Stop、Left、Right、Up、On）。文件 Git blob SHA-1 与 MLCommons 原始标签表均经过核对。逐样本使用原模型 LiteRT `BUILTIN_REF` 执行对应比较。音频到 MFCC 属于模型输入特征提取，测试从量化 MFCC 开始。

验证分成两种比较。

- 实体 FPGA 输出与 TinyNPU 整数参考逐字节比较，包括 NHWC4 尾部，上传及读取 CRC、返回状态、指令计数和计时器均核对。
- TinyNPU 有效类别的 Softmax 码与原始 TFLite 模型 LiteRT `BUILTIN_REF` 输出比较。报告记录最大 LSB、平均 LSB、反量化绝对误差及 Top-1 预测对应情况。定点舍入、ADD 缩放及 Softmax 表的数值语义差异可能逐层积累。

照片和 MFCC 是固定小样本功能测试。模型任务的完整 CIFAR-10、VWW、ImageNet、Speech Commands 数据集准确率需要单独评估。

## 4. 原始移植应用的历史验证（2026-12-29）

当时使用 COM27、Gowin GW2AR-18C 和 `p2_full_pipe` SRAM 位流。板测脚本检查 32 个 PADD9、32 个 MULT9X9、SDRAM 信号、引脚及 Setup/Hold。通过 JTAG 配置位流，UART 以 500,000 baud 上传当时的 SDK 固件、模型参数、输入和指令列表。

**44 次实际推理全部通过**，共读取并校验 12,360 字节最终输出。全部状态码为 0，上传与回读 CRC、NPU 指令数、CPU stage 数、计时和 FreeRTOS 心跳均符合预期。三张照片每个视觉模型执行两次；五个 KWS 输入在主机展开与板上 IM2COL 两种部署方式中均执行两次。

| 模型/部署路径 | NPU 指令 | CPU stage | 参数（B） | 实测次数 | NPU 平均（ms） | CPU kernel 平均（ms） | Runtime 平均（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VWW | 30 | 0 | 242,528 | 6/6 | 25.755 | 0 | 25.764 |
| ResNet8 | 17 | 0 | 83,696 | 6/6 | 29.661 | 0 | 29.669 |
| MobileNetV2 | 56 | 0 | 3,692,624 | 6/6 | 794.950 | 0 | 794.958 |
| EfficientNet-Lite0 | 61 | 0 | 4,874,112 | 6/6 | 923.018 | 0 | 923.026 |
| KWS 主机 IM2COL | 12 | 0 | 30,096 | 10/10 | 8.200 | 0 | 8.208 |
| KWS 板上 CPU IM2COL | 12 | 1 | 30,096 | 10/10 | 8.200 | 8.955 | 17.256 |

NPU 时间来自 54 MHz NPU 周期计数器，Runtime 时间来自 27 MHz CPU timer。纯 NPU 路径从提交至等待结束，TNHY 路径包含 CPU kernel、NPU 与运行时调度。主机图像处理、主机 IM2COL、UART 上传和计划预检位于表中推理计时范围之外。KWS 两种路径的每个对应样本输出字节及 NPU DMA 计数完全一致，板上 CPU 展开把上传的数据量由 5,000 B 降到 1,960 B，并增加约 8.955 ms 的 CPU kernel 时间。

四个视觉模型的 12 组 fresh RTL 仿真逐字节核对中间张量共 41,959,512 B；KWS 两种路径共 10 组 RTL 仿真核对 745,880 B（含板上 CPU stage 对应的展开数据），均与独立 C 整数参考一致。44 次实体推理的 NPU 指令数及 DMA 读写字数与这些仿真记录一致。

### 与原始 TFLite 模型的输出对应

| 模型 | 不重复的输入数 | Top-1 对应 | 最大误差（LSB） | 平均误差（LSB） | 最大概率绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VWW | 3 | 3/3 | 1 | 0.333333 | 0.00390625 |
| ResNet8 | 3 | 3/3 | 23 | 2.933333 | 0.08984375 |
| MobileNetV2 | 3 | 3/3 | 5 | 0.026640 | 0.01953125 |
| EfficientNet-Lite0 | 3 | 2/3 | 6 | 0.022333 | 0.02343750 |
| KWS（两种路径输出相同） | 5 | 5/5 | 1 | 0.016667 | 0.00390625 |

五个模型共 17 个不同的模型/输入组合，16 个 Top-1 与 LiteRT 对应。KWS 的五个样本同时匹配 EEMBC 公开真值标签，四个样本的全输出与 LiteRT 完全相同，Left 样本只有一个类别相差 1 LSB。

EfficientNet-Lite0 的 `FudanPed00006` 样本发生 Top-1 变化。原 LiteRT 的类 608 概率码为 23、类 400 为 19，TinyNPU 输出分别为 23 和 25（scale=1/256）。两类前后排序发生交换，Top-5 类别集合相同。ResNet8 的定点误差在本次样本中最大为 23 LSB，需在目标验证集上继续评估。

位流 SHA-256 为 `c44d18ac89e721f7a7c1451638a57a3e0d8a71d558bb60393192a5bcdd7807cc`。视觉模型板测使用固件 frame SHA-256 `fe2a5766e1e14f29a3f24e7ed1848aa5c483ffe825d7144c3ca08e9defb84394`，KWS 两种板测使用加入 IM2COL CPU 内核的固件 frame SHA-256 `c1e878d62f8b3f457c07d8d53d59e9e4d3e5b491c5e814bb3e6e32b0586a77d6`。后者 text 15,840 B、data 16 B、bss 5,188 B，符合 28 KiB SRAM 链接约束。两者使用上述同一位流。

## 5. 复现流程

环境安装、五模型独立转换、完整主机流程、SDK app 固件编译、实体板测及报告生成的操作步骤集中于 [sdk/app/u55_models/README.md](../../../sdk/app/u55_models/README.md)。在仓库根目录使用以下入口即可复现。先在 WSL 配置 Python 3.12 和 [应用依赖](../../../sdk/app/u55_models/tools/requirements.txt)。

```bash
bash sdk/app/u55_models/run.sh all-host
```

主机工具生成 `work/p1/u55_public_classifiers`、`work/p1/u55_kws` 和 `work/p1/u55_kws_hybrid` 的部署计划。随后在 PowerShell 使用当前 NPU 位流运行这些兼容包。新运行的周期与第 4 节的旧位流记录会有差异。

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\app\u55_models\board.ps1 -Suite all -Port COM27 -Repeat 2 -RunTag u55-sdk-app
```

在 WSL 核验板测记录并生成报告。

```bash
bash sdk/app/u55_models/run.sh report --run-tag u55-sdk-app
```

完整记录包含 [板测明细](../../../evaluation/npu/reports/npu_u55_public_board.csv)、[结果汇总](../../../evaluation/npu/reports/npu_u55_public_summary.csv)、[实际概率码与 LiteRT 码](../../../evaluation/npu/reports/npu_u55_public_outputs.csv)、[视觉模型逐层比较](../../../evaluation/npu/reports/npu_u55_public_classifiers_layer_compare.csv)、[视觉 RTL 结果](../../../evaluation/npu/reports/npu_u55_public_classifiers_rtl_compare.csv)、[KWS RTL](../../../evaluation/npu/reports/npu_u55_kws_rtl.csv)、[KWS 混合 RTL](../../../evaluation/npu/reports/npu_u55_kws_hybrid_rtl.csv)，以及三组 [视觉 UART](../../../evaluation/npu/reports/npu_u55_public_classifiers_uart.txt)、[KWS UART](../../../evaluation/npu/reports/npu_u55_public_kws_uart.txt)、[混合 KWS UART](../../../evaluation/npu/reports/npu_u55_public_kws_hybrid_uart.txt) 原始串口证据。
