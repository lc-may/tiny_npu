# 五个公开 Ethos-U55 模型移植应用

目标设备为 Tang Nano 20K、Ibex RV32IMC、TinyNPU 32 MAC（P6 硬件）。本示例保留旧版 TFLite 打包和混合 KWS 流程，[P7 优化和实测](../../../docs/npu/v1/npu_history_zh.md)另列。应用使用固定公开版本的量化 TFLite 模型，通过 Vela 核验 U55-32 兼容性，执行 TinyNPU 静态转换、整数参考、RTL 验证及实体 FPGA 推理。图像模型执行至 Softmax，KWS 支持主机预处理与板上 CPU/NPU 混合执行两条路径。

## 1. 应用目录

| 文件/目录 | 功能 |
| --- | --- |
| `run.sh` | Linux/WSL 主机工具入口，包含模型获取、Vela、转换、RTL 和报告 |
| `board.ps1` | Windows 实板运行入口，选择测试组、串口、重复次数及日志标识 |
| `board_app.c` | Ibex 上运行的模型加载和推理服务，支持 UART 数据传输、纯 NPU、TNHY CPU/NPU 混合执行、输出回读及计时 |
| `tools/public_vela.py` | 五模型固定版本获取、SHA 校验、Vela 编译与子图核验 |
| `tools/public_board.py` | VWW、ResNet8、MobileNetV2、EfficientNet-Lite0 转换、样本准备、C 参考、RTL 校验 |
| `tools/kws_board.py` | KWS 首层 IM2COL+PW 变换、纯 NPU 与 TNHY 两种部署计划 |
| `tools/public_board_report.py` | 核验板端数据包、输出 CRC、计数器及 LiteRT 对应，生成 CSV 和日志 |
| `tools/public_cnn.py`、`tools/vww.py` | 视觉模型实际 lowering、定点比例、SAME_UPPER、融合和 Softmax 描述符 |
| `tools/audit.py`、`tools/common.py` | FlatBuffer 算子与几何解析、共享路径、包与测试向量生成 |
| `tools/fetch.py`、`tools/p1_models.py`、`tools/models.json` | 固定模型来源、文件版本与哈希校验 |
| `tools/compile_vela.py`、`tools/requirements.txt` | Vela 配置与 Python 依赖版本 |

应用复用 SDK 公共 [BSP](../../bsp)、[头文件](../../include)、[FreeRTOS 任务入口](../main.c)、[构建入口](../../Makefile)、[板级传输脚本](../../yolo-board.ps1)、[整数参考运行器](../../../tools/tinynpu/v1/reference_runner.c) 和 [RTL 验证驱动](../../../dv/run_npu.sh)。应用固件由 SDK 独立目标 `out/u55_models.frame` 构建，保留 YOLO1 UART 协议。共享 SDRAM、NPU 驱动和 TNHY Runtime 均使用工程现有实现。

上述模型解析、转换、获取和报告程序以本目录为唯一实现位置。`evaluation/npu/u55/` 中的旧同名 Python 入口继续兼容原有评估脚本，并调用本应用的实现。

## 2. 模型和输入

| 转换标识 | 公开模型 | 输入 | 输出类别 | NPU 指令 / CPU stage |
| --- | --- | --- | ---: | --- |
| `vww` | [MLCommons VWW](https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/training/visual_wake_words/trained_models/vww_96_int8.tflite) | 1×96×96×3 INT8 | 2 | 30 / 0 |
| `resnet8` | [MLCommons ResNet8](https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/training/image_classification/trained_models/pretrainedResnet_quant.tflite) | 1×32×32×3 INT8 | 10 | 17 / 0 |
| `mbv2` | [TF2 MobileNetV2](https://github.com/google-coral/test_data/blob/104342d2d3480b3e66203073dac24f4e2dbb4c41/tf2_mobilenet_v2_1.0_224_ptq.tflite) | 1×224×224×3 UINT8 | 1001 | 56 / 0 |
| `lite0` | [EfficientNet-Lite0](https://huggingface.co/litert-community/MediaPipe-ImageClassifier-EfficientNet-Lite0/blob/a41ac2f251fb8f9e1f0d8cc12eea427d1c379cbc/efficientnet_lite0_int8.tflite) | 1×224×224×3 UINT8 | 1000 | 61 / 0 |
| `kws` | [MLCommons DS-CNN KWS](https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/training/keyword_spotting/trained_models/kws_ref_model.tflite) | 1×49×10×1 INT8 MFCC | 12 | 12 / 0 或 1 |

视觉组使用三张固定 Penn-Fudan 图片，KWS 组使用 EnergyRunner 数据集的五个固定真实 MFCC（Stop、Left、Right、Up、On）。下载后核对模型及数据源的固定哈希。已有模型的量化权重、bias、scale 和 zero point 直接进入 TinyNPU 转换，转换阶段生成硬件乘数、移位值、参数打包和静态地址布局。KWS 的 10×4 stride-2 首层映射为 IM2COL 与 PW，板内版本使用 `TN_HYBRID_IM2COL` 在 CPU 处理原始特征，然后提交 NPU。

## 3. 环境准备

在仓库根目录，使用 Python 3.12 的 Linux/WSL 环境。RTL 仿真需要 Verilator、Icarus Verilog、C/C++ 编译器及工程既有 SDRAM 仿真依赖，FPGA 构建需 Gowin 工具，SDK 固件构建需 RISC-V GCC。

本机已有 Vela 虚拟环境，可直接选择它。

```bash
export PYTHON="$HOME/fpga-tools/tn-u55-5.3.0/bin/python"
```

在新环境安装本应用固定依赖，例如：

```bash
python3.12 -m venv "$HOME/fpga-tools/u55-models-app"
export PYTHON="$HOME/fpga-tools/u55-models-app/bin/python"
"$PYTHON" -m pip install -r sdk/app/u55_models/tools/requirements.txt
```

若使用已准备好的 Python 虚拟环境，可直接运行下一节。以下命令全部从仓库根目录示例执行，`run.sh` 和 `board.ps1` 本身也可以从其他目录调用。

## 4. 主机转换与软件/RTL 验证

推荐按步骤执行。

```bash
bash sdk/app/u55_models/run.sh fetch
bash sdk/app/u55_models/run.sh vela
bash sdk/app/u55_models/run.sh prepare
bash sdk/app/u55_models/run.sh rtl
```

| 步骤 | 内容 |
| --- | --- |
| `fetch` | 获取并核验五个原始 TFLite 模型，已正确缓存的文件直接复用 |
| `vela` | Vela 5.3.0 编译 `ethos-u55-32` 并检查产物，输出独立编译目录 |
| `prepare` | 生成模型 `.cmd`/`.hybrid`、权重 `.params`/`.params2`、输入 `.rgbx`、C 整数参考 `.gold`、LiteRT 输出及 `plan.json` |
| `rtl` | 顺序执行视觉组、KWS 主机展开组、KWS 混合组仿真，逐张量核验中间结果和最终输出 |

一次执行全部主机步骤。

```bash
bash sdk/app/u55_models/run.sh all-host
```

可指定 `--out work/u55_public_run/vela_new` 选择 Vela 新输出目录。`prepare` 和 `rtl` 支持 `--group vision`、`--group kws`、`--group kws-host`、`--group kws-hybrid`，适用于独立重复运行一组模型。KWS 默认使用五个已固定的真实 MFCC 样本。`rtl --archive` 可将视觉组完整 RTL 报告归档至评估目录。

### 单个视觉模型

例如，只准备并验证 ResNet8 到独立板测套件目录。`--models` 同样接受 `vww`、`mbv2`、`lite0`。

```bash
"$PYTHON" sdk/app/u55_models/tools/public_board.py --prepare --models resnet8 --out work/p1/u55_resnet8
"$PYTHON" sdk/app/u55_models/tools/public_board.py --rtl --out work/p1/u55_resnet8
```

## 5. 构建 FPGA 与应用固件

首次构建、清理位流或更新 RTL 后，在 Windows PowerShell 仓库根目录执行以下命令。

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\build.cmd out/u55_models.frame
```

已有匹配的位流时，可给第一条命令加 `-CheckOnly` 核验现有输出。固件交叉编译生成 `sdk/out/u55_models.elf`、`.bin`、`.frame`，板级脚本在运行时也会构建该固件。

## 6. FPGA 实际运行

连接 Tang Nano 20K，确认 COM 端口与 JTAG 链。以下命令以 COM27 为例，通过 JTAG 临时配置 FPGA SRAM，通过 UART 上传应用、参数、输入和计划，并读回输出核对。

```powershell
.\sdk\app\u55_models\board.ps1 -Suite all -Port COM27 -Repeat 2 -RunTag u55-sdk-app
```

`-Suite` 可取 `all`、`vision`、`kws-host`、`kws-hybrid`。三组分别运行的命令如下。

```powershell
.\sdk\app\u55_models\board.ps1 -Suite vision -Port COM27 -Repeat 2 -RunTag u55-sdk-app
.\sdk\app\u55_models\board.ps1 -Suite kws-host -Port COM27 -Repeat 2 -RunTag u55-sdk-app
.\sdk\app\u55_models\board.ps1 -Suite kws-hybrid -Port COM27 -Repeat 2 -RunTag u55-sdk-app
```

如果第 4 节生成的是独立 `u55_resnet8` 套件，通过 SDK 通用传输入口运行本应用固件。

```powershell
.\sdk\yolo-board.ps1 -Npu -Firmware u55_models -Suite u55_resnet8 -Port COM27 -Repeat 2 -RunTag u55-sdk-app
```

板端固件纯 NPU 路径使用 `R` 命令，KWS 混合路径使用 `H` 命令，后者调用 `tn_hybrid_run`。每次运行校验状态、指令计数、输入及权重 CRC 和完整输出字节，并记录 DMA 计数。精确的命令字段与地址范围见 [SDK NPU 配置](../../../docs/npu/v1/npu_config_zh.md) 和 [TNHY Runtime](../../../docs/npu/v1/npu_hybrid_zh.md)。板测使用易失性存储，会覆盖 SDRAM 测试区域。默认 RunTag 为 `u55-sdk-app`，保存不同运行的独立日志时指定新的 RunTag。

## 7. 报告与生成文件

在 WSL 执行，`--run-tag` 与板测相同。复核历史记录需要保留对应的 `board-*/` 目录。清理过模型包后，先用相同版本的模型和工具执行 `bash sdk/app/u55_models/run.sh prepare`，重建计划、参数和参考输出。

```bash
bash sdk/app/u55_models/run.sh report --run-tag u55-sdk-app
```

默认报告输出至 `work/u55_public_run/board_reports/u55-sdk-app/`，包含三组实体板测的明细、汇总、实际类别输出、清单和 UART 记录。可用 `--out` 指定其他报告输出目录。独立运行一个套件时，可直接调用报告脚本，例如：

```bash
"$PYTHON" sdk/app/u55_models/tools/public_board_report.py --out work/u55_public_run/board_reports/resnet8 \
  work/p1/u55_resnet8/board-npu-u55-sdk-app
```

| 位置（相对仓库根目录） | 文件 |
| --- | --- |
| `work/u55/`、`work/p1/lite0.tflite` | 固定版本原始模型缓存 |
| `work/u55_public_run/` | Vela 产物、编译器日志、兼容性明细 |
| `work/ped/`、`work/u55/kws_features/` | 公开图片和 MFCC 输入缓存 |
| `work/p1/u55_public_classifiers/` | 四视觉模型板测包、参考、RTL 结果 |
| `work/p1/u55_kws/` | KWS 主机展开板测包、参考和 RTL 结果 |
| `work/p1/u55_kws_hybrid/` | KWS CPU/NPU 混合板测包、参考和 RTL 结果 |
| 各套件 `board-npu-<RunTag>/` | 对应运行的 `uart.log`、逐次 `.raw` 和计数 JSON |
| `work/u55_public_run/board_reports/<RunTag>/` | 应用此次板测的 CSV、计划和 UART 记录归档 |
| `sdk/out/` | SDK 固件及链接映射 |
| `evaluation/npu/reports/` | 长期保存的独立 C/RTL、Vela 和实体 FPGA 结果 |

生成模型权重、测试向量和缓存保存在 `work/`，由本应用的固定清单和脚本重现。历史长期评估归档位于 `evaluation/npu/reports/`，应用新的实体板测报告默认按 RunTag 保存到单独目录。原始板测日志位于含 RunTag 的目录中。

## 8. 已验证结果

2026-12-29 的 `P2 full_pipe` 实板测试全部 44 次通过，共回读并核对 12,360 字节。五个模型的 17 个不同输入组合中有 16 个 Top-1 预测与原始 LiteRT 对应。

| 模型及路径 | 实测通过次数 | Runtime 平均（ms） |
| --- | ---: | ---: |
| VWW | 6/6 | 25.764 |
| ResNet8 | 6/6 | 29.669 |
| MobileNetV2 | 6/6 | 794.958 |
| EfficientNet-Lite0 | 6/6 | 923.026 |
| KWS 主机 IM2COL | 10/10 | 8.208 |
| KWS 板上 CPU IM2COL | 10/10 | 17.256 |

KWS 两条路径的有效类别输出逐字节相同，五个样本均与公开标签一致。EfficientNet-Lite0 一个视觉样本出现 Top-1 排序变化，ResNet8 的最大差异为 23 LSB。详细量化误差、硬件计数、固定版本及完整验证证据参见 [公开 U55 模型移植与 FPGA 验证](../../../docs/npu/v1/npu_u55_models_zh.md)、[板测明细 CSV](../../../evaluation/npu/reports/npu_u55_public_board.csv) 和 [Vela 核验 CSV](../../../evaluation/npu/reports/npu_u55_public_vela_summary.csv)。

本应用目录整理后重新核验五模型 Vela 编译、22 组独立 C/RTL 向量和实际 FPGA 推理。新目标 `u55_models.frame` 已与兼容目标 `yolotest.frame` 逐字节核对，固件 SHA-256 为 `c1e878d62f8b3f457c07d8d53d59e9e4d3e5b491c5e814bb3e6e32b0586a77d6`。使用新入口 `board.ps1` 和 RunTag `u55-sdk-app` 的 44 次实体 FPGA 推理全部通过，12,360 B 回读输出全部匹配原整数参考，生成的概率码输出 CSV 与此前板测报告完全相同。此次应用复验的汇总结果位于 `work/u55_public_run/board_reports/u55-sdk-app/npu_u55_public_summary.csv`，三组 UART 日志均记录 `firmware_target=u55_models`。
