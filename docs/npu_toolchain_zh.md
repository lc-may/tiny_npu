# TinyNPU 模型编译、优化与量化工具链

[NPU 文档总览](npu_index_zh.md) · [P6 卷积窗口与融合](npu_p6_windows_zh.md) · [配置与 ABI](npu_config_zh.md) · [RTL 设计说明](npu_design_zh.md) · [CPU/NPU 混合执行](npu_hybrid_zh.md)

目标是将 PyTorch 训练模型或 ONNX 浮点模型转换成现有 TinyNPU 能执行的 64 字节描述符、INT8 权重及量化参数，并经过与真实输入对应的软件数值、RTL 和 FPGA 验证。本工具链的首版部署目标为 `p2_full_pipe`，保留现有硬件指令集和 SDK 接口。

默认目标为 `p2_full_pipe`。编译时用 `--target` 指定硬件，`verify` 按包内的 `target` 选择 RTL。

| 编译目标 | FPGA 构建参数 | 选用条件 |
| --- | --- | --- |
| `p2_full_pipe` | `-P2 full_pipe` | 默认指令集，操作码 1–20 |
| `p2_p2` | `-P2 p2` | [池化与双线性放大](npu_p2_window_zh.md) |
| `p2_p3` | `-P2 p3` | [五算子流式优化](npu_p3_stream_zh.md) |
| `p2_p4` | `-P2 p4` | [固定 3×3 普通卷积优化](npu_p4_dense_zh.md) |
| `p2_p6` | `-P2 p6` | [参数化卷积窗口、残差和裁剪组合](npu_p6_windows_zh.md)，仅纯 NPU |
| `p2_p7` | `-P2 p6` | [纯软件优化](npu_p7_software_zh.md)，自动广播、视图、残差排程和输入重排，仅纯 NPU |

P6 硬件保留 P5 的 EW 和视图指令。`p2_p7` 自动选择 EW 和视图描述符，板测计划的 `target` 仍为 `p2_p6`。`manifest.json` 区分编译目标 `target` 和硬件目标 `hardware_target`。若 `input.layout.format` 为 `mono2x2`，输入须按 `layout.borders` 补零点，按 2×2 子块的行优先顺序打包到四个通道。使用 `quantize_input(sample, scale, zero, layout=manifest["input"].get("layout"))`，或直接加载包中生成的 `.rgbx` 文件。

## 1. 架构选择

| 参考工具链 | 借鉴的工程做法 | TinyNPU 的实现选择 |
| --- | --- | --- |
| ESP-DL / ESP-PPQ | PyTorch、ONNX 导入，代表性数据量化，硬件对应的部署格式及调试信息 | ONNX 统一计算图，INT8 PTQ、权重和校准参数输出，生成可直接装载的 TinyNPU 描述符及参数 |
| Arm Ethos-U / Vela | 根据加速器配置分析算子规格，AOT 编译、图调度、常量和激活内存分配，输出专用命令流 | 针对当前 RTL 检查几何、量化、缓存及 SDRAM 限制，使用静态存活分析分配固定张量槽，生成本地指令 |
| ONNX Runtime | 运行浮点图及其中间张量，用代表性数据估计激活范围 | 校准与数值对照使用 ONNX Runtime CPU 后端，计算适合 TinyNPU 定点乘数与位移的量化参数 |
| PyTorch ONNX exporter | 将训练框架的模型图导出为标准中间表示 | 将 `nn.Module` 或可信 TorchScript 定型为 batch=1、静态 FP32 ONNX 输入 |

ESP-PPQ 的硬件量化规则、Vela 的 Ethos-U 命令流各自对应目标硬件。TinyNPU 使用已有 `tn_op_desc` 和 `tn_qparam` 格式，并根据自身的 31 位乘数、0–31 位右移、INT32 累加及 INT8 输出规则选择量化参数。现有 SoC 的 Ibex 为 27 MHz、应用 SRAM 可用 28 KiB；混合模式以共享 SDRAM 和定点 CPU 内核实现首批 fallback 算子。

参考资料：[ESP-DL 模型量化及导出](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html) · [Arm Vela AOT 编译与内存配置](https://github.com/ARM-software/CMSIS-Ethos-U/blob/main/documentation/doxygen/vela/src/main.md) · [PyTorch ONNX exporter](https://docs.pytorch.org/docs/stable/onnx_export.html) · [ONNX Runtime 模型量化](https://onnxruntime.ai/docs/performance/quantization.html)。

## 2. 全流程与各层接口

```mermaid
flowchart TD
    PT[PyTorch nn.Module / TorchScript] --> EXPORT[静态 ONNX 导出]
    ONNX[ONNX FP32] --> IMPORT[导入与形状推断]
    EXPORT --> IMPORT
    IMPORT --> OPT[等价图优化与常量处理]
    OPT --> CAL[代表性数据 FP32 校准]
    DATA[预处理后的校准数据 NCHW] --> CAL
    CAL --> Q[按张量激活 / 按输出通道权重量化]
    Q --> LOWER[算子规格校验 / TinyNPU IR 降级]
    LOWER --> MEM[张量存活 / SDRAM 槽及参数区分配]
    MEM --> PACK[64B 描述符 / 参数和部署清单]
    PACK --> REF[C 整数参考]
    VALID[独立验证数据 / 可选分类标签] --> REF
    VALID --> FLOAT[ONNX Runtime FP32]
    REF --> COMP[逐层/最终输出误差与准确度]
    FLOAT --> COMP
    PACK --> RTL[Verilator 流式 SDRAM 仿真]
    REF --> RTL
    RTL --> BOARD[SDK 板级 UART / NPU 执行]
    COMP --> BOARD
```

| 软件层 | 当前入口及职责 |
| --- | --- |
| 命令行 | [tools/tinynpu/__main__.py](../tools/tinynpu/__main__.py)，`inspect`、`export-torch`、`compile` 和 `verify` |
| 前端 | [frontend.py](../tools/tinynpu/frontend.py)，ONNX 检查、静态形状、FP32 优化、代表性输入执行及范围采集 |
| 定点 lowering | [lower.py](../tools/tinynpu/lower.py)，将 ONNX 节点变为带量化参数、物理形状和输入输出依赖的 TinyNPU IR |
| 硬件后端 | [backend.py](../tools/tinynpu/backend.py)，IR 约束检查、存活分析、SDRAM 地址与参数分配、二进制编码 |
| 构建与验证 | [pipeline.py](../tools/tinynpu/pipeline.py)，模型校准、产物生成、C 对照、误差报告、RTL 仿真及板级测试计划 |
| 整数参考 | [reference_runner.c](../tools/tinynpu/reference_runner.c) 调用 [C11 参考模型](npu_c_model_zh.md)，按顺序导出各层张量和最终 SDRAM 镜像 |
| 自动验收 | [selftest.py](../tools/tinynpu/selftest.py)，可从 ONNX 或 PyTorch 创建小型残差 CNN 并走完工具链 |

现有 TFLite 模型脚本 [public_cnn.py](../sdk/app/u55_models/tools/public_cnn.py)、[p1_mbv3.py](../evaluation/npu/u55/p1_mbv3.py) 和自定义检测图工具 [compile_yolo.py](../evaluation/npu/yolo/compile_yolo.py) 继续作为既有回归和新编译器的参考模型。新工具链输出与现有 [tiny_npu_ops.h](../sdk/include/tiny_npu_ops.h)、[tb_npu.cpp](../dv/tb_npu.cpp) 和 [yolo-board.ps1](../sdk/yolo-board.ps1) 的 ABI 对齐。

## 3. 可执行流程

### 3.1 环境准备

在 WSL/Linux 仓库根目录运行。需要 Python 3.12、宿主 C 编译器以及仿真所需的 Icarus Verilog 和 Verilator。PyTorch 导出时另行安装与训练工程匹配的 PyTorch。

首版在 Python 3.12、NumPy 1.26.4、ONNX 1.16.2、ONNX Runtime 1.19.2、PyTorch 2.4.0 环境通过验证。PyTorch 导出使用静态 opset 17，兼容 `nn.Module` 和 TorchScript。

```bash
python3.12 -m venv ~/venvs/tinynpu
source ~/venvs/tinynpu/bin/activate
python -m pip install -r tools/tinynpu/requirements.txt
python -m tools.tinynpu --help
```

板级测试仍通过 Windows PowerShell 的 `sdk` 脚本和已安装的 Gowin EDA 执行。

### 3.2 输入模型和数据约定

- 静态 FP32 ONNX，单一模型输入，batch=1。图像输入为 NCHW `[1,C,H,W]`，分类向量为 `[1,C]`。模型输出可以是多个保活张量。
- 校准与验证文件均为 `.npy` 的 `float32` 数组，每行一个样本，形状为 `[N,C,H,W]` 或 `[N,C]`。若原始图像需要 resize、归一化、颜色转换，先按训练流程完成。校准和部署必须使用相同的预处理。
- 校准样本用于确定激活范围，独立验证数据用于评估量化精度。验证数据可选带有 `[N]` 整数分类标签。提供数据文件时，工具记录校准与验证样本哈希。
- `.pth` 的 state_dict 需要原始网络定义与训练一致的参数加载过程。PyTorch 可直接通过 Python API 导出 `nn.Module`，或使用已保存的可信 TorchScript 模型。

普通 PyTorch 训练工程导出示例。

```python
import torch
from tools.tinynpu.frontend import export_torch

model = YourNetwork()
model.load_state_dict(torch.load("weights.pth", map_location="cpu", weights_only=True))
model.eval()
export_torch(model, torch.zeros(1, 3, 96, 96), "model.onnx")
```

TorchScript 模型也可通过命令行转换，示例输入文件 `example.npy` 必须具有 batch=1 的实际静态输入形状。

```bash
python -m tools.tinynpu export-torch model.ts --example example.npy --out model.onnx
```

### 3.3 导入、校准和编译

```bash
python -m tools.tinynpu inspect model.onnx
python -m tools.tinynpu compile model.onnx \
  --calibration calibration.npy \
  --validation validation.npy \
  --samples 8 \
  --target p2_full_pipe \
  --out work/p1/my_model
```

`inspect` 输出优化后节点及静态张量形状。`compile` 对所有校准样本执行校准，将验证集中的前 `--samples` 个样本打包并计算误差，默认 3 个。输出目录应为新路径，以便不同模型、校准方案和构建结果可独立复现。未提供 `--validation` 时，误差报告标记为校准集冒烟测试。

在 `p2_full_pipe`、`p2_p2`、`p2_p3`、`p2_p4` 目标上加入 `--hybrid` 可启用 CPU/NPU 静态分区及注册的 CPU fallback。该模式输出 `model.hybrid`（TNHY-v1 计划）、`execution_plan.json` 与相应样本、参数和参考文件，直接使用同一个 `verify` 命令。具体协议、支持的 CPU 内核和板级 H 命令见 [混合执行 Runtime](npu_hybrid_zh.md)。

有分类标签时加 `--labels labels.npy`，报告浮点及量化 Top-1 准确率。需要执行数值误差验收时加 `--max-error <阈值>`，输出反量化最大绝对误差超过阈值将使编译失败。不同任务的可接受误差由实际业务精度决定。

默认对满足条件的相邻 PW 与 ADD 启用融合。P6 将该规则扩展到五类卷积。使用 `--no-fuse-residual` 可分开卷积和 ADD，保留 P6 的 ADD 与后继裁剪融合，便于隔离残差融合的影响。以下两次编译使用相同的输入和校准集。若图中没有符合条件的残差，两个包的指令数可能相同。

```bash
python -m tools.tinynpu compile model.onnx --target p2_p6 \
  --calibration calibration.npy --out work/p1/my_model_p6
python -m tools.tinynpu compile model.onnx --target p2_p6 --no-fuse-residual \
  --calibration calibration.npy --out work/p1/my_model_p6_split
cmp work/p1/my_model_p6/sample_0000.gold work/p1/my_model_p6_split/sample_0000.gold
```

P6 拒绝 `--hybrid`。不支持的窗口、分组或量化参数会使编译失败。模型检查和打包过程中不会自动插入 CPU 算子。

### 3.4 文件格式与部署产物

| 文件 | 作用 |
| --- | --- |
| `optimized.onnx` | 优化后的 FP32 计算图，用于复核校准和节点映射 |
| `calibration.json`、`quantization.json` | 激活校准范围与编译后张量的 scale、zero、shape |
| `instruction_quantization.json` | 各条指令的零点、融合标志、量化截断、每输出通道权重 scale、bias/mul/shift，融合中间量化域与 LUT/Softmax 表项 |
| `model.cmd` | 一条 64 字节 little-endian `tn_op_desc` 的连续列表 |
| `model.params`、`model.params2` | 第一、第二常量区可装载的数据（未使用区为零长度文件） |
| `schedule.csv` | 指令序号、算子、张量槽地址、参数地址和实际字节长度 |
| `manifest.json` | ABI、目标配置、模型和数据哈希、输入输出形状、量化域及地址、产物哈希、编译后算子统计及融合指令数 |
| `sample_XXXX.cmd*` | 每个输入对应的命令及参数、RGBx/NHWC4 输入，供现有 RTL 测试台执行 |
| `sample_XXXX.reference.tensors` | 主机 C 整数参考的各条指令输出，按顺序包含尾补齐 |
| `sample_XXXX.gold` | C 整数参考的最终物理输出，按模型输出顺序拼接 |
| `accuracy.json` | FP32 图优化误差、逐层及输出反量化误差、适用时 Top-1 对照 |
| `plan.json` | 当前 UART 板测工具兼容的命令、参数、样本、CRC 和输出 heads 计划 |
| `rtl_verification.json` | RTL 逐张量校验、周期、读写字数和 54 MHz 换算的耗时 |

P6 的 `instruction_quantization.json` 用 `stride` 记录纵向步长，显式窗口另存 `window.{kh,kw,sx,dy,dx}`。残差融合记录 `fused_intermediate` 和 `mid_scale`。`manifest.json` 中的 `parameterized_window_commands`、`fused_clipping_commands`、`fused_residual_commands` 分别计数。同一条 7×7 卷积加残差和 ReLU 可以同时计入三项，实际指令数看 `command_count`。

### 3.5 RTL 和 FPGA 验证

在 WSL 中运行完整配置仿真。工具自动匹配 `TN_STREAM`、`TN_MAC32`、`TN_YOLO`、P1/P2 及流水宏。

```bash
python -m tools.tinynpu verify work/p1/my_model
```

`verify` 检查每条 RTL 中间张量与 C 参考完全相同，并对比 SDRAM 最终输出及写字数。重复分析已有仿真产物可加 `--existing`。它不会自动下载位流到 FPGA。

确认生成 `plan.json` 后，从仓库根目录的 PowerShell 构建并执行板级验证。如验证第 3.3 节的 P6 示例，将两处 `-P2 full_pipe` 换为 `-P2 p6`，并将 `-Suite my_model` 换为 `-Suite my_model_p6`。

```powershell
.\sdk\fpga-build.ps1 -P2 full_pipe
.\sdk\yolo-board.ps1 -P2 full_pipe -Suite my_model -Port COM27 -Repeat 2
```

`-Suite` 对应 `work/p1/<suite>/` 目录名，`COM27` 需按板卡替换。运行时临时配置 FPGA 并覆盖 SDRAM 测试区域。超过 UART 测试固件输入窗口（224×224×4 字节）的模型需要应用自行装载 SDRAM；编译器仍可按硬件规格生成包，且会省略现有板测脚本无法使用的计划。自定义应用按 manifest 地址装载两段参数、输入和命令，在 `TN_LIST` 处调用 `tn_submit`，等待 `tn_wait` 并按输出 scale/zero 反量化。

## 4. 编译规则与优化策略

### 4.1 FP32 图优化

先做形状推断及一致性检查，再在语义安全的条件下折叠推理态 Conv 和 BatchNormalization。对输出通道 `o`，令 `t[o] = gamma[o]/sqrt(var[o]+eps)`，则折叠后权重和偏置为 `w'[o] = w[o]*t[o]`、`b'[o] = (b[o]-mean[o])*t[o]+beta[o]`。折叠必须保持分支消费者和图输出不变。

图中 Constant 可以转为 initializer，布局等价的静态变形可作为张量别名。编译完成前逐个验证样本用原始浮点模型与优化模型核对输出，以及时发现错误的图重写。

### 4.2 后训练量化（PTQ）

激活使用有符号 INT8 的逐张量 affine 量化，权重使用逐输出通道对称 INT8 量化，权重零点固定为 0。计算关系为：

```text
x_real ≈ Sx * (qx - Zx)
w_real[o] ≈ Sw[o] * qw[o]
b_int[o] = round(b_real[o] / (Sx * Sw[o]))
acc[o] = sum((qx - Zx) * qw[o])
yq[o] = clamp(round((acc[o] + b_int[o]) * mul[o] / 2^shift[o]) + Zy)
mul[o] / 2^shift[o] ≈ Sx * Sw[o] / Sy
```

权重和激活舍入需与定点参考保持一致。`mul` 为 0–0x7fffffff，`shift` 为 0–31，bias 为有符号 INT32。编译器检查偏置与乘加范围，避免生成会溢出整数参考的参数。ReLU/Clip 通过输出量化上下界或 LUT 实现，融合时需要保证前一算子的结果没有其他用途。

ADD 两个输入有各自量化域，转换到相同的输出量化域再求和。池化、裁剪、路由等 RTL 要求共享量化域的地方，可保留输入域或显式插入重缩放。LUT 将 256 个可能的 INT8 输入编码映射到量化输出。Softmax 生成 256 个 Q20 指数衰减表项，只支持 1×1×C 分类向量，输出始终采用 scale=1/256、zero=-128。

当前采用最近值、半值远离零的量化舍入，权重范围采用对称 `[-127,127]`，激活范围包含实数零，零点为 `[-128,127]` 中的整数。定点乘数选择可用的最大合法右移位数，按保守累加上界检查乘数近似误差及 INT32 overflow。

首版采用可复现的代表性数据 min/max 校准，后续可以加入 percentile/MSE 校准、图内误差灵敏度分析与 QAT，但仍使用同一硬件 ABI 验证。

### 4.3 算子选择

每个图节点必须通过当前 RTL 的操作码、形状、步长、补边、通道对齐、量化和地址约束。Conv 优先按结构选择 RGB `CONV3`、`PW`、`DW`、`DW5`、`DENSE3` 或 `FC`。标准卷积与深度卷积的权重依照 `[ky,kx,ic,lane]` 或 `[ky,kx,lane]` 组织，避免显式 im2col 中间张量。P2 的 3×3 普通卷积支持 Cin≤1280，Cin 144–452 使用权重组驻留。所有实际访问空间仍须满足 SDRAM 容量约束。

TinyNPU 的详细操作码和边界以 [配置与 ABI](npu_config_zh.md) 为准。普通模式覆盖经过显式 lowering 的静态 CNN 子集。混合模式可在 NPU 不满足规格时路由 Resize linear/nearest、空间常量 Pad、同形 Sub、Transpose 和 CPU 版本 MaxPool/AvgPool，并生成分段执行计划。其余未注册算子会给出相关节点或不满足的约束。

| ONNX 算子或子图 | 编译映射与条件 |
| --- | --- |
| Conv、Conv+BN、Conv+ReLU/Clip | 固定窗口支持 1×1 PW、RGB3、3×3 DENSE3、DW3/DW5，步长相同且为 1 或 2，膨胀率 1。P6 另支持下述显式窗口 |
| 1×1 stride 2 | 原路径用 DW3 中心抽取再做 PW。P6 输入输出通道 4 对齐时用一条带 `TN_F_WINDOW` 的 DENSE3 |
| Gemm、MatMul | 静态权重的向量 FC，常量 bias，FC 支持输出尾通道，P6 可融合后继 ReLU/Clip |
| Add、Conv+Add、Mul | 同形 ADD。P6 可融合卷积残差，ADD 和 MUL 可融合后继 ReLU/Clip。MUL 支持同形、通道与标量的有限广播。常量标量算术可经 LUT |
| P7 Add、Sub、Mul、Min、Max | 动态双输入要求同秩，至少一路为完整形状。另一路可在 H/W/C 任意轴广播。左广播 Sub 使用反射 LUT 和加法，Min/Max 必要时先重量化 |
| Relu、Clip、Sigmoid、Tanh、HardSigmoid、HardSwish、LeakyRelu、Abs、Neg | 裁剪或共享 LUT；同源 `Sigmoid(x)*x` 识别为单 LUT 的 SiLU |
| GlobalAveragePool、ReduceMean | GAP，仅归约 H/W |
| MaxPool、AveragePool | 核 1–5、合法 padding 及 stride 1/2；采用 RTL 忽略补边样本的平均规则 |
| Concat、Slice、Split | 通道轴连续且 4 对齐，Concat 必要时插入 LUT 重量化 |
| Resize | 静态空间 2 倍 nearest，坐标变换及取整必须与 RTL 最近邻复制一致。`p2_p2`、`p2_p3`、`p2_p4` 和 `p2_p6` 另支持 2 倍 `linear` + `asymmetric`，输入行距 ≤ 2,047 字，保持输入量化域 |
| Softmax | 1×1×C / NC 分类向量的通道轴，固定 Q0.8 输出 |
| Identity、Flatten、Reshape | 布局保持的静态别名，1×1×C 与 NC 的转换 |

**P6 窗口选择。** [卷积转换](../tools/tinynpu/lower.py)优先保留适用的固定路径，包括有行缓存的普通 3×3。其余支持的形状使用 DW 或 DENSE3 并设置 `TN_F_WINDOW`。两轴的步长和膨胀率各取 1 或 2。每侧补边取 0–7，且小于对应轴的有效核长。输出高宽按向下取整计算，限制在 1–224。普通卷积要求 `group=1`，核高宽各 1–16，`Kh×Kw×Cin≤2044`。逐通道卷积要求 `group=Cin=Cout` 且通道倍率为 1，核高宽各 1–8。纵向有效核长超过 8 时输入宽度至多 114。两类显式窗口均要求输入输出通道 4 对齐，三通道 RGB 入口仍限固定 CONV3。

**P6 融合条件。** CONV3、PW、DW、DENSE3、DW5 的输出须由紧邻的同形 ADD 独占，且不能是图输出。保留原始 INT8 中间量化域，两路分别使用自己的乘数和位移。卷积输出位于 ADD 右侧时，编译器相应交换两路缩放参数。若 ADD 的唯一后继为 ReLU 或常量边界 Clip，可在最终量化域直接裁剪。`Conv → ReLU → Add` 保留先激活后加法的次序。与不带 P6 的其他目标对比时，需单独核对输出量化域，裁剪融合可改变校准尺度。

**P7 编译策略。** `--max-weight-expansion` 限制单层窗口改写的逻辑滤波器增幅，默认上限为原来的 6 倍，按 OC4 补齐前统计。`--no-fuse-residual` 关闭残差调度。P7 仅当 Q4.4 域满足要求且整张表与硬件逐项相同时，才把 SiLU 表合入前一条指令。通道视图只用于满足对齐、量化、存活期和槽容量约束的路径。详见 [P7 实测及限制](npu_p7_software_zh.md)和 [ISA 融合表](npu_isa_zh.md#d0-指令头)。

### 4.4 SDRAM 及命令调度

| 资源 | P2 full_pipe 约束 |
| --- | --- |
| 第一常量区 | `0x30000000`–`0x3038ffff`，0x390000 字节 |
| 主特征图槽 A/B/C | 每个 0x140000 字节，固定起始地址 |
| 可选第二常量区 | `0x30630000`–`0x3074ffff`，0x120000 字节；整图 C 槽容量随之限制至 128 KiB |
| 指令列表 | `0x30750000`–`0x3075ffff`，最多 1024 条 |
| 扩展槽 | `0x30760000` 起的 10 个 64 KiB 张量槽 |

以依赖关系和最后使用位置判断每个张量的存活周期，从能容纳数据的未占用槽中选择容量最小的槽，最后一次使用完成后才能回收。量化参数及 OC4 权重必须完整落于合法常量区，Softmax/LUT 表使用第一常量区。模型输出保持至执行结束。第一常量区无法容纳所有记录时，后端对可移动的完整权重记录求解离散容量分配，在两个参数区内按指令顺序连续打包，并相应收缩 C 的容量。

当模型无法放入固定槽位或常量区时，编译器报告其内存瓶颈。后续的空间 tile、跨网络分段以及外部权重装载应当以 SDK 调度计划描述，分段内继续使用原有描述符格式。

## 5. 推荐实现及扩展顺序

下列顺序依据当前 NPU 的约束，将可执行功能、量化精度和运行性能逐步验收。

| 阶段 | 工作内容 | 完成条件 |
| --- | --- | --- |
| 1. ABI 后端与整数基线 | 固定目标配置，描述符编码、权重/量化记录打包、静态地址验证、现有 C 参考复用 | 每条指令的 64 B 与 C 结构一一对应，能通过现有 RTL 检查器；非法配置在编译时失败 |
| 2. ONNX 统一前端 | PyTorch 导出，ONNX 形状推断，常量处理、Conv+BN 折叠和等价性比对 | FP32 原图和优化图同输入输出一致，所有静态张量字段可追踪 |
| 3. PTQ 与 CNN lowering | 代表性数据校准，W8A8、每通道 bias/multiplier、激活/残差/LUT/Softmax；映射常用 CNN 节点 | 小型残差 CNN 及模型层软件/RTL 比对通过，输出反量化误差有逐层报告 |
| 4. 完整实际模型回归 | 选 TinyNPU 已验证结构的 MobileNetV2、VWW、MobileNetV3、EfficientNet-Lite0 及定制 YOLO，逐个审计 ONNX 的实际图 | 使用真实数据集，检查全图算子覆盖、Top-K/mAP、内存峰值、RTL/板级输出一致及端到端延迟 |
| 5. 图优化与内存调度增强 | 扩展规则融合、重缩放消除、分支调度、常量复用、低峰值槽位选择、性能代价模型 | 同一量化输出条件下对比命令数、DMA 字数、总周期；内存计划满足生存期与每个槽容量 |
| 6. 大模型与混合调度 | 已完成 TNHY 静态图分区、7 个 ONNX fallback 定点内核及共享内存 Runtime；静态 KWS 转换另使用 CPU IM2COL stage。继续调用 `tn_conv3_tiled` 执行 halo 分块、权重区分页、扩展 CPU 算子及性能调度 | 完整执行计划可在 28 KiB 应用 SRAM 和 8 MiB SDRAM 约束内成功执行；逐段输出可比对 |
| 7. 高精度量化与部署工具 | percentile/MSE 校准、敏感层分析、训练端 fake quant/QAT、精度回归；设备加载及模型版本管理 | 对目标任务给出全量数据精度、可复现性能、ABI 与配置一致性以及板级验证证据 |

第一至第三阶段先建立原始图到描述符的可执行闭环。第四阶段用原有真实模型回归检验支持范围，之后优先解决 DMA 流量、内存瓶颈和图级转换缺口。位流、整数运算与编译器共同变化时，每一步都应同步进行 C 参考和 RTL 比对。

## 6. 自测入口与现有功能边界

```bash
python -m tools.tinynpu.selftest --out work/p1/tn_onnx_selftest --rtl
python -m tools.tinynpu.selftest --torch --out work/p1/tn_torch_selftest --rtl
python -m tools.tinynpu.selftest --mobilenetv2 --out work/p1/tn_mbv2_selftest --rtl
```

自测为确定性小型残差分类网络，使用单独生成的校准与验证数组，覆盖 Conv/BN/ReLU、DW、残差 ADD、局部 MaxPool、GAP、Flatten、Gemm 与带尾通道的 Softmax。自测用于验证工具链和数值实现，训练得到的实际模型及应用精度需要代表性真实数据验证。

`--mobilenetv2` 需要与 PyTorch 配套的 torchvision（本次使用 0.19.0），生成 96×96、宽度系数 0.35、10 类且带 Softmax 的随机初始化 MobileNetV2，比较开启与关闭 PW+ADD 融合的结果。使用随机输入与随机初始化权重，可以复现编译和数值验证，而无需下载训练权重。

### P6 卷积与融合自测

```bash
python -B -m tools.tinynpu.p6_selftest
```

[自测脚本](../tools/tinynpu/p6_selftest.py)在 `work/p6/onnx/grid-*/` 生成 48 个 ONNX 单层用例、`conv_grid.csv`、命令与参考输出，以及两组融合和拆分的残差包。旧路径直接接受 8 组。P6 全部编译为单条指令，其中 41 组使用显式窗口、7 组走固定路径。C 模型与独立 NumPy 整数卷积的 133,376 个输出字节一致。普通及逐通道 7×7 卷积接 ADD 和 ReLU 均由两条变为一条，最终 INT8 输出一致。脚本还检查窗口越界、SiLU 量化域与激活顺序。RTL 和实板的额外步骤见 [P6 评估](npu_p6_windows_zh.md)。

### 首版工具链验收结果

| 输入与测试 | 结果 |
| --- | --- |
| 直接 ONNX 小型残差 CNN | 7 条指令，3 个独立验证样本，RTL 与 C 逐指令相同，每样本核对 852 字节 |
| PyTorch 导出小型残差 CNN | 7 条指令，3 个独立验证样本，RTL 与 C 逐指令相同，每样本核对 852 字节 |
| 通用算子定向组合图 | 11 条指令，1,240 字节逐张量一致，涵盖 PW+ADD、SiLU LUT、Split/Slice/Concat、UP2、AVGPOOL、GAP、MatMul 和 Softmax |
| 双常量区定向测试 | 4 层 1024×1024 PW 的 C 整数参考通过，第一参数区 3,182,592 B、第二参数区 1,060,864 B |
| MobileNetV2 架构回归 | 显式与融合残差两种配置的软件参考最终输出相同，且各自全部中间张量通过 P2 full_pipe RTL |

MobileNetV2 使用相同模型、相同 8 个校准样本及相同 1 个验证样本进行 A/B 流式 RTL 仿真。

| 指标 | 显式残差 | 融合残差 |
| --- | ---: | ---: |
| 指令条数 | 65 | 55 |
| 参数区字节数 | 483,056 | 483,056 |
| 逐指令核对字节数 | 542,240 | 527,120 |
| DMA 读字数 | 297,563 | 293,783 |
| DMA 写字数 | 135,560 | 131,780 |
| NPU 周期 | 3,073,745 | 3,022,586 |
| 按 54 MHz 换算的仿真时间 | 56.921 ms | 55.974 ms |

10 条 PW+ADD 融合在保持最终输出逐字节一致的条件下减少了 10 条指令及各 3,780 个 DMA 读、写字，节省约 1.66% NPU 仿真周期。模型权重未经训练，时间是当前 RTL 流式仿真计数换算结果。真实任务准确率、实体板耗时和外部数据加载开销需使用实际部署条件测量。

纯 NPU 工具链首版的上述模型验收以 RTL 仿真为主。后续 TNHY 混合执行已在现有 `p2_full_pipe` 位流完成 24 次实体 FPGA 验证，详见 [CPU/NPU 混合执行板测](npu_hybrid_zh.md)。

固定公开 INT8 TFLite 模型另有静态转换入口，涵盖 VWW、ResNet8、MobileNetV2、EfficientNet-Lite0 和 KWS，已通过 Vela U55-32 编译核验及 44 次实体 FPGA 推理。转换策略、KWS CPU IM2COL、量化输出误差和复现命令见 [公开 U55 模型移植](npu_u55_models_zh.md)。

上述五模型的应用固件、源模型获取、转换和执行脚本均位于 [sdk/app/u55_models](../sdk/app/u55_models/README.md)。

当前版本限制为目标 `p2_full_pipe`、静态 batch=1、单一输入、FP32 ONNX 导入及完全静态 SDRAM 分配。可选 `--hybrid` 模式已实现注册算子 CPU fallback、异构图分区及运行时；其他 CPU 算子、通用 QDQ 导入、空间分块编译、多输入图、动态 shapes、任意量化格式、大模型参数分页及完整模型数据集基准列入第 5 节的实施顺序。
