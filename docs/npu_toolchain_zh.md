# TinyNPU 模型编译、优化与量化工具链

[文档总览](npu_index_zh.md) · [ISA](npu_isa_zh.md) · [配置与 ABI](npu_config_zh.md) · [RTL 设计](npu_design_zh.md) · [混合执行](npu_hybrid_zh.md) · [验证与板测](npu_verification_zh.md)

## 1. 选择编译目标

**FPGA 统一使用 `-Npu`。** [命令行](../tools/tinynpu/__main__.py) 和 [compile_model](../tools/tinynpu/pipeline.py) 的 `target` 选择软件转换规则。编译 PyTorch 导出的静态 ONNX 或直接输入 FP32 ONNX，生成 64 字节描述符、INT8 参数、整数参考、测试样本和板测清单。`verify` 使用同一套 P6 RTL。

| 任务 | 软件参数 | 结果 |
| --- | --- | --- |
| 纯 NPU 部署 | `--target p2_p7`，省略目标时默认使用 | 参数化窗口、EW 广播、残差调度、通道视图、激活合并和输入打包 |
| 核对优化前的转换 | `--target p2_p6` | 保留显式窗口和基本融合，用于能够直接映射的图 |
| 图中需要 Ibex 算子 | `--hybrid`，省略目标时采用 `p2_p4` | 生成 [TNHY-v1 计划](npu_hybrid_zh.md)。显式选择 `p2_p6` 或 `p2_p7` 时禁止混合模式 |

`p2_full_pipe`、`p2_p2`、`p2_p3` 和 `p2_p4` 仍可用于已有软件包的兼容性验证。P7 包的 `manifest.json` 记录 `target=p2_p7`、`hardware_target=p2_p6`，板测 `plan.json` 的 `target` 为 `p2_p6`。这些名称不改变 FPGA 构建入口。

## 2. 全流程与各层接口

```mermaid
flowchart TD
    PT[PyTorch nn.Module / TorchScript] --> EXPORT[静态 ONNX 导出]
    ONNX[ONNX FP32] --> IMPORT[导入与形状推断]
    EXPORT --> IMPORT
    IMPORT --> OPT[常量处理 / Conv 与 BN 折叠 / 窗口改写]
    OPT --> CAL[代表性数据 FP32 校准]
    DATA[预处理后的校准数据 NCHW] --> CAL
    CAL --> Q[按张量激活 / 按输出通道权重量化]
    Q --> LOWER[算子规格校验 / TinyNPU IR 降级]
    LOWER --> SCHED[残差调度 / 单通道输入打包]
    SCHED --> MEM[张量存活 / SDRAM 槽及参数区分配]
    MEM --> PACK[描述符编码 / 通道视图及 LUT 优化 / 部署清单]
    PACK --> REF[C 整数参考]
    VALID[独立验证数据 / 可选分类标签] --> REF
    VALID --> FLOAT[ONNX Runtime FP32]
    REF --> COMP[逐层/最终输出误差与准确度]
    FLOAT --> COMP
    PACK --> RTL[Verilator 流式 SDRAM 仿真]
    REF --> RTL
    RTL --> BOARD[SDK 板测 / UART 与 NPU 执行]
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

固定公开 INT8 TFLite 模型使用 [SDK 五模型应用](../sdk/app/u55_models/README.md) 中的专用转换器。它们与通用 ONNX 工具链共享 [描述符 ABI](../sdk/include/tiny_npu_ops.h)、[仿真驱动](../dv/tb_npu.cpp) 和 [板测服务](../sdk/yolo-board.ps1)。

## 3. 可执行流程

### 3.1 环境准备

在 WSL/Linux 仓库根目录运行。以下示例使用 Python 3.12、宿主 C/C++ 编译器以及仿真所需的 Icarus Verilog 和 Verilator。PyTorch 导出时另行安装与训练工程匹配的 PyTorch。

[依赖文件](../tools/tinynpu/requirements.txt) 固定 NumPy、ONNX 和 ONNX Runtime 的版本。与 LiteRT/Vela 评估使用不同的 Python 环境。PyTorch 导出使用静态 opset 17，兼容 `nn.Module` 和 TorchScript。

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
  --target p2_p7 \
  --out work/p1/my_model
```

`inspect` 输出优化后节点及静态张量形状。`compile` 对所有校准样本执行校准，将验证集中的前 `--samples` 个样本打包并计算误差，默认 3 个。输出目录应为新路径，以便不同模型、校准方案和构建结果可独立复现。未提供 `--validation` 时，误差报告标记为校准集冒烟测试。

有分类标签时加 `--labels labels.npy`，报告浮点及量化 Top-1 准确率。需要执行数值误差验收时加 `--max-error <阈值>`，输出反量化最大绝对误差超过阈值将使编译失败。不同任务的可接受误差由实际业务精度决定。

使用 `--no-fuse-residual` 可以关闭残差调度，同时保留窗口改写和裁剪。下面用相同的模型和数据比较首个样本的最终输出。指令数及调度见两份 `schedule.csv`。若没有适合融合的残差，两份程序可能相同。

```bash
python -m tools.tinynpu compile model.onnx --target p2_p7 --no-fuse-residual \
  --calibration calibration.npy --validation validation.npy --samples 8 \
  --out work/p1/my_model_split
cmp work/p1/my_model/sample_0000.gold work/p1/my_model_split/sample_0000.gold
```

### 3.4 文件格式与部署产物

| 文件 | 作用 |
| --- | --- |
| `optimized.onnx` | 优化后的 FP32 计算图，用于复核校准和节点映射 |
| `calibration.json`、`quantization.json` | 激活校准范围与编译后张量的 scale、zero、shape |
| `instruction_quantization.json` | 各条指令的零点、融合标志、量化截断、每输出通道权重 scale、bias/mul/shift，融合中间量化域与 LUT/Softmax 表项 |
| `model.cmd` | 连续的小端 `tn_op_desc` 列表，每条 64 字节 |
| `model.params`、`model.params2` | 第一、第二常量区可装载的数据（未使用区为零长度文件） |
| `schedule.csv` | 指令序号、算子、张量槽地址、参数地址和实际字节长度 |
| `manifest.json` | ABI、目标配置、模型和数据哈希、输入输出形状、量化域及地址、产物哈希、编译后算子统计及融合指令数 |
| `sample_XXXX.cmd*` | 每个输入对应的命令及参数、按实际布局打包的输入，供现有 RTL 测试台执行 |
| `sample_XXXX.reference.tensors` | 主机 C 整数参考的各条指令输出，包含通道补齐，视图写入后跟踪完整父张量 |
| `sample_XXXX.gold` | C 整数参考的最终物理输出，按模型输出顺序拼接 |
| `accuracy.json` | FP32 图优化误差、逐层及输出反量化误差、适用时 Top-1 对照 |
| `plan.json` | 当前 UART 板测工具兼容的命令、参数、样本、CRC 和输出 heads 计划 |
| `rtl_verification.json` | RTL 逐张量校验、周期、读写字数和 54 MHz 换算的耗时 |

`instruction_quantization.json` 记录纵向步长 `stride`，显式窗口另存 `window.{kh,kw,sx,dy,dx}`。残差融合记录 `fused_intermediate` 和 `mid_scale`。`manifest.json` 的 `parameterized_window_commands`、`fused_clipping_commands`、`fused_residual_commands` 可同时统计同一条指令，总数看 `command_count`。`window_rewrites`、`view_optimizations`、`view_commands` 和 `ew_commands` 可用于核对优化决策。

### 3.5 打包实际输入

模型逻辑输入仍采用校准时的 NCHW 或 NC。部署时以清单中的布局与字节数为准。下面使用第一个验证样本重建输入并与编译器文件比较。

```python
import json
from pathlib import Path
import numpy as np
from tools.tinynpu.pipeline import quantize_input

package = Path("work/p1/my_model")
info = json.loads((package / "manifest.json").read_text())["input"]
sample = np.load("validation.npy", allow_pickle=False)[:1]
data = quantize_input(sample, info["scale"], info["zero"], layout=info.get("layout"))
assert len(data) == info["bytes"]
assert data == (package / "sample_0000.cmd.rgbx").read_bytes()
```

默认打包为 NHWC4，用输入零点补齐通道。若 `input.layout.format` 是 `mono2x2`，按 `borders` 指定的上、下、左、右四侧先补零点，再按左上、右上、左下、右下顺序组成四个通道。物理高宽和通道数见 `physical_shape`。为这一布局变换的首层权重须与输入配套。

### 3.6 RTL 和 FPGA 验证

在 WSL 中执行以下命令。

```bash
python -m tools.tinynpu verify work/p1/my_model
```

`verify` 先核对部署文件哈希，再运行 BL4 RTL，比较 C 参考和 RTL 的逐张量记录、SDRAM 最终输出及写字数。视图跟踪包含父张量，DMA 写回只统计有效切片，按 `schedule.csv` 的 `bytes` 列核对。`--existing` 只检查已有仿真产物。验证通过后生成 `rtl_verification.json`。

若包内有 `plan.json`，在仓库根目录打开 PowerShell，替换实际串口。

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\yolo-board.ps1 -Npu -Suite my_model -Port COM27 -Repeat 2
```

`-Suite` 指向 `work/p1/<suite>/`。板测临时配置 FPGA 并覆盖 SDRAM 测试区。UART 测试固件允许从槽 A 起点上传至多 224×224×4 B 的输入。超过这一范围时，编译器可以生成硬件可执行的包，但会省略板测计划。自定义应用按清单将参数、打包输入和指令装入 SDRAM，用 `tn_submit(TN_LIST, count)` 和 `tn_wait` 执行，再按输出量化参数反量化。见 [使用手册](npu_usage_zh.md)。

## 4. 编译规则与优化策略

### 4.1 FP32 图优化

先做形状推断及一致性检查，再在语义安全的条件下折叠推理态 Conv 和 BatchNormalization。对输出通道 `o`，令 `t[o] = gamma[o]/sqrt(var[o]+eps)`，则折叠后权重和偏置为 `w'[o] = w[o]*t[o]`、`b'[o] = (b[o]-mean[o])*t[o]+beta[o]`。折叠必须保持分支消费者和图输出不变。

图中 Constant 可以转为 initializer，布局等价的静态变形可作为张量别名。编译完成前逐个验证样本用原始浮点模型与优化模型核对输出，以及时发现错误的图重写。

### 4.2 后训练量化（PTQ）

激活使用有符号 INT8 的逐张量 affine 量化，权重使用逐输出通道对称 INT8 量化，权重零点固定为 0。下面的公式给出单个卷积输出通道的量化关系。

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

### 4.3 从 ONNX 到描述符

每个节点均需满足 [ISA](npu_isa_zh.md) 的形状、量化、对齐、地址和标志约束。未注册或越界的节点会报告编译错误。普通卷积和逐通道卷积每个输出通道组的权重顺序分别为 `[ky,kx,ic,lane]` 和 `[ky,kx,lane]`。P7 保留逻辑通道数，对需要对齐的硬件通道进行补齐，并逐采样点检查 MAC 未使用输入通道的权重为零。Concat 不能在两个真实通道段之间插入补齐值。

| ONNX 算子或子图 | 主要映射及约束 |
| --- | --- |
| Conv、Conv+BN、Conv+ReLU/Clip | 优先固定 PW、RGB3、DENSE3、DW3、DW5。其他合法窗口使用带 `TN_F_WINDOW` 的 DENSE3 或 DW，包括 1×1 步长 2 |
| Gemm、MatMul | 静态权重向量 FC，支持输出尾通道和后继裁剪 |
| Add、Mul | 同形动态输入保留 ADD/MUL。ADD 可参与卷积残差融合。部分常量标量算术可转为 LUT |
| 广播 Add/Mul、动态 Sub/Min/Max | EW 要求两路同秩，至少一路是完整输出形状。另一路支持 H、W、C 轴的组合广播。左广播 Sub 使用反射 LUT 与加法，Min/Max 必要时先重量化 |
| Relu、Clip、Sigmoid、Tanh、HardSigmoid、HardSwish、LeakyRelu、Abs、Neg | 裁剪或共享 LUT。符合条件的 `Sigmoid(x)*x` 可合成为 SiLU 表 |
| GlobalAveragePool、ReduceMean | GAP，只归约 H/W |
| MaxPool、AveragePool | 核 1–5，合法补边与步长 1/2。平均池化忽略补边样本 |
| Concat、Slice、Split | 连续且对齐的通道段，按需重量化或改写为通道视图 |
| Resize | 静态空间 2 倍 nearest，或 `linear + asymmetric` 的双线性 2 倍放大。后者输入行距 ≤ 2047 字且保持量化域 |
| Softmax | 1×1×C 或 NC 分类向量，沿通道轴运算 |
| Identity、Flatten、Reshape | 布局保持的静态别名，如 1×1×C 与 NC 之间的转换 |

### 4.4 P7 优化的生效条件

1. **窗口。** 原生显式窗口每轴步长和膨胀率各为 1 或 2，四侧补边各为 0–7 且小于对应有效核长。普通卷积的核高宽各为 1–16，`Kh×Kw×Cin≤2044`，这里的 Cin 是物理通道数。逐通道卷积的核高宽各为 1–8，通道倍率为 1，纵向有效核长超过 8 时输入宽度至多 114。输入和输出高宽均不超过 224。
2. **改写。** [窗口变换](../tools/tinynpu/p7_windows.py) 可以对较大膨胀率在权重中插零，将部分分组卷积展开为普通卷积，或将两轴步长 4 拆成步长 2 的卷积和 1×1 步长 2 的采样。`--max-weight-expansion` 限制单层逻辑权重的增幅，默认 6 倍，在 OC4 补齐前统计。提高上限仍需满足窗口和 SDRAM 容量约束。
3. **残差。** [调度器](../tools/tinynpu/p7_schedule.py) 从同形 ADD 的两侧选取结果只被该 ADD 使用的 CONV3、PW、DW、DENSE3 或 DW5。可将生产者推迟到 ADD 位置。它权衡省去中间写读的收益与失去权重预取的开销，并复核槽容量。融合保留中间 INT8 舍入及两路缩放，顺序为卷积、可选残差、裁剪、SiLU。`Conv → ReLU → Add` 不能随意交换顺序。
4. **单通道入口。** [输入重排](../tools/tinynpu/p7_input.py) 要求首层独占单通道输入、普通卷积核的两个边长均为偶数、两轴步长均为 2 且无膨胀。将 2×2 的输入块与权重一起改排，改用步长 1 的卷积。
5. **视图和激活。** [打包后优化](../tools/tinynpu/p7_view.py) 固定模型输出地址，按张量版本检查父槽存活期。只有通道对齐、分支消费者、量化域、字段和槽容量兼容时才省去拷贝。相邻查表可按字节索引合成。将 SiLU 表并入前一条指令还要求 Q4.4 量化域和全部表项精确匹配。

### 4.5 SDRAM 分配

| 资源 | 当前约束 |
| --- | --- |
| 第一常量区 | `0x30000000`–`0x3038ffff`，0x390000 字节 |
| 主特征图槽 A/B/C | 每个 0x140000 字节，固定起始地址 |
| 可选第二常量区 | `0x30630000`–`0x3074ffff`，0x120000 字节。整图 C 槽容量随之限制至 128 KiB |
| 指令列表 | `0x30750000`–`0x3075ffff`，最多 1024 条 |
| 扩展槽 | `0x30760000` 起的 10 个 64 KiB 张量槽 |

以依赖关系和最后使用位置判断每个张量的存活周期，从能容纳数据的未占用槽中选择容量最小的槽，最后一次使用完成后才能回收。量化参数及 OC4 权重必须完整落于合法常量区，Softmax/LUT 表使用第一常量区。模型输出保持至执行结束。第一常量区无法容纳所有记录时，后端对可移动的完整权重记录求解离散容量分配，在两个参数区内按指令顺序连续打包，并相应收缩 C 的容量。

当模型无法放入固定槽位或常量区时，编译器报告内存瓶颈。通用编译不自动插入空间分块或参数分页。固定 3×3 的手动分块可参考 [SDK 使用手册](npu_usage_zh.md)。

## 5. 回归入口和限制

```bash
python -m tools.tinynpu.selftest --out work/p1/tn_onnx_selftest --rtl
python -m tools.tinynpu.selftest --torch --out work/p1/tn_torch_selftest --rtl
python -m tools.tinynpu.selftest --mobilenetv2 --out work/p1/tn_mbv2_selftest --rtl
bash dv/run_p7.sh
```

首条命令生成有独立校准和验证输入的小型残差分类网络。第二条需安装 PyTorch，第三条另需配套的 torchvision，使用随机初始化的 MobileNetV2 对比开启和关闭残差调度的输出。最后一条运行 [P7 专项](../dv/run_p7.sh)，包含广播、窗口、残差、视图和定向图组合。

当前通用前端要求静态 batch=1、单输入 FP32 ONNX 和静态 SDRAM 分配。多输入、动态形状、通用 QDQ 图及任意量化格式不能直接导入。定向图通过率、C/RTL 逐字节一致性、独立数据集精度和实板耗时应分别验证。针对公开模型的验证步骤见 [验证说明](npu_verification_zh.md)，历次评测见 [历史摘要](npu_history_zh.md)。
