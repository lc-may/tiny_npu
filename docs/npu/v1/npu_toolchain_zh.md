# tools.tinynpu 编译器设计与部署

[使用手册与参数表](../../../tools/tinynpu/v1/README.md) · [文档总览](npu_index_zh.md) · [ISA](npu_isa_zh.md) · [配置与 ABI](npu_config_zh.md) · [RTL 设计](npu_design_zh.md) · [混合执行](npu_hybrid_zh.md) · [验证与板测](npu_verification_zh.md)

`python -m tools.tinynpu compile` 把 ONNX 转成板端固件可直接装载的模型包。纯 NPU 包使用 `model.cmd`，混合包使用 `model.hybrid`，两者都配有权重和量化参数。Ibex 的可执行固件由 [SDK](../../../sdk/Makefile) 单独构建。换模型时可复用同一份支持该 ABI 的推理固件。

[编译流程](#2-全流程与各层接口) · [指令实例](#22-从-10-个-onnx-节点到-6-条指令) · [编译和部署](#3-可执行流程) · [算子映射](#43-从-onnx-到描述符) · [优化策略](#44-纯-npu-优化的生效条件) · [回归与扩展](#5-回归入口和限制)

## 1. 选择执行方式

[命令行](../../../tools/tinynpu/v1/__main__.py) 和 [`compile_model`](../../../tools/tinynpu/v1/pipeline.py) 统一面向 TinyNPU v1。`manifest.json` 和板测清单 `plan.json` 使用 `target=tinynpu_v1`。两种执行方式共用 `-Npu` 位流、[指令集](npu_isa_zh.md) 和 [C 模型](npu_c_model_zh.md)。

| 执行方式 | 命令 | `manifest.json` 的 `format` | 适用范围 |
| --- | --- | --- | --- |
| 纯 NPU | `compile` | `npu_v1` | 默认路径，支持参数化卷积窗口、EW 广播、残差调度、通道视图、激活合并和单通道打包 |
| CPU/NPU 混合 | `compile --hybrid` | `hybrid_v1` | 需要 Ibex 定点算子时使用。NPU 段受 [TNHY-v1 运行时](npu_hybrid_zh.md) 约束 |

更新编译器后，请用原始 ONNX、校准数据和验证数据重新生成部署包。`verify` 会校验目标、格式和文件哈希。

## 2. 全流程与各层接口

```mermaid
flowchart TD
    SRC["静态 FP32 ONNX"] --> PRE["校验、常量处理、Conv 与 BN 折叠、形状推断"]
    PRE -->|纯 NPU| WIN["窗口改写"]
    WIN --> CAL["校准并收集各张量范围"]
    PRE -->|混合| CAL
    DATA["预处理后的校准样本"] --> CAL
    CAL --> IR["选择指令与量化域，生成 steps 和 tensors"]
    IR --> SCHED["按依赖调度残差融合"]
    SCHED -->|纯 NPU| MONO["可选单通道重排"]
    MONO --> NPU["分配常量与槽位，编码指令，优化通道视图和查表"]
    SCHED -->|混合| HYB["联合分配槽位，编码 CPU 记录与 NPU 指令段"]
    NPU --> C["执行 C 整数参考"]
    HYB --> C
    VAL["验证样本或校准集前缀"] --> C
    VAL --> FP["对照原始和优化后 FP32 输出"]
    C --> CHECK["计算量化误差并检查阈值"]
    FP --> CHECK
    CHECK -->|通过| PKG["发布模型包与清单"]
    PKG -->|verify| RTL["逐张量和最终 SDRAM 对照"]
    PKG -->|可选板测| BOARD["SDK 固件执行并回读输出"]
```

从 [`compile_model`](../../../tools/tinynpu/v1/pipeline.py) 跟踪一次编译。中间表示（IR）用 `steps` 保存算子顺序与输入输出依赖，用 `tensors` 保存逻辑形状、量化尺度和零点。检查单层时，先在 `schedule.csv` 找到指令及地址，再对照 `instruction_quantization.json` 中同序号的量化参数。

| 想检查或修改的行为 | 代码入口 |
| --- | --- |
| 命令行和流程控制 | [`__main__.py`](../../../tools/tinynpu/v1/__main__.py) 解析子命令，[pipeline.py](../../../tools/tinynpu/v1/pipeline.py) 串联各个编译步骤 |
| 形状推断、图优化、校准 | [frontend.py](../../../tools/tinynpu/v1/frontend.py) 加载 ONNX、折叠常量和批归一化，采集各张量的 FP32 范围 |
| IR 生成与设备选择 | [lower.py](../../../tools/tinynpu/v1/lower.py) 按节点类型分派转换函数，[lowering_context.py](../../../tools/tinynpu/v1/lowering_context.py) 维护张量元数据并记录执行步骤，[cpu_fallback.py](../../../tools/tinynpu/v1/cpu_fallback.py) 处理混合模式的 CPU 回退 |
| 算子映射 | [convolution.py](../../../tools/tinynpu/v1/convolution.py) 处理卷积与全连接，[elementwise.py](../../../tools/tinynpu/v1/elementwise.py) 处理逐元素运算、激活及 Softmax，[tensor_ops.py](../../../tools/tinynpu/v1/tensor_ops.py) 处理池化、缩放、通道路由和布局 |
| 几何与定点计算 | [geometry.py](../../../tools/tinynpu/v1/geometry.py) 计算形状和窗口，[quantization.py](../../../tools/tinynpu/v1/quantization.py) 计算激活及权重量化参数 |
| 编译优化 | [窗口改写](../../../tools/tinynpu/v1/optimizations/window_rewrite.py) 在校准前运行，[残差融合](../../../tools/tinynpu/v1/optimizations/residual_fusion.py) 和 [单通道输入重排](../../../tools/tinynpu/v1/optimizations/mono_input.py) 作用于 IR，[视图与查表优化](../../../tools/tinynpu/v1/optimizations/tensor_views.py) 处理已打包的程序 |
| 合法性和内存分配 | [validation.py](../../../tools/tinynpu/v1/validation.py) 校验 NPU 和 CPU 步骤，[memory.py](../../../tools/tinynpu/v1/memory.py) 分配张量槽和常量区 |
| 指令和混合计划编码 | [abi.py](../../../tools/tinynpu/v1/abi.py) 集中定义操作码、标志和地址，[backend.py](../../../tools/tinynpu/v1/backend.py) 调用 [encoding.py](../../../tools/tinynpu/v1/encoding.py) 生成纯 NPU 指令表或 TNHY 计划 |
| 部署包和整数参考 | [package_io.py](../../../tools/tinynpu/v1/package_io.py) 处理部署文件，[reference.py](../../../tools/tinynpu/v1/reference.py) 构建和运行 [C 参考程序](../../../tools/tinynpu/v1/reference_runner.c)，得到中间张量与最终 SDRAM 镜像 |
| RTL 验证 | [verification.py](../../../tools/tinynpu/v1/verification.py) 检查产物哈希，调用 [仿真脚本](../../../dv/run_npu.sh)，逐张量对照 [C 模型](npu_c_model_zh.md) |

固定公开 INT8 TFLite 模型使用 [SDK 五模型应用](../../../sdk/app/u55_models/README.md) 中的专用转换器。它们与通用 ONNX 工具链共享 [描述符 ABI](../../../sdk/include/tiny_npu_ops.h)、[仿真驱动](../../../dv/tb_npu.cpp) 和 [板测服务](../../../sdk/yolo-board.ps1)。

### 2.1 编译阶段与数据约定

`pipeline.compile_model` 负责一次编译的输入检查、阶段顺序与最终发布。可按以下边界单独检查每一阶段。

| 阶段 | 输入与输出 | 必须保持的条件 |
| --- | --- | --- |
| [`prepare_model`](../../../tools/tinynpu/v1/frontend.py) | 读入的 ONNX 模型 → 规范化的静态 FP32 图 | 常量与运行时输入分离，保持图输出和分支语义。`inspect` 到此结束 |
| [`rewrite_windows`](../../../tools/tinynpu/v1/optimizations/window_rewrite.py) | 纯 NPU 图 → 等价窗口图及改写记录 | 在校准前完成。只在需要改写时复制图，保留仍被其他节点使用的权重 |
| [`ActivationObserver`](../../../tools/tinynpu/v1/frontend.py) | 优化图与校准集 → 每个浮点张量的最小、最大值 | 将中间值暴露为运行时输出，复用同一个 ONNX Runtime 会话进行校准和验证。原始模型另建会话用于对照 |
| [`lower`](../../../tools/tinynpu/v1/lower.py) | 图与范围 → `steps, tensors, input_name, output_names` | 依据形状、消费者和量化域选择算子。前端节点可以变成零条、一条或多条执行步骤 |
| [`compile_ir` / `compile_hybrid_ir`](../../../tools/tinynpu/v1/backend.py) | 调度后的步骤及张量 → 二进制、参数区、地址与调度表 | 先检查算子并打包常量，确定第二参数区占用后分配张量槽，最后写入物理地址 |
| [`CompiledProgram`](../../../tools/tinynpu/v1/package_io.py) | 最终步骤、逻辑张量表、物理包、输入布局 → 文件与元数据 | 输入量化保留原始逻辑形状，输出按 ONNX 声明顺序关联到实际保活张量 |

**IR 如何表达数据依赖。** `tensors[name]` 保存逻辑 `shape`、`scale` 和 `zero`。`steps[i]` 通过 `x`、可选 `rhs` 和 `y` 引用已解析别名的张量名。`code` 指明操作码，解析时先看 `device`，缺省为 NPU。CPU 和 NPU 的操作码各自编号。`flags`、`stride`、`pads`、`window`、`clip` 和 `scales` 表达算子约束与定点计算参数。`weights`、`qparams` 和 `table` 在后端转为常量记录。

例如 `[1,C,1,1] → [1,C]` 可用别名复用存储。此时输出描述中的 `name`、`shape` 指向被复用的张量，`onnx_name`、`onnx_shape` 保留对外接口。编译器按名称和生命周期区分不同张量，同一地址可以在不同时间代表不同值。

**混合模式的回退边界。** [`_emit_hybrid`](../../../tools/tinynpu/v1/lower.py) 先尝试 NPU 路径并对该节点产生的每一步做 TNHY 校验。对于已注册回退的节点，会保存张量表、别名、跳过的节点和临时名计数器。若 NPU 路径失败，会撤销本节点的改动，再尝试 [CPU 转换](../../../tools/tinynpu/v1/cpu_fallback.py)。可尝试的 ONNX 节点为 Resize、Pad、Sub、Transpose、MaxPool、AveragePool。若两条路径都失败，诊断包含节点名与失败原因。后续整图分配失败时，编译器不会自动把整段子图转移到 CPU。

### 2.2 从 10 个 ONNX 节点到 6 条指令

运行[快速上手](../../../tools/tinynpu/v1/README.md#快速上手)后，在 `$demo/model` 对照 `optimized.onnx`、`schedule.csv` 和 `instruction_quantization.json`。原图有 10 个节点，合并批归一化后剩 9 个，最终执行 6 条指令。

| `index` | 原图计算 | 最终指令 | 结果与写入字节 |
| ---: | --- | --- | --- |
| 0 | Conv → BatchNormalization → Relu | `CONV3`，融合裁剪 | `stem`，8×8×4 = 256 B |
| 1 | 逐通道 Conv → Add，跳连来自 `stem` | `DW`，融合 ADD | `residual`，256 B |
| 2 | MaxPool | `MAXPOOL` | `pool`，4×4×4 = 64 B |
| 3 | GlobalAveragePool → Flatten | `GAP`，Flatten 作为别名 | `gap`，4 B |
| 4 | Gemm | `FC` | `logits`，5 个类别补齐到 8 B |
| 5 | Softmax | `SOFTMAX` | `probability`，8 B |

这解释了三个不同的文件长度。`model.cmd` 依次存放 6 条 64 字节指令，共 384 B。每个样本的 `.reference.tensors` 按执行顺序拼接各步结果，共 596 B。`.gold` 只保留最终输出的 8 B。

按从零开始的 `index=1` 解码 `model.cmd`，并用 [D0 到 D15 字段定义](npu_isa_zh.md#2-解码-64-字节描述符)核对结果。

```bash
python - "$demo/model" <<'PY'
from pathlib import Path
import json
import sys
from tools.tinynpu.abi import DESC, DW, F_ADD, npu_header

p = Path(sys.argv[1])
i = 1
d = DESC.unpack_from((p / "model.cmd").read_bytes(), i * DESC.size)
q = json.loads((p / "instruction_quantization.json").read_text())[i]
assert d[0] == npu_header(DW, stride=1, flags=F_ADD)
assert q["x"] == q["rhs"] == "stem" and d[1] == d[2]
assert q["fused_intermediate"] == "dw" and q["y"] == "residual"
print(" ".join(f"D{k}=0x{word:08x}" for k, word in enumerate(d[:6])))
PY
```

当前示例的 `D0=0x01010203` 由 ABI v1、步长 1、`F_ADD` 和操作码 3 组成。`D1=D2=0x30760000`，因为卷积输入和跳连都来自 `stem`。`D3=0x30770000` 是结果地址。`D4=0x3000009c` 指向卷积核，`D5=0x300000c0` 指向该层量化参数，两者相差 `3×3×4=36` 字节。融合后仍会先得到中间 INT8 值 `dw`，其量化尺度见 `mid_scale`，但无需为它分配独立的写回槽。

### 2.3 指令表与混合计划

[`abi.py`](../../../tools/tinynpu/v1/abi.py) 定义小端 64 字节记录。`DESC_FIELDS` 用于按字段发射，`DESC` 按 16 个 32 位字读取同一份数据。纯 NPU 的第 `i` 条描述符位于 `model.cmd` 的 `64 × i` 字节处。`schedule.csv` 的地址按十进制记录。`plan.json` 中上传文件的 `offset` 是相对 SDRAM 基址 `0x30000000` 的字节偏移，输出 `heads[].address` 和 `manifest.json` 中的张量地址是绝对地址。

**从 Python 字段读回指令。** [`pack_descriptor`](../../../tools/tinynpu/v1/encoding.py) 将 IR 的张量引用替换为 D1–D3 的地址，常量记录写入 D4、D5 指向的参数区。`instruction_quantization.json` 中的 `pads`、`clip`、`scales` 要结合操作码和标志解读。

- `pads` 按上、下、左、右排列，对应 D9。EW 将首字节复用为 `mode + (mask << 3)`，`mask` 的第 0、1、2 位分别控制 RHS 在 H、W、C 轴的广播。
- `clip` 是 D11 低 16 位中的两个有符号端点。设置 `F_WINDOW` 后，`stride` 给出纵向步长，`window` 提供核高宽、横向步长与两轴膨胀率，编码在 D11 高 16 位。
- `scales` 对应 D12–D15。融合 ADD 使用两组乘数和移位量，通道视图用前两个字表示输入、输出的像素间距，单位为字节。因此同一卷积不能同时使用 `F_ADD` 和 `F_VIEW`。
- `qparams_bias_mul_shift` 记录各输出通道的偏置、乘数与移位量，每条记录 12 B。卷积或 FC 的常量大小为 `align4(Cout) × (K + 12)` 字节，`K` 为每个输出通道实际存储的 INT8 权重数。例如第 0 条 CONV3 的 `K=27`，占 `4 × (27 + 12) = 156` 字节，下一条 DW 的权重因此从 `0x3000009c` 开始。

混合包使用 [TNHY-v1 布局](npu_hybrid_zh.md#4-tnhy-v1-执行计划格式)。连续 NPU 指令组成一个 NPU 阶段，每个 CPU 算子独占一个阶段，CPU 记录直接放在阶段表中。`schedule.csv` 的 `index` 是逻辑步骤号，`stage_index` 是阶段号，只有 NPU 行有 `descriptor_index`。读取 NPU 指令时还要跳过头部和阶段表。

```text
command_count     = npu_count + cpu_count
descriptor_offset = 64 × (1 + stage_count)
hybrid_plan_bytes = descriptor_offset + 64 × npu_count
```

[混合示例](../../../tools/tinynpu/v1/README.md#compile)中，5 条 NPU 指令与 7 个 CPU 算子构成 12 个步骤、10 个阶段，计划占 `64 × (1 + 10 + 5) = 1,024` 字节。纯 CPU 计划允许 `npu_count=0`。两种包都必须装入 64 KiB 的指令区。

### 2.4 编译验收与验证边界

| 检查 | 比较对象 | 判定依据 |
| --- | --- | --- |
| FP32 图改写 | 原始模型与优化模型在同一打包样本上的图输出 | 形状一致且 `np.allclose(rtol=1e-4, atol=1e-5)`，最大差值记入 `fp32_optimization_max_abs` |
| INT8 数值误差 | C 参考输出反量化后与优化模型的 FP32 输出 | 每个样本、每个最终输出分别计算 `max_abs`。仅设置 `--max-error` 时以该值拒绝超限包。可按名称匹配的中间值用于定位误差 |
| RTL 执行一致性 | 仿真张量记录与 C 参考记录，最终 SDRAM 各输出区与 `.gold` | 逐字节相等，并核对指令或阶段计数、写入字数等。混合模式只对 NPU 指令段运行 RTL，CPU 步骤运行主机编译的 SDK 内核 |
| 板端执行 | 通过 UART 回读的各输出区与同一输入的 `.gold` | 按输出顺序逐字节比较。板端时延需在硬件上另行测量 |

编译器在目标目录的同级临时目录中生成文件，完成 [C 参考与误差检查](../../../tools/tinynpu/v1/reference.py)后写入 `manifest.json`，再将临时目录重命名为 `--out`。`verify` 独立执行，先核对 `target`、`abi`、`format` 和 `artifact_sha256` 列出的文件。编译成功表示选定样本已通过编译阶段的检查，RTL 与实板各有独立的验收结果。

## 3. 可执行流程

首次运行可用[自带的分类器](../../../tools/tinynpu/v1/README.md#快速上手)生成样本。本节以用户提供的模型和预处理数据为例。完整的选项、类型、默认值和参数组合见[命令行参数](../../../tools/tinynpu/v1/README.md#命令行参数)，在应用中批量转换模型可调用 [Python 接口](../../../tools/tinynpu/v1/README.md#python-接口)。

### 3.1 环境准备

在 WSL/Linux 仓库根目录运行。以下示例使用 Python 3.12、宿主 C/C++ 编译器以及仿真所需的 Icarus Verilog 和 Verilator。PyTorch 导出时另行安装与训练工程匹配的 PyTorch。

[依赖文件](../../../tools/tinynpu/v1/requirements.txt) 固定 NumPy、ONNX 和 ONNX Runtime 的版本。与 LiteRT/Vela 评估使用不同的 Python 环境。PyTorch 导出使用静态 opset 17，兼容 `nn.Module` 和 TorchScript。

```bash
python3.12 -m venv ~/venvs/tinynpu
source ~/venvs/tinynpu/bin/activate
python -m pip install -r tools/tinynpu/v1/requirements.txt
python -m tools.tinynpu --help
```

板级测试仍通过 Windows PowerShell 的 `sdk` 脚本和已安装的 Gowin EDA 执行。

### 3.2 输入模型和数据约定

- 静态 FP32 ONNX，单一模型输入，batch=1。图像输入为 NCHW `[1,C,H,W]`，分类向量为 `[1,C]`。模型输出可以是多个保活张量。
- 校准与验证文件均为 `.npy` 的 `float32` 数组，每行一个样本，形状为 `[N,C,H,W]` 或 `[N,C]`。若原始图像需要缩放、归一化、颜色转换，先按训练流程完成。校准和部署必须使用相同的预处理。
- 校准样本用于确定激活范围，独立验证数据用于评估量化精度。验证数据可选带有 `[N]` 整数分类标签。提供数据文件时，工具记录校准与验证样本哈希。
- `.pth` 的 state_dict 需要原始网络定义与训练一致的参数加载过程。PyTorch 可直接通过 Python API 导出 `nn.Module`，或使用已保存的可信 TorchScript 模型。

在训练工程中导入实际的 `YourNetwork` 定义后，可以直接导出已加载权重的模型。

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
  --out work/p1/my_model
```

`inspect` 输出优化后节点及静态张量形状。`compile` 对所有校准样本执行校准，将验证集中的前 `--samples` 个样本打包并计算误差，默认 3 个。输出目录应为新路径，以便不同模型、校准方案和构建结果可独立复现。未提供 `--validation` 时，误差报告标记为校准集冒烟测试。

有分类标签时加 `--labels labels.npy`。标签应覆盖完整验证集，Top-1 准确率按实际打包的样本统计。需要执行数值误差验收时加 `--max-error <阈值>`，输出反量化最大绝对误差超过阈值将使编译失败。不同任务的可接受误差由实际业务精度决定。

使用 `--no-fuse-residual` 可以关闭残差调度，同时保留窗口改写和裁剪。下面用相同的模型和数据比较首个样本的最终输出。指令数及调度见两份 `schedule.csv`。若没有适合融合的残差，两份程序可能相同。

```bash
python -m tools.tinynpu compile model.onnx --no-fuse-residual \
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
| `model.cmd` | 纯 NPU 包的 `tn_op_desc` 指令表，小端连续存放，每条 64 字节 |
| `model.hybrid`、`execution_plan.json` | 混合包的 TNHY 二进制计划及可读的 CPU/NPU 阶段清单 |
| `model.params`、`model.params2` | 第一、第二常量区可装载的数据（未使用区为零长度文件） |
| `schedule.csv` | 指令序号、算子、张量槽地址、参数地址和实际字节长度 |
| `manifest.json` | ABI、目标配置、模型和数据哈希、输入输出形状、量化域及地址、产物哈希、编译后算子统计及融合指令数 |
| `sample_XXXX.cmd*` 或 `sample_XXXX.hybrid*` | 样本对应的指令或计划、参数及按实际布局打包的 `.rgbx` 输入 |
| `sample_XXXX.reference.tensors` | 主机 C 整数参考的各条指令输出，包含通道补齐，视图写入后跟踪完整父张量 |
| `sample_XXXX.gold` | C 整数参考的最终物理输出，按模型输出顺序拼接 |
| `accuracy.json` | FP32 图优化误差、逐层及输出反量化误差、适用时 Top-1 对照 |
| `plan.json` | 当前 UART 板测工具兼容的命令、参数、样本、CRC 和输出 heads 计划 |
| `rtl_verification.json` | RTL 逐张量校验、周期、读写字数和 54 MHz 换算的耗时 |

`instruction_quantization.json` 记录纵向步长 `stride`，显式窗口另存 `window.{kh,kw,sx,dy,dx}`。残差融合记录 `fused_intermediate` 和 `mid_scale`。纯 NPU 编译时，`manifest.json` 的 `parameterized_window_commands`、`fused_clipping_commands`、`fused_residual_commands` 可同时统计同一条指令，总数看 `command_count`。`window_rewrites`、`view_optimizations`、`view_commands` 和 `ew_commands` 可用于核对优化决策。

### 3.5 打包实际输入

模型逻辑输入仍采用校准时的 NCHW 或 NC。部署时以清单中的布局与字节数为准。下面使用第一个验证样本重建输入并与编译器文件比较。

```python
import json
from pathlib import Path
import numpy as np
from tools.tinynpu.reference import quantize_input

package = Path("work/p1/my_model")
manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
info = manifest["input"]
sample = np.load("validation.npy", allow_pickle=False)[:1]
data = quantize_input(sample, info["scale"], info["zero"], layout=info.get("layout"))
assert len(data) == info["bytes"]
suffix = "hybrid" if manifest["format"] == "hybrid_v1" else "cmd"
assert data == (package / f"sample_0000.{suffix}.rgbx").read_bytes()
```

默认打包为 NHWC4，用输入零点补齐通道。若 `input.layout.format` 是 `mono2x2`，按 `borders` 指定的上、下、左、右四侧先补零点，再按左上、右上、左下、右下顺序组成四个通道。物理高宽和通道数见 `physical_shape`。为这一布局变换的首层权重须与输入配套。

### 3.6 RTL 和 FPGA 验证

在 WSL 中执行以下命令。

```bash
python -m tools.tinynpu verify work/p1/my_model
```

`verify` 先核对部署文件哈希，再运行 BL4 RTL，比较 C 参考和 RTL 的逐张量记录、SDRAM 最终输出及写字数。视图跟踪包含父张量，DMA 写回只统计有效切片，按 `schedule.csv` 的 `bytes` 列核对。`--existing` 只检查已有仿真产物。验证通过后生成 `rtl_verification.json`。

若包内有 `plan.json`，在仓库根目录打开 PowerShell，替换实际串口。`-Suite` 对应 `work/p1/` 下的子目录名，只能使用英文字母、数字、下划线和连字符。**板测脚本会临时配置 FPGA 并覆盖 SDRAM 测试区。**

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\yolo-board.ps1 -Npu -Suite my_model -Port COM27 -Repeat 2
```

[yolo-board.ps1](../../../sdk/yolo-board.ps1) 从 `work/p1/<suite>/plan.json` 读取板测清单，默认构建并加载 `sdk/out/yolotest.frame`。板测固件要求输入从槽 A 起点上传，长度至多 224×224×4 B。输入超限时，模型包仍可用于自定义应用，编译器会省略板测清单。

[板端推理服务](../../../sdk/app/u55_models/board_app.c) 将参数、打包输入和指令或计划写入 SDRAM。编写自己的 Ibex 应用时，下表给出从模型文件到 SDK 的对应关系。

| 文件 | SDRAM 位置 | 固件操作 |
| --- | --- | --- |
| `model.params`、`model.params2` | `0x30000000`、`TN_PARAM2` | 分别装入非空参数区，同一模型可跨样本复用 |
| 样本 `.rgbx` 或第 3.5 节打包的输入 | `manifest.json` 的 `input.address` | 每次提交前按 `input.bytes` 装入 |
| `model.cmd` | `TN_LIST` | 用清单的 `command_count` 调用 [`tn_submit(TN_LIST, count)` 和 `tn_wait`](../../../sdk/bsp/tiny_npu.c) |
| `model.hybrid` | `TN_LIST` | 调用 [`tn_hybrid_run`](../../../sdk/bsp/tiny_npu_hybrid_driver.c) 执行 CPU 阶段和 NPU 指令段 |

执行成功后，按 `manifest.json` 的 `outputs` 顺序从各个 `address` 读取 `bytes` 字节，与样本 `.gold` 逐字节核对。业务推理按各自的量化参数解码，忽略补齐的通道。可参考[多输出解码示例](../../../tools/tinynpu/v1/README.md#python-接口)。UART 命令与回读细节见[使用手册](npu_usage_zh.md#72-uart-测试协议)。

## 4. 编译规则与优化策略

### 4.1 FP32 图优化

前端先调用 ONNX checker，要求 ONNX IR 版本至少为 4，拒绝稀疏初始化器和控制流子图。然后冻结作为输入暴露的常量，折叠常量表达式，处理 Identity，在语义允许时合并推理态 Conv 和 BatchNormalization。最后再次清理 Identity，执行严格形状推断和一致性检查。

对输出通道 `o`，令 `t[o] = gamma[o]/sqrt(var[o]+eps)`，则折叠后权重和偏置为 `w'[o] = w[o]*t[o]`、`b'[o] = (b[o]-mean[o])*t[o]+beta[o]`。折叠必须保持分支消费者和图输出不变。

图中 Constant 可以转为 initializer，布局等价的静态变形可作为张量别名。编译完成前逐个验证样本用原始浮点模型与优化模型核对输出，以及时发现错误的图重写。

### 4.2 后训练量化（PTQ）

激活使用有符号 INT8 逐张量仿射量化。对普通校准张量，[`affine_range`](../../../tools/tinynpu/v1/quantization.py) 将观测区间扩展到包含零，取 `lo = min(0, min(x))`、`hi = max(0, max(x))`。非全零张量取 `S = (hi - lo) / 255` 和 `Z = clamp(-128 - round_away(lo / S), -128, 127)`。全零张量取 `S=1, Z=0`。算子要求固定或共享量化域时，以 `quantization.json` 的实际值为准。

权重使用逐输出通道对称 INT8 量化，零点固定为 0。每个输出通道取 `Sw[o] = max(abs(w[o])) / 127`。当某个输出通道的核全为零时，使用 `Sw[o] = Sy / (128 × Sx)` 以保留偏置精度。下面给出无残差卷积的量化关系，`round` 表示最近值且半值远离零，`clamp` 将结果饱和到 INT8。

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

当前采用最近值、半值远离零的量化舍入，权重范围采用对称 `[-127,127]`，激活范围包含实数零，零点为 `[-128,127]` 中的整数。定点乘数选择可用的最大合法右移位数，按保守累加上界检查乘数近似误差与 INT32 溢出风险。NPU 的 ADD/SUB 分别检查左右两项的 INT32 范围，RTL 将两项符号扩展到 34 位再求和或求差、加输出零点，最后饱和到 INT8。

### 4.3 从 ONNX 到描述符

分配给 NPU 的每一步均需满足 [ISA](npu_isa_zh.md) 的形状、量化、对齐、地址和标志约束。未注册或越界的节点会报告编译错误。普通卷积和逐通道卷积每个输出通道组的权重顺序分别为 `[ky,kx,ic,lane]` 和 `[ky,kx,lane]`。编译器保留逻辑通道数，对需要对齐的硬件通道进行补齐，并逐采样点检查 MAC 未使用输入通道的权重为零。Concat 不能在两个真实通道段之间插入补齐值。

| ONNX 算子或子图 | 主要映射及约束 |
| --- | --- |
| Conv、Conv+BN、Conv+ReLU/Clip | 固定路径优先选 PW、CONV3（RGB 3×3）、DENSE3、DW（3×3）、DW5。1×1 点卷积若输出空间为 1×1 且输出通道数非 4 的倍数，可选 FC。纯 NPU 的其他合法窗口使用带 `TN_F_WINDOW` 的 DENSE3 或 DW，包括 1×1 步长 2 |
| Gemm、MatMul | 静态权重向量 FC，支持输出尾通道和后继裁剪 |
| Add、Mul | 同形动态输入保留 ADD/MUL。ADD 可参与卷积残差融合。部分常量标量算术可转为 LUT |
| 广播 Add/Mul、动态 Sub/Min/Max | EW 要求两路同秩，至少一路是完整输出形状。另一路支持 H、W、C 轴的组合广播。左广播 Sub 使用反射 LUT 与加法，Min/Max 必要时先重量化 |
| Relu、Clip、Sigmoid、Tanh、HardSigmoid、HardSwish、LeakyRelu、Abs、Neg | 裁剪或共享 LUT。符合条件的 `Sigmoid(x)*x` 可合成为 SiLU 表 |
| GlobalAveragePool、ReduceMean | GAP，只归约 H/W |
| MaxPool、AveragePool | 局部池化核高宽各 1–5，两轴步长相同，取 1 或 2。5×5、步长 1、四侧补边 2 的 MaxPool 使用 `MAX5`，其他合法最大池化使用 `MAXPOOL`。局部池化每侧补边至多 2 且须小于对应核长，使用向下取整。平均池化忽略补边样本，覆盖整幅输入且无补边时可用 `GAP` |
| Concat、Slice、Split | 连续且对齐的通道段，按需重量化或改写为通道视图 |
| Resize | 高宽各放大 2 倍。最近邻复制映射到 `UP2`，`linear + asymmetric` 映射到 `BILINEAR2`，后者输入行距 ≤ 2047 字。两者保持量化域 |
| Softmax | 1×1×C 或 NC 分类向量，沿通道轴运算 |
| Identity、Flatten、Reshape | 布局保持的静态别名，如 1×1×C 与 NC 之间的转换 |

TNHY 的 NPU 段只接受固定窗口，不支持 `EW`、`F_VIEW` 和 `F_WINDOW`。对于无补边的 1×1、步长 2 点卷积，混合路径可先用仅中心权重为 1 的 DW 下采样，再发射 PW 或 FC。

纯 NPU 的 `UP2` 和 `BILINEAR2` 可输出至多 448×448 像素。分配时按完整的 `Ho × Wo × align4(C)` 字节数检查输出槽容量。例如，224×224×3 放大后占用 802,816 字节，可放入主槽 A 或 B。混合计划的 NPU 段仍限每条指令输出 65,535 像素，超出时编译器尝试使用 [CPU Resize](npu_hybrid_zh.md)。双线性插值遇到恰好半个量化步长的结果时，NPU 对原始 INT8 码舍入，CPU 先减去零点再舍入。零点非零时两条路径可能相差 1 个量化步长，验收应与同一执行路径的参考输出比较。

### 4.4 纯 NPU 优化的生效条件

1. **窗口。** 原生显式窗口每轴步长和膨胀率各为 1 或 2，四侧补边各为 0–7 且小于对应有效核长。普通卷积的核高宽各为 1–16，`Kh×Kw×Cin≤2044`，这里的 Cin 是物理通道数。逐通道卷积的核高宽各为 1–8，通道倍率为 1，纵向有效核长超过 8 时输入宽度至多 114。卷积输入和输出高宽均不超过 224。
2. **改写。** [窗口变换](../../../tools/tinynpu/v1/optimizations/window_rewrite.py) 可以对较大膨胀率在权重中插零，将部分分组卷积展开为普通卷积，或将两轴步长 4 拆成步长 2 的卷积和 1×1 步长 2 的采样。`--max-weight-expansion` 限制单层逻辑权重的增幅，默认 6 倍，在 OC4 补齐前统计。提高上限仍需满足窗口和 SDRAM 容量约束。
3. **残差。** [调度器](../../../tools/tinynpu/v1/optimizations/residual_fusion.py) 从同形 ADD 的两侧选取结果只被该 ADD 使用的 CONV3、PW、DW、DENSE3 或 DW5。可将生产者推迟到 ADD 位置。它权衡省去中间写读的收益与失去权重预取的开销，并复核槽容量。融合保留中间 INT8 舍入及两路缩放，顺序为卷积、可选残差、裁剪、SiLU。`Conv → ReLU → Add` 不能随意交换顺序。
4. **单通道入口。** [输入重排](../../../tools/tinynpu/v1/optimizations/mono_input.py) 要求首层独占单通道输入、普通卷积核的两个边长均为偶数、两轴步长均为 2 且无膨胀。将 2×2 的输入块与权重一起改排，改用步长 1 的卷积。
5. **视图和激活。** [打包后优化](../../../tools/tinynpu/v1/optimizations/tensor_views.py) 固定模型输出地址，按张量版本检查父槽存活期。只有通道对齐、分支消费者、量化域、字段和槽容量兼容时才省去拷贝。相邻查表可按字节索引合成。将 SiLU 表并入前一条指令还要求 Q4.4 量化域和全部表项精确匹配。

### 4.5 SDRAM 分配

| 资源 | 当前约束 |
| --- | --- |
| 第一常量区 | `0x30000000`–`0x3038ffff`，0x390000 字节 |
| 主特征图槽 A/B/C | 起点依次为 `0x30390000`、`0x304d0000`、`0x30610000`，各 `0x140000` 字节。输入使用 A |
| 可选第二常量区 | `0x30630000`–`0x3074ffff`，0x120000 字节。整图 C 槽容量随之限制至 128 KiB |
| 指令列表 | `0x30750000`–`0x3075ffff`，纯 NPU 最多 1024 条。混合包的头部、阶段表和 NPU 描述符共用这 64 KiB |
| 扩展槽 | `0x30760000` 起的 10 个 64 KiB 张量槽 |

以依赖关系和最后使用位置判断每个张量的存活周期，从能容纳数据的未占用槽中选择容量最小的槽，最后一次使用完成后才能回收。量化参数及 OC4 权重必须完整落于合法常量区，Softmax/LUT 表使用第一常量区。模型输出保持至执行结束。第一常量区无法容纳所有记录时，后端对可移动的完整权重记录求解离散容量分配，在两个参数区内按指令顺序连续打包，并相应收缩 C 的容量。

槽位按完整物理张量计算，INT8 的 `H × W × C` 占 `H × W × align4(C)` 字节。还要为计算当前步骤保留正在读取的输入和待写入的输出。当模型无法放入固定槽位或常量区时，编译器报告内存瓶颈。通用编译不自动插入空间分块或参数分页。固定 3×3 的手动分块可参考 [SDK 使用手册](npu_usage_zh.md)。

## 5. 回归入口和限制

### 5.1 验证入口

```bash
python -m tools.tinynpu.selftest --out work/p1/tn_onnx_selftest --rtl
python -m tools.tinynpu.selftest --torch --out work/p1/tn_torch_selftest --rtl
python -m tools.tinynpu.selftest --mobilenetv2 --out work/p1/tn_mbv2_selftest --rtl
bash dv/run_p7.sh
```

首条命令生成有独立校准和验证输入的小型残差分类网络。第二条需安装 PyTorch，第三条另需配套的 torchvision，使用随机初始化的 MobileNetV2 对比开启和关闭残差调度的输出。最后一条运行 [编译器专项](../../../dv/run_p7.sh)，包含广播、窗口、残差、视图和定向图组合。

如果修改了编码或算子映射，可以先运行较小的定向检查。

| 改动内容 | 验证命令 | 检查重点 |
| --- | --- | --- |
| 指令字段与物理空间 | `python -m tools.tinynpu.isa_selftest` | 将 Python 编码交给 C 模型检查，覆盖 22 个操作码、56 种卷积标志组合、40 种 EW 运算与广播组合及视图、第二参数区 |
| 池化和缩放 | `python -m tools.tinynpu.window_selftest --out work/test_pool_resize --rtl` | 比对独立 NumPy 结果、C 模型和 RTL，覆盖 MAX5 与 448×448 放大 |
| 混合图 | `python -m tools.tinynpu.hybrid_selftest --out work/test_hybrid --rtl` | 验证分区、CPU 回退与张量别名。使用新目录并加 `--cpu-only` 可单测纯 CPU 计划 |

### 5.2 扩展一个 ONNX 算子

1. 先查[指令集](npu_isa_zh.md)能表达的形状、量化域和舍入语义。如果可以复用现有指令，在 [`lower.py`](../../../tools/tinynpu/v1/lower.py) 注册处理函数，按算子类别放入对应模块。
2. 在转换函数中检查属性、输入秩、常量和输出形状。通过 `LoweringContext.emit` 生成步骤，在 [`validation.py`](../../../tools/tinynpu/v1/validation.py) 校验指令约束。保留可定位到源节点的失败原因。
3. 若需要 CPU 回退，核对 [CPU 注册表](../../../tools/tinynpu/v1/cpu_fallback.py)及 [SDK 运行时](../../../sdk/bsp/tiny_npu_hybrid.c) 的描述符和算术支持。若需要新 NPU 操作码，则需同步 SDK 头文件、C 模型和 RTL，见[硬件设计](npu_design_zh.md)。
4. 添加可执行的最小 ONNX 图，覆盖正常值、边界形状、非法组合和多消费者分支。比较独立参考、编译产物与 RTL 的输出，并在改变融合时对照拆分路径。

### 5.3 支持范围

当前通用前端要求静态 batch=1、单输入 FP32 ONNX 和静态 SDRAM 分配。多输入、动态形状、通用 QDQ 图及任意量化格式不能直接导入。定向图通过率、C/RTL 逐字节一致性、独立数据集精度和实板耗时应分别验证。针对公开模型的验证步骤见 [验证说明](npu_verification_zh.md)，历次评测见 [历史摘要](npu_history_zh.md)。
