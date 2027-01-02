# 将 TFLite 转成 TinyNPU v2 模型包

输入为已有量化参数的 `.tflite`，输出面向 Tang Nano 20K 上的 TinyNPU v2 A+B，ABI `0x544e0200`。解析使用 Vela 的 TFLite FlatBuffer 定义。命令流和参数都由本仓库的 TinyNPU 后端生成，无需导出 ONNX、重新训练或为 INT8 模型另做校准。

## 安装与第一次转换

在 Linux 或 WSL 的仓库根目录运行，需 Python 3.12 和提供 C11 的 `cc`。转换期间会临时编译 v2 C 模型。依赖与已有 ONNX 前端的 NumPy 版本不同，建议分开安装。

```bash
python3.12 -m venv ~/.venvs/tn2-tflite
source ~/.venvs/tn2-tflite/bin/activate
python -m pip install -r tools/tinynpu/v2/tflite/requirements.txt
python -B -m unittest discover -s tools/tinynpu/v2/tflite -t . -p '*test*.py' -v
```

以 [ST Visual Wake Words 的 MobileNetV1 0.25 96×96](https://github.com/STMicroelectronics/stm32ai-modelzoo/tree/1423c78953a830903485135febe1dd98ff31aed8/image_classification/mobilenetv1/Public_pretrainedmodel_public_dataset/visual_wake_word/mobilenetv1_a025_96) 为例。下面的命令下载 LFS 数据并核验摘要。输出目录须尚未创建。

```bash
mkdir -p work/tflite
rev=1423c78953a830903485135febe1dd98ff31aed8
model=work/tflite/vww.tflite
path=image_classification/mobilenetv1/Public_pretrainedmodel_public_dataset/visual_wake_word/mobilenetv1_a025_96/mobilenetv1_a025_96_int8.tflite
curl -fL "https://media.githubusercontent.com/media/STMicroelectronics/stm32ai-modelzoo/$rev/$path" -o "$model"
echo "597a384c8c2c8a1276f04702f25013b7838f2f814f1ca7c174d295b73e3d6b7b  $model" | sha256sum -c -
python -B -m tools.tinynpu.v2 tflite "$model" --out work/tflite/vww --max-error 0
python -B -m tools.tinynpu.v2 inspect work/tflite/vww
```

省略 `--input` 时使用原始编码全为 0 的单个样本。传入 `--input x.npy` 时需包含 batch 维并严格匹配所选接口的形状和 dtype。图像解码、缩放及应用侧输入标准化由调用方完成。工具会在写包前运行 v2 C，和 LiteRT 的 `BUILTIN_REF` 对照所选接口的每个输出。默认记录差异，加 `--max-error 0` 要求该样本所有元素相等。阈值对 INT8、UINT8 输出用量化码，对 FLOAT32 输出用实际浮点数。对于多输出模型，每个输出都要满足阈值。一个样本相等无法表明数据集精度，优化版 LiteRT 内核的舍入也可能与参考内核不同。

## 三种执行方式

| 选项 | 模型输入与输出 | 推理时的分工 | 板端计划 |
|---|---|---|---|
| 默认 | 与原 TFLite 相同 | 图内算子全部在 NPU，遇到主机操作或不支持的节点时停止 | `plan.json` |
| `--npu-io` | 采用量化核心的 8 位张量，可能改变形状、布局和 dtype | 只允许省去边界量化、反量化、输入转置与形状处理。应用直接提供正确布局、尺度和零点的量化输入，直接消费量化输出 | `plan.json` |
| `--staged` | 与原 TFLite 相同 | 优先尝试整图，随后尝试只在主机处理接口，最后选择一个 NPU 区域。PC 执行剩余算子 | 协同包用 `npu/plan.json`，只含此次样本的 NPU 段 |

最后两个选项互斥。无主机算子时都生成标准整图包。板载 Ibex 仍负责收发与提交。协同包没有为 Ibex 生成 CPU 算子代码。

```bash
# FP32 边界、内部 INT8，直接提供量化输入
python -B -m tools.tinynpu.v2 tflite net.tflite --npu-io --input codes.npy --out work/tflite/core

# 保留原接口，允许 PC 参与
python -B -m tools.tinynpu.v2 tflite net.tflite --staged --input original.npy --out work/tflite/mixed
python -B -m tools.tinynpu.v2 inspect work/tflite/mixed
```

`--npu-io` 会在清单的 `tflite.omitted_io` 记录原始接口、跳过的节点以及量化核心范围。若原模型末端为反量化，核心输出的实值可按 `(code - zero) * scale` 解释。若原图有输入转置，必须按工具打印的布局准备输入。

对于带多个独立 `DEQUANTIZE` 输出的检测网络，`--npu-io` 保持设备可读的原输入，按原输出顺序返回各量化张量。若原接口整图受限，`--staged` 可以只在 PC 上反量化这几个张量。清单 `tflite.region.host_indices` 列出这些节点的原始编号。它们可能分散在图中，此时 `[start, end)` 还需扣除这些节点。例如 ST YOLOX-N 480 的 COCO 80 类模型将第 201、171、231 号节点留在 PC，其他 229 个节点全部交给设备。

普通分段以卷积、深度卷积、全连接或可融合的图首量化与补边为入口。除 64 个节点以内的单输入、单输出候选，编译器还尝试截至首个失败节点或归约操作的长区间。按逻辑乘加次数优先选择一段，保留切分点外的活跃跳接，使用 LiteRT 执行其余前后段。`tflite.region` 记录零基左闭右开区间和前后段算子。部分模型仍只下放一层，乘加占比不能换算成加速比。

## 使用模型包

标准 `npu_v2` 包含 `model.cmd`、`model.params`、`model.params2`、`manifest.json` 和 `plan.json`。输入按最后一维补齐到 4 通道，参数区可以为空。`sample_0.cmd.rgbx` 是实际送入 NPU 的物理字节，`sample_0.gold` 和 `sample_0.reference.tensors` 来自 v2 C 模型。用 [现有验证流程](../../../../docs/npu/v2/verification_zh.md) 检查 RTL 和实板。

协同包 `tinynpu_v2_tflite_staged` 在 `npu/` 内放置标准设备包，并在外层保留 `model.tflite`、`input.npy` 和 `outputs.npz`。要换输入或取得原图输出，请从外层运行。以下接口也适用于整图。

```python
from pathlib import Path
import numpy as np
from tools.tinynpu.v2.tflite.package import infer, inspect_package

folder = Path("work/tflite/vww")
info = inspect_package(folder)
spec = info["tflite"]["input"]
x = np.zeros(spec["shape"], dtype=spec["dtype"])
for tensor_id, values in infer(folder, x).items():
    print(tensor_id, values.shape, values.dtype, values.ravel()[:8])
```

`infer(folder)` 重放留存样本，默认使用 v2 C。提供 `run(program, packed_input)` 回调可连接自己的设备驱动。回调读取 `program.cmd`、`params`、`params2`、`heads`，接收已打包的输入字节，按 `heads` 顺序拼接各输出的 `bytes` 个物理字节并返回。量化数据采用 NHWC4，浮点输出为连续小端 binary32。使用 `infer` 返回的字典时按原图张量编号取值，使用量化接口时按核心张量编号取值。

## 编译器如何使用现有 v2 指令

| 图中遇到的限制 | 转换方法 | 约束 |
|---|---|---|
| 大图首层 | [分块](tiling.py)按输出区域反推带重叠的输入块，必要时连做三层 | 限匹配的卷积前缀。中间值不得被其他分支读取 |
| 跳接与多个输出 | [分配器](placement.py)保留所有输出，在长跳接的空闲期用 MOVE 存入槽尾，使用前恢复 | 同时校验参数区、张量生存期、MOVE 偏移和指令数 |
| 浮点输出 | [设备输出](device_io.py)用 PW 复制通道，查表生成每个浮点数的四个字节，必要时 MOVE 去掉填充 | 只用于 INT8 末端反量化，浮点输入量化仍需主机 |
| 大核最大池化与拼接 | [路由](routing.py)复用居中 5×5 池化结果得到 9×9 和 13×13，分次拼接并用 PW 压紧通道 | 仅在量化域及边界语义匹配时转换 |
| 半像素双线性插值 | [插值](resize.py)组合 UP2、边缘复制与 DW | 2 倍放大，逐阶段保留原舍入规则 |
| 激活和逐元素计算 | [查表](elementwise.py)按 LiteRT 参考内核枚举 INT8 编码，折叠 Swish、LeakyReLU 等 | 动态 MUL 要求全部 65,536 对输入通过 |
| 音频与长向量 | [时间轴重排](temporal.py)、[宽全连接](wide_fc.py)及空间均值转置加 PW | 只接受可用现有累加器一次完成舍入的映射 |

可在 `manifest.json` 查看 `tflite.flags`、`lowered_operators`、每条指令对应的节点和参数大小。完全相同的权重、偏置和量化参数记录可共用存储。

## 适用范围

- 单子图，静态 batch 1，原图单输入。整图和主机协同都可保留多个输出。仅接受已满足形状和内存约束的模型。
- 支持对称 INT8 核权重、按张量或输出通道量化、INT32 偏置、按张量量化的 INT8 激活。支持部分 UINT8 偏移变换。纯浮点网络需要先量化。
- 支持的子集包括 Conv2D、DepthwiseConv2D、FullyConnected、Add、MaxPool、全局 AveragePool、空间 Mean、通道拼接、2 倍放大、部分 LUT 和 Softmax。部分静态形状操作和卷积前 PAD 可折叠。具体限制见 [compiler.py](compiler.py)。
- 设备段受通道、单条指令尺寸、张量生命期、参数分区和指令流长度共同限制。编译失败时检查节点编号、算子和异常信息。若文件开头是 Git LFS 指针，需要先取得真实模型。

[ST 模型逐项核验](../../../../docs/npu/v2/stm32_modelzoo_zh.md) · [v2 编译和包格式](../../../../docs/npu/v2/codegen_zh.md)
