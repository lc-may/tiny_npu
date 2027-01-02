# TinyNPU v2 编译与模型包

[命令入口](../../../tools/tinynpu/v2/__main__.py) · [命令格式](isa_zh.md) · [C 模型](c_model_zh.md) · [MobileNetV2 逐步示例](mobilenetv2_zh.md)

## 选择入口

从仓库根目录运行 `python -B -m tools.tinynpu.v2`，后接下表子命令。生成包时 `--out` 指向未创建的目录。

| 子命令 | 输入和处理 | 参考输出 |
| --- | --- | --- |
| [`tflite`](../../../tools/tinynpu/v2/tflite/README.md) | 已量化 TFLite。默认要求保留输入输出且整图下放。`--npu-io` 暴露量化核心，`--staged` 允许 PC 运行前后段 | v2 C 与 LiteRT `BUILTIN_REF` 的逐输出比较 |
| `compile` | 静态 FP32 ONNX 与 `--calibration`。先处理[静态单元素轴](../../../tools/tinynpu/v2/graph/shapes.py)，再用 [v1 前端](../v1/npu_toolchain_zh.md)做图改写、INT8 校准量化、残差融合和布局优化 | v1 C 模型 |
| `convert` | 已有纯 NPU 的 `tinynpu_v1` 包。保留参数、校准结果和样本，重编码所有命令。拒绝混合计划及重复转换 | 保留原包金标 |
| `espdl` | 量化 `.espdl`，默认要求整图编译。用 `--target p4` 或 `s3` 指定舍入目标。输入取 `--input` 的 NumPy 文件或 `--example-root` 的示例，两者均省略时用零输入 | [整图打包](../../../tools/tinynpu/v2/espdl/package.py)逐项比较 v2 C 与 TinyNPU NumPy 参考可对照的中间量及全部输出，另列与 ESP 目标舍入的差异 |
| `inspect` | 根据包类型检查清单、数据完整性和命令，显示规模 | 不触发 DV 或实板测试 |

ONNX 改写前后须保持 NHWC4 物理索引，改写过的图在校准前用 ONNX Runtime 核对样本，清单记录两份图的摘要。`--no-fuse-residual` 关闭残差融合，`--max-weight-expansion` 限制窗口改写产生的权重增长。

ESP-DL 的 [`--staged`](../../../tools/tinynpu/v2/espdl/staged.py) 仍会先尝试整图。遇到不支持的图时，`compute` 优先下放计算，`uart` 控制传输，`wide` 增加宽位拆分，`native` 和 `native-uart` 使用 A+B 扩展。分段包格式为 `tinynpu_v2_staged`，含 `model.espdl` 和节点分工。其 `plan.json` 只重放本次输入产生的 NPU 片段，换输入须由 [staged.infer](../../../tools/tinynpu/v2/espdl/README.md) 重算主机部分及动态数据。

## 从图到命令

1. 确定物理布局、张量生命周期、权重和量化记录，生成每次启动 64 B 的描述符。显式[图工具](../../../tools/tinynpu/v2/graph/)还需调用方选择量化域和槽位。
2. [encode](../../../tools/tinynpu/v2/isa/__init__.py)比较相邻描述符的 D1～D15，仅为变化的字段发出 SET24 或 SET32。每个 D0 转成一次 LAUNCH，整条流末尾追加 END。合并子图时先还原描述符并重新分配地址，再统一编码。
3. `decode` 可恢复每次启动的完整描述符。编解码检查语法、保留位、操作码和长度。标志组合、地址跨度、形状和数值还须经过执行器检查。

### 显式量化改写

已有量化比例时可用 [compile_q31](../../../tools/tinynpu/v2/graph/q31.py) 和 [compile_add16](../../../tools/tinynpu/v2/graph/add16.py)。下例展示接口衔接，完整数据准备见 [DV 示例](../../../dv/npu/v2/q31.py)。

```python
from tools.tinynpu.v2.graph.add16 import compile_add16
from tools.tinynpu.v2.graph.q31 import compile_q31
from tools.tinynpu.v2.isa import decode

model = compile_q31(desc, params, conv_ratios, params2=params2, raw_gap=verified_average_pools)
stream = compile_add16(decode(model.stream), add_domains)
```

两份映射均按**融合后的零基 LAUNCH 索引**填写。每层 `conv_ratios` 取一个比例或 Co 项 `sx × sw[c] / sm`，sm 对融合残差取相加前的尺度。共享通道表须先拆分。`add_domains` 按左支、右支、输出提供三个尺度。`raw_gap` 仅列已核实同域的全局平均池化。部署时一并使用 `stream`、`model.params`、`model.params2`，重新生成参考和包摘要。详见[量化核验](quant_exact_zh.md)。

## 可复现示例

Linux 或 WSL 需要 [ONNX 依赖](../../../tools/tinynpu/v1/requirements.txt)与支持 C11 的 `cc`。以下命令从生成的分类器比较两条编译路径。

```bash
demo=$(mktemp -d)
python -B -m tools.tinynpu.v1.selftest --out "$demo/fixture"
python -B -m tools.tinynpu.v2 compile "$demo/fixture/classifier.onnx" \
  --calibration "$demo/fixture/calibration.npy" \
  --validation "$demo/fixture/validation.npy" --out "$demo/compiled"
python -B -m tools.tinynpu.v2 convert "$demo/fixture/package" --out "$demo/converted"
python -B -m tools.tinynpu.v2 inspect "$demo/compiled"
python -B -m tools.tinynpu.v2.isa disasm "$demo/compiled/model.cmd"
cmp "$demo/compiled/model.cmd" "$demo/converted/model.cmd"
```

此例 6 次启动，原始描述符共 384 B，命令流 69 字即 276 B。`cmp` 成功时无输出。命令缩短量只反映取指数据量。

## 读取整图包

| [包字段或文件](../../../tools/tinynpu/v2/codegen/__init__.py) | 含义 |
| --- | --- |
| `manifest.json` | `target=tinynpu_v2`，`abi=0x544e0200`，`format=npu_v2`，含输入输出、样本、文件摘要及来源 |
| `model.cmd`、`model.params`、`model.params2` | 命令、主参数、第二参数区。未使用的第二参数文件为空 |
| `command_count` / `command_words` / `command_bytes` | LAUNCH 次数 / 提交字数 / 传输字节数。板端分别对应 `case.count`、`case.words`、`case.cmd.length` |
| `plan.json` | 可由板端加载时生成，记录相对 SDRAM 基址的字节偏移、长度、CRC32 和输出地址。输入位于 A 且不超过一槽 |
| `sample_*.cmd.rgbx`、`sample_*.gold`、`sample_*.reference.tensors` | 物理输入、按输出顺序拼接的参考、逐次启动的物理张量。金标来源取决于编译入口 |
| `v1_accuracy.json` | 从 v1 继承的整数参考与浮点结果对照，适用于 ONNX 路径 |

运行 `python -B -m tools.tinynpu.v2.codegen.selftest` 可检查目录保护和损坏包处理。部署验收见[三端验证](verification_zh.md)。
