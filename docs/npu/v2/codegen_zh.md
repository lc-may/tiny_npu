# TinyNPU v2.0 编译与模型包

[v2 开发与验证](README.md) · [编译入口](../../../tools/tinynpu/v2/__main__.py) · [模型打包](../../../tools/tinynpu/v2/codegen/__init__.py) · [命令编解码](../../../tools/tinynpu/v2/isa/__init__.py)

v2.0 复用 [v1 的 ONNX 编译流程](../v1/npu_toolchain_zh.md)，包括浮点图规范化、窗口改写、校准、INT8 量化、残差融合和张量布局优化。后端把每个算子的参数写入可复用配置，发出 `LAUNCH`，最后追加 `END`。仅接受纯 NPU 计算图。

## 紧凑版量化与内存计数

ONNX 的默认校准和已有 P7 模型包保持原量化规则。具有原始量化比例的图可显式调用 [compile_q31](../../../tools/tinynpu/v2/graph/q31.py) 和 [compile_add16](../../../tools/tinynpu/v2/graph/add16.py)。输入为融合后的 64 字节描述符序列。第一步按 LAUNCH 索引指定每个输出通道的卷积有效比例，融合残差使用相加前的中间比例。第二步按左右分支的实际顺序传入三个张量的比例。中间产物已编码，调用 `decode` 还原描述符后再交给下一步。

```python
from tools.tinynpu.v2.graph.add16 import compile_add16
from tools.tinynpu.v2.graph.q31 import compile_q31
from tools.tinynpu.v2.isa import decode

model = compile_q31(desc, params, conv_ratios, params2=params2, raw_gap=verified_average_pools)
stream = compile_add16(decode(model.stream), add_domains)
```

部署时一起替换 `stream`、`model.params` 和 `model.params2`。只有已核对输入输出量化域相同的全局平均池化才可加入 `verified_average_pools`。共享通道表需要先拆分。不满足移位或全输入数值条件时，编译器会拒绝转换。完整示例与原始模型绑定见 [q31.py](../../../dv/npu/v2/q31.py) 和[复跑说明](quant_exact_zh.md)。

缓存缩小可能改变 DMA 读字数。通过 [suite.prepare](../../../dv/npu/v2/suite.py) 导入旧测试包时会用当前 C 模型重新计数。复验旧位流的包用 [compact.py](../../../dv/npu/v2/compact.py) 复制到新目录，保留旧包和金标。

## v2 图改写及算子接口

ONNX 入口会先处理[静态单元素轴](../../../tools/tinynpu/v2/graph/shapes.py)。可见边界必须保持相同 NHWC4 物理索引。对发生改写的图，校准前用 ONNX Runtime 逐样本核对浮点输出，清单分别保留原图与实际 PTQ 输入的 SHA-256。

其余[图工具](../../../tools/tinynpu/v2/graph/)提供显式 Python API。调用方选择量化域、形状、常量与张量槽，在同一命令流内复用时须先安排地址和生命周期，不能把已有 END 的两个字流直接拼接。适用范围和三端样例见[功能覆盖表](coverage_zh.md)。例如固定量化域的 ELU 可生成一条 LUT 计算指令。

```python
from tools.tinynpu.v2.graph.activations import compile_activation
from tools.tinynpu.v2.isa import decode

stream, params = compile_activation("ELU", (8, 8, 16), (1/16, 0), (1/32, -10))
assert len(params) == 256 and len(decode(stream)) == 64
```

默认把常量写到 BASE、输入写到 A、结果读自 B。更复杂的布局操作请使用返回值中的输入和输出地址。VWW 的[量化后等价裁剪](../../../tools/tinynpu/v2/graph/prune.py)需要显式选择，原图性能测试不会自动改变工作量。

## 可复现示例

在仓库根目录的 Linux 或 WSL 环境运行。使用安装了 [ONNX 依赖](../../../tools/tinynpu/v1/requirements.txt) 的 Python 和支持 C11 的 `cc`。每次选择新的输出目录。

```bash
mkdir -p work
demo=$(mktemp -d work/tn2-XXXXXXXX)
python -B -m tools.tinynpu.v1.selftest --out "$demo/fixture"
python -B -m tools.tinynpu.v2 compile "$demo/fixture/classifier.onnx" \
    --calibration "$demo/fixture/calibration.npy" \
    --validation "$demo/fixture/validation.npy" --out "$demo/compiled"
python -B -m tools.tinynpu.v2 convert "$demo/fixture/package" --out "$demo/converted"
python -B -m tools.tinynpu.v2 inspect "$demo/compiled"
python -B -m tools.tinynpu.v2.isa disasm "$demo/compiled/model.cmd"
cmp "$demo/compiled/model.cmd" "$demo/converted/model.cmd"
```

`compile` 从静态 FP32 ONNX 重新编译。可用 `--no-fuse-residual` 关闭残差融合，或用 `--max-weight-expansion` 限制窗口改写的权重增长。`convert` 直接读取已有的 `tinynpu_v1` 纯 NPU 包，保留校准结果、权重、量化参数和样本，无需重新校准。混合计划和重复转换的 v2 包会被拒绝。

## 读取模型包

| 文件或字段 | 含义 |
| --- | --- |
| `manifest.json` | `target=tinynpu_v2`，`abi=0x544e0200`，`format=npu_v2`。记录来源、样本和各文件的 SHA-256 |
| `model.cmd`、`sample_*.cmd` | 小端 32 位字流，含 `SET24`、`SET32` 及其载荷、`LAUNCH` 和 `END` |
| `command_count`、`case.count` | `LAUNCH` 数量，与原图节点数可能不同 |
| `command_words`、`case.words` | 命令流总字数，含载荷与 `END`。提交给 v2 硬件时传入这一值 |
| `command_bytes`、`case.cmd.length` | 命令流字节数，等于 `4 × case.words` |
| `plan.json` | 输入符合板端装载范围时生成。各传输段分别记录偏移、字节数和 CRC32 |
| `sample_*.gold`、`sample_*.reference.tensors` | v1 C Model 给出的预期输出及中间张量 |
| `v1_accuracy.json` | 原 v1 整数参考与浮点输出的误差报告 |

示例分类器有 6 次启动。v1 占 384 B，v2.0 占 69 个字，共 276 B。指令长度只衡量取指数据量，实际周期还取决于执行和访存。

`inspect` 检查包版本、传输清单、摘要和解码一致性。`python -B -m tools.tinynpu.v2.codegen.selftest` 还覆盖输出目录保护与损坏包。用例验收仍需使用同一份 v2 命令和数据完成 [C Model、DV 与 FPGA 三重验证](README.md)。
