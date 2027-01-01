# tools.tinynpu.v1 使用手册

此前使用的 `python -m tools.tinynpu` 和 `tools.tinynpu.*` 导入路径仍指向 v1。以下示例显式指定版本。

[快速上手](#快速上手) · [准备模型与数据](#准备模型与数据) · [命令行参数](#命令行参数) · [读懂结果](#读懂结果) · [Python 接口](#python-接口) · [常见问题](#常见问题) · [编译器设计](../../../docs/npu/v1/npu_toolchain_zh.md)

`tools.tinynpu.v1` 在主机上把静态 FP32 ONNX 编译成 TinyNPU v1 模型包。默认生成 NPU 指令表 `model.cmd`，指定 `--hybrid` 后生成 CPU/NPU 执行计划 `model.hybrid`。两条路径都生成参数文件、输入布局、整数参考输出和精度报告。运行模型包的 Ibex 固件由 [SDK](../../../sdk/README.md) 构建。

## 快速上手

在 Linux 或 WSL 的仓库根目录运行以下 Bash 命令。首次编译需要 Python、[Python 依赖](requirements.txt) 和支持 `-std=c11`、`-iquote` 的主机 C 编译器，例如 GCC。编译阶段会在主机上构建并执行 [C 参考程序](reference_runner.c)，无需连接 FPGA。

```bash
python3.12 -m venv ~/venvs/tinynpu
source ~/venvs/tinynpu/bin/activate
python -m pip install -r tools/tinynpu/v1/requirements.txt
python -m tools.tinynpu.v1 --version
```

**从零生成一个可运行的分类器。** 下面的自测会创建一个小型残差网络、32 个校准样本、3 个验证样本及一份模型包。每次用新目录，后续示例在同一个终端里复用 `$demo`。

```bash
mkdir -p work
demo=$(mktemp -d work/tn-guide-XXXXXXXX)
python -m tools.tinynpu.v1.selftest --out "$demo/fixture"
python -m tools.tinynpu.v1 inspect "$demo/fixture/classifier.onnx"
python -m tools.tinynpu.v1 compile "$demo/fixture/classifier.onnx" \
  --calibration "$demo/fixture/calibration.npy" \
  --validation "$demo/fixture/validation.npy" \
  --samples 2 --max-error 0.06 --out "$demo/model"
cat "$demo/model/schedule.csv"
```

第二次编译使用全部 32 个样本校准，只打包前 2 个验证样本。当前示例生成 **6 条指令、1,392 字节主参数、0 字节第二参数**。`0.06` 是这个测试模型的验收值。自己的模型应根据输出单位和任务精度另定阈值。

**可选的 RTL 验证。** 另需 Bash、Make、主机 C++ 编译器、Icarus Verilog 和 Verilator 5。第一条命令运行仿真，第二条用同一批仿真文件重新比对。两条命令都应报告 `"result": "PASS"`。

```bash
python -m tools.tinynpu.v1 verify "$demo/model"
python -m tools.tinynpu.v1 verify "$demo/model" --existing
```

## 准备模型与数据

| 输入 | 文件与形状 | 用途 |
| --- | --- | --- |
| 模型 | 静态 FP32 `.onnx`，单输入 `[1,C,H,W]` 或 `[1,C]` | 固定 batch 为 1，允许多个运行时输出。若权重采用 ONNX 外部数据，保留模型引用的文件及相对路径 |
| 校准集 | `float32` 的 `.npy`，`[N,C,H,W]` 或 `[N,C]`，`N ≥ 1` | 收集所有校准样本的激活范围 |
| 验证集 | 与校准集相同的样本格式，样本数可不同 | 评估量化误差，并选取前若干项作为 C、RTL 和板测输入 |
| 分类标签 | 一维整数 `.npy`，长度等于**整个验证集**的样本数 | 仅用于单一 `[1,K]` 输出。类别编号为 `0` 到 `K-1`，顺序与验证样本一致 |
| TorchScript 示例输入 | `float32` 的 `.npy`，`[1,C,H,W]` 或 `[1,C]` | 固定导出时的输入形状 |

样本必须是有限数值。通道顺序、缩放、均值与方差处理要和训练、部署保持一致。编译器直接读取预处理后的浮点数组。以下示例假定 `images` 已完成预处理，形状为 `[N,H,W,C]`，前 100 张用于校准，后 20 张用于验证。

```python
import numpy as np

x = np.asarray(images, dtype=np.float32).transpose(0, 3, 1, 2)
assert len(x) >= 120 and np.isfinite(x[:120]).all()
np.save("calibration.npy", x[:100])
np.save("validation.npy", x[100:120])
np.save("labels.npy", np.asarray(class_ids[100:120], dtype=np.int64))
```

编译上面的分类验证集时，`--samples 20` 会对全部 20 张验证图统计精度。若省略该选项，报告只覆盖前 3 张。

```bash
python -m tools.tinynpu.v1 compile model.onnx \
  --calibration calibration.npy --validation validation.npy \
  --labels labels.npy --samples 20 --out work/p1/my_model
```

## 命令行参数

命令入口为 `python -m tools.tinynpu.v1 <子命令>`。顶层 `--version` 显示编译器版本，`-h` 或 `--help` 可放在顶层或子命令后。当前只生成 `target=tinynpu_v1`、`abi=0x544e0101` 的包，已移除 `--target`。旧包请从原始 ONNX 和数据重新编译。

### inspect

`python -m tools.tinynpu.v1 inspect MODEL` 只需一个 ONNX 文件路径。它校验模型，折叠常量和可合并的批归一化，打印节点类型、输入名和输出形状。此时尚未做窗口改写、INT8 量化、指令选择和内存分配。要判断模型能否部署，继续运行 `compile`。

### compile

`python -m tools.tinynpu.v1 compile MODEL --calibration CAL.npy --out DIR [选项]`

| 位置参数或选项 | 类型与默认值 | 作用与限制 | Python 参数 |
| --- | --- | --- | --- |
| `MODEL` | ONNX 文件，必填 | 源模型路径 | `model_path` |
| `--calibration` | `.npy` 文件，必填 | 所有校准样本均参与定标 | `calibration_path` |
| `--out` | 目录，必填 | 指定尚不存在的目录。父目录可自动创建 | `output` |
| `--validation` | `.npy` 文件，可省略 | 省略时复用校准集，报告标记为 `calibration_smoke` | `validation_path` |
| `--labels` | `.npy` 文件，可省略 | 需显式给出 `--validation`，仅用于分类准确率统计 | `labels_path` |
| `--samples` | 正整数，默认 `3` | 从验证集或复用的校准集取前 `min(请求数, 实际数)` 个样本。影响报告与包大小 | `samples` |
| `--cc` | 可执行文件名或路径，默认 `cc` | 用于构建主机 C 参考程序。只接收一个可执行文件，不附带编译参数 | `compiler` |
| `--max-error` | 有限非负浮点数，默认不设上限 | 对每个打包样本的每个最终输出，若反量化 INT8 与优化后 FP32 的最大绝对误差大于阈值则失败 | `max_error` |
| `--no-fuse-residual` | 开关，默认不传 | 传入后关闭卷积与残差 ADD 的融合，其他合法优化仍可生效 | `fuse_residuals=False` |
| `--max-weight-expansion` | 有限浮点数，默认 `6.0`，最小 `1` | 限制单层窗口改写后的逻辑权重元素数与原值之比，在 OC4 补齐前计算。仅纯 NPU 支持 | `max_weight_expansion` |
| `--hybrid` | 开关，默认不传 | 生成 TNHY-v1 计划，允许已注册的 CPU 回退。与 `--max-weight-expansion` 互斥 | `hybrid=True` |

**比较残差融合。** 用同一份输入编译两次，检查调度和输出。快速上手中的模型关闭融合后为 7 条指令，两份包的最终 INT8 输出应相同。

```bash
python -m tools.tinynpu.v1 compile "$demo/fixture/classifier.onnx" \
  --calibration "$demo/fixture/calibration.npy" \
  --validation "$demo/fixture/validation.npy" \
  --samples 2 --no-fuse-residual --out "$demo/split"
cmp "$demo/model/sample_0000.gold" "$demo/split/sample_0000.gold"
cmp "$demo/model/sample_0001.gold" "$demo/split/sample_0001.gold"
```

**选择混合执行。** 如果图需要 CPU 支持的 Resize、Pad、Sub、Transpose、MaxPool 或 AveragePool，可使用 `--hybrid`。TNHY 的 NPU 段不支持 EW、参数化窗口和通道视图。每种 CPU 算子也有[规格限制](../../../docs/npu/v1/npu_hybrid_zh.md)。两个设备都不能执行的节点会导致编译失败。

```bash
python -m tools.tinynpu.v1.hybrid_selftest --out "$demo/hybrid"
python -m tools.tinynpu.v1 compile "$demo/hybrid/model.onnx" --hybrid \
  --calibration "$demo/hybrid/calibration.npy" \
  --validation "$demo/hybrid/validation.npy" --out "$demo/mixed"
cat "$demo/mixed/execution_plan.json"
```

该示例有 5 条 NPU 指令和 7 个 CPU 算子，连续的 NPU 指令合并后共 10 个执行阶段。查看 `schedule.csv` 的 `device`、`stage_index`、`fallback_reason` 可定位每个 CPU 算子的回退原因。

### verify

`python -m tools.tinynpu.v1 verify PACKAGE [--existing]`

| 参数 | 默认行为 | 说明 |
| --- | --- | --- |
| `PACKAGE` | 必填 | 指向含 `manifest.json` 的完整模型包目录。保留清单列出的所有文件及其原始内容 |
| `--existing` | 默认重新运行 RTL | 传入后读取每个样本已有的 `.tensors`、`.sdram`、`.stats`，跳过仿真。仍检查原始包文件哈希、张量、最终输出及计数器 |

例如纯 NPU 首个样本需要 `sample_0000.cmd.tensors`、`sample_0000.cmd.sdram` 和 `sample_0000.cmd.stats`。混合包把 `.cmd` 换成 `.hybrid`。每份 SDRAM 镜像占 8 MiB。首次验证或 RTL 发生变化后，应执行完整的 `verify`。结果写入 `rtl_verification.json`。各阶段的比较对象和通过条件见[验证判定依据](../../../docs/npu/v1/npu_toolchain_zh.md#24-编译验收与验证边界)。

### export-torch

```bash
python -m tools.tinynpu.v1 export-torch model.ts --example example.npy --out model.onnx
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `model.ts` | 文件，必填 | 可信的 TorchScript 模块，须可由 `torch.jit.load` 加载 |
| `--example` | 文件，必填 | 具有实际输入形状的单个 FP32 样本，保留 batch 维 |
| `--out` | 文件，必填 | 写入静态 opset 17 ONNX 文件，命令行拒绝覆盖已有文件 |

另行安装与训练工程匹配的 PyTorch。只有 `state_dict` 时，先恢复网络结构并加载权重，再调用 [`export_torch`](../../../docs/npu/v1/npu_toolchain_zh.md#32-输入模型和数据约定)。导出后继续运行 `inspect` 和 `compile`。

## 读懂结果

先打开 `manifest.json` 找到输入、输出和程序格式，再按目的选择文件。[完整产物表](../../../docs/npu/v1/npu_toolchain_zh.md#34-文件格式与部署产物)列出每个文件的用途。

| 要回答的问题 | 查看位置 | 判读方法 |
| --- | --- | --- |
| 哪些指令真正执行了 | `schedule.csv`、`instruction_quantization.json` | 按从 0 开始的 `index` 对照张量名、地址、步长、零点、融合标志和权重参数。混合包同时看 `device` |
| 量化误差在哪里变大 | `accuracy.json` 的 `reports[].layers` 和 `reports[].outputs` | 查看平均绝对误差 `mae`、均方根误差 `rmse`、最大绝对误差 `max_abs` 和余弦相似度 `cosine`。零范数时 `cosine` 为 `null`。逐层报告只覆盖可按名称匹配 FP32 的步骤 |
| 分类精度是否下降 | `accuracy.json` | `top1_agreement` 是 INT8 与 FP32 预测相同的比例。提供标签后，`fp32_top1_accuracy` 与 `int8_top1_accuracy` 分别给出对真实标签的准确率，范围均为 0 到 1 |
| 仿真结果是否可信 | `rtl_verification.json` | `checked_bytes` 统计逐步输出，`read_words`、`write_words` 单位为 32 位字。纯 NPU 用 `cycles`，混合包用 `npu_cycles`。54 MHz 换算的毫秒数不含 CPU 内核或 UART 传输时间 |
| 哪些数据要装入 SDRAM | `manifest.json`、`model.*` | 装入程序、非空参数区和按清单打包的输入。以 `outputs` 的地址和字节数取回各输出，详见[板端装载](../../../docs/npu/v1/npu_toolchain_zh.md#36-rtl-和-fpga-验证) |

## Python 接口

以下示例在 Bash 中运行，沿用快速上手的 `$demo`。路径参数传 `pathlib.Path`。[`compile_model`](pipeline.py) 返回与 `manifest.json` 一致的字典，参数与 [compile 表](#compile) 一一对应。`fuse_residuals`、`hybrid`、`max_weight_expansion` 只能用关键字传入。省略它们时分别为 `True`、`False`、`None`，纯 NPU 会把省略的展开上限设为 6 倍。

```bash
python - "$demo" <<'PY'
from pathlib import Path
import sys
from tools.tinynpu.v1.pipeline import compile_model

root = Path(sys.argv[1])
src = root / "fixture"
manifest = compile_model(
    model_path=src / "classifier.onnx",
    calibration_path=src / "calibration.npy",
    output=root / "api",
    validation_path=src / "validation.npy",
    samples=2,
    max_error=0.06,
    fuse_residuals=True,
)
print(manifest["format"], manifest["command_count"], manifest["outputs"])
PY
```

如需仿真，在 Python 中调用 `from tools.tinynpu.v1.verification import verify_package` 及 `rows = verify_package(root / "api")`。返回值是按样本排列的字典列表，`existing=True` 对应 `--existing`。

**解码一个或多个输出。** `sample_0000.gold` 按 `outputs` 的顺序拼接物理字节。先用 `bytes` 分段，再去除 NHWC4 尾通道并反量化，最后恢复 ONNX 输出形状。读取板上结果时，先按每个输出的 `address` 和 `bytes` 分别回读。下面的示例中 5 个分类值占 8 字节。

```bash
python - "$demo/model" <<'PY'
import json
from pathlib import Path
import sys
from tools.tinynpu.v1.reference import decode_tensor

p = Path(sys.argv[1])
m = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
raw = (p / "sample_0000.gold").read_bytes()
offset = 0
for head in m["outputs"]:
    end = offset + head["bytes"]
    value = decode_tensor(raw[offset:end], tuple(head["shape"]), head["scale"], head["zero"])
    print(head["onnx_name"], value.reshape(head["onnx_shape"]))
    offset = end
assert offset == len(raw)
PY
```

## 常见问题

| 现象或错误片段 | 检查与处理 |
| --- | --- |
| `No module named tools.tinynpu.v1` | 回到仓库根目录，激活安装依赖时的 Python 环境，使用 `python -m` 调用 |
| `output already exists` | 指定新的 `--out`。编译器在临时目录完成检查后才发布模型包 |
| `expected a float32 .npy array` 或维度不符 | 核对 `dtype`、样本维和 NCHW 顺序。形状 `[1,3,H,W]` 的模型需提供 `[N,3,H,W]` 数据 |
| `Unsupported operator` 或 `TNHY requires` | 查看错误中的节点名、算子、设备原因，对照[算子映射](../../../docs/npu/v1/npu_toolchain_zh.md#43-从-onnx-到描述符)和 [CPU 支持范围](../../../docs/npu/v1/npu_hybrid_zh.md#2-cpu-算子注册范围) |
| `above --max-weight-expansion` | 根据错误中的展开倍数检查分组、膨胀率和参数容量，再决定是否调整纯 NPU 的展开上限 |
| `no free slot` 或 `Constants exceed` | 前者检查同时存活的分支及特征图大小，后者检查权重和查表数据。参见 [SDRAM 分配](../../../docs/npu/v1/npu_toolchain_zh.md#45-sdram-分配) |
| `exceeds --max-error` | 用新目录暂时省略该选项，检查 `accuracy.json` 中对应输出和逐层误差，核对预处理和校准分布后重新验收 |
| `package artifact changed or is missing` | 从原始输入重新编译，避免混用不同包的指令、常量、样本或报告 |
| 没有 `plan.json` | UART 板测加载器要求输入从 A 槽起点开始且不超过 200,704 字节。超限时可用支持该布局的自定义 SDK 应用 |

命令成功时退出码为 `0`，执行错误通常为 `1`，命令行解析错误为 `2`。自动化流程应先检查退出码，再读取本次生成的报告。
