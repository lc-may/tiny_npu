# 将 ESP-DL 模型转换为 TinyNPU v2 包

[支持范围和环境准备](../../../../docs/npu/v2/espdl_zh.md) · [逐模型结果](../../../../docs/npu/v2/espdl_ab_all_zh.md) · [映射限制](../../../../docs/npu/v2/espdl_rtl_zh.md)

[读取器](reader.py)接受单个未加密 EDL1 或 EDL2 文件（`.dl`、`.espdl`）。转换器保留已量化的指数和参数，按 TinyNPU 布局重排权重，调用 C 模型验证样本。生成包和 `inspect` 都不会连接 FPGA。

## 运行

从仓库根目录使用 Linux 或 WSL、Python 3.10+ 和支持 C11 的 `cc`。按[复现步骤](../../../../docs/npu/v2/espdl_zh.md#复现)准备上游文件。`--out` 指向新目录。包在临时目录通过检查后才发布。

```bash
python -m pip install -r tools/tinynpu/v2/espdl/requirements.txt
export OPENBLAS_NUM_THREADS=1
UP=work/espdl/upstream
MODEL="$UP/models/human_face_detect/models/p4/human_face_detect_mnp_s8_v1.espdl"
python -B -m tools.tinynpu.v2 espdl "$MODEL" --example-root "$UP" --out work/espdl/demo_mnp
python -B -m tools.tinynpu.v2 inspect work/espdl/demo_mnp
```

此 MNP 样例生成 23 次发射、185 个指令字。C 模型与 TinyNPU 规则下的 NumPy 参考一致。与 ESP P4 舍入参考相比，16 个输出码中有 15 个不同，最大绝对差为 7 码，详见[样本对照](../../../../docs/npu/v2/espdl_samples_zh.md)。

用自己的量化样本时，可用等价入口 `python -B -m tools.tinynpu.v2.espdl "$MODEL" --input sample.npy --target p4 --out work/espdl/demo_npy`。

- `--input` 读取模型逻辑布局的整数 `.npy`，无需补齐通道。batch 为 1 时可省略批次轴。整图使用 INT8，协同图按原始输入类型使用 INT8 或 INT16。
- `--example-root` 按上游目录选择已验证的样例与预处理。部分分类和特征样例直接中心裁剪，OCR 识别使用手工裁出的文字行。与 `--input` 互斥。两个参数都省略时使用全零输入。
- `--target p4` 或 `--target s3` 选择舍入配置。父目录为 `s3` 或 `esp32s3` 时默认 S3，其余默认 P4。应匹配原始导出，选项不会重新量化权重。CPU 专用导出可能与加速器文件具有相同形状但物理排列不同，文件没有可区分两者的标签。

## 选择整图或分段执行

默认尝试静态单输入、batch 1 的整图，适合受支持的对称 INT8 图。加 `--staged` 后，只有整图编译抛出 `Unsupported` 才转入[分段路径](staged.py)。完整选项与实板覆盖见[调度说明](../../../../docs/npu/v2/espdl_staged_zh.md)。

```bash
UP=work/espdl/upstream
python -B -m tools.tinynpu.v2 espdl "$UP/models/yolo26/models/p4/yolo26n_512_s8_p4.espdl" \
  --staged native-uart --example-root "$UP" --out work/espdl/demo_y26
python -B -m tools.tinynpu.v2 inspect work/espdl/demo_y26
```

此 YOLO26n 512 样例生成 27 个程序包，309 个节点中 252 个留在主机，最终有 6 个输出。`native-uart` 对应 A+B 的串口调度。`native` 优先下放计算，展开宽位点积会重复存储输入，完整包可能很大。只核对全库计算优先结果可运行 `python -B -m evaluation.npu.v2.espdl.ab_scan --check`。批量生成 52 份可运行包使用 `python -B -m dv.npu.v2.staged packages`，默认协同策略为 `compute`，输出目录为 `work/espdl/staged`。

分段包的 `model.espdl` 保存主机图与权重，`manifest.json` 标注节点去向，`input.npy` 和 `outputs.npz` 保存样例。`plan.json` 仅能回放这次样本的程序包。更换输入时要重新生成激活和动态权重。

```python
from pathlib import Path
import numpy as np
from tools.tinynpu.v2.espdl.staged import infer

folder = Path("work/espdl/demo_y26")
outputs = infer(folder, check=True)
x = np.load(folder / "input.npy", allow_pickle=False)
new_outputs = infer(folder, np.zeros_like(x))
```

`infer` 接收带批次维的量化输入，默认调用 C 模型。可传入 `run(program, image) -> bytes`，回传单个物理输出，由主机解包和拼接。实板示例见[实时串口推理](../../../../docs/npu/v2/espdl_staged_zh.md#实时串口推理)。

## 输出包

以下文件属于[整图包](package.py)。`inspect` 校验已有文件，不重新执行推理。

| 文件 | 用途 |
| --- | --- |
| `manifest.json` | ABI、输入输出张量、逐条指令对应的张量、参考数据、来源和文件 SHA-256 |
| `plan.json` | UART 加载计划。包偏移相对 SDRAM 基址，输出地址为绝对地址 |
| `model.cmd`、`model.params`、`model.params2` | 小端 v2 指令流和两个参数区。未用的第二参数区为零字节 |
| `sample_0.cmd`、`sample_0.cmd.params`、可选的 `sample_0.cmd.params2` | 同一模型供单次运行使用的指令和参数 |
| `sample_0.cmd.rgbx` | 已打包的物理输入。扩展名沿用板端协议 |
| `sample_0.reference.tensors` | 按发射顺序拼接的 C 模型物理输出。通过 `steps[i].trace_offset` 和 `bytes` 定位 |
| `sample_0.gold` | 全部指令结束后从模拟 SDRAM 按 `outputs` 顺序读回的物理字节 |

`shape` 为含批次的逻辑形状，`physical_shape` 为不含批次的物理 HWC 形状。实数值为整数码乘以 `2**exponent`。普通 `NHWC4` 输入逐像素补零至 4 的倍数。对满足条件的步长 2 首层，`input.folded=true` 表示按 2×2 小块将左上、右上、左下、右下像素依次放入通道轴。416×416×3 经此变换为 208×208×12，共 519,168 字节。

### 还原逻辑输出

```python
from pathlib import Path
from tools.tinynpu.v2.codegen import inspect_package
from tools.tinynpu.v2.espdl.package import unpack_outputs

folder = Path("work/espdl/demo_mnp")
manifest = inspect_package(folder)
raw = (folder / "sample_0.gold").read_bytes()
for name, values in unpack_outputs(manifest, raw).items():
    print(name, values.shape, values.dtype)
```

也可传入相同计划下的板端 `.raw`。`unpack_outputs` 去除无效通道，按逻辑输出名及通道偏移拼接，拒绝缺片、重叠或错误长度。例如 OCR S8 从 6 个物理输出共 276,320 B 还原为 `[1,40,6906]`。

## 数值含义与边界

[整图参考](reference.py)按 TinyNPU 算子策略核对可映射的中间值及全部逻辑输出。`espdl.compared_steps` 记录比对次数，读写字数来自 C 模型。另一组 `espdl.outputs` 对比原图 ESP 参考，P4 半值取偶，S3 为 `floor(x+0.5)`。它不能证明与芯片逐位一致。下表为 TinyNPU 整图在半值处的选择。

| 算子 | 编译目标 P4 | 编译目标 S3 |
| --- | --- | --- |
| Conv、Gemm、MatMul、PRelu、GlobalAveragePool、ReduceMean、ReduceSum | 远离零 | 向正无穷 |
| 独立 RequantizeLinear | 查表取偶数 | 查表向正无穷 |
| 二元 Add、Mul 和局部 AveragePool | 远离零 | 远离零 |

## 自测

运行 `python -B -m tools.tinynpu.v2.espdl.selftest --upstream "$UP"`。测试覆盖分块权重、尾部、OCR 分片、两个 CLI 入口、EDL1/EDL2 等价性，以及截断、加密和损坏包拒绝。省略 `--upstream` 时只测无需上游文件的部分。
