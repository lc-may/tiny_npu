# 在 TinyNPU v2 上使用 ESP-DL 模型

## 选择整图或分段执行

[A+B 全库复核](../../../../docs/npu/v2/espdl_ab_all_zh.md)从固定 Git 树枚举 55 份导出，逐份尝试整图编译。运行 `python -B -m evaluation.npu.v2.espdl.ab_scan --check` 可用本地源模型重编并重跑 C 模型。查看[编译结果](../../../../evaluation/npu/v2/reports/v2_ab_scan.csv)中的 `lower_error` 可找到整图编译首先拒绝的位置，`native_host_ops` 列出计算优先调度仍需主机执行的算子。

使用 [A+B 位流](../../../../docs/npu/v2/espdl_native_zh.md) 时，`--staged native` 可以为 YOLO26 下放全部卷积和矩阵乘，主机仍负责张量排布、切块、宽位查表等。两路点积会按输出通道对重复发送输入，完整展开会生成大量文件。复现实板分工可用 `--staged native-uart`。它限制常规 INT8 子图的串口预算，另含四个动态矩阵乘、两组 Softmax 与量化，以及 P5 框回归的最后一层宽位投影。

```bash
up=work/espdl/upstream
python -B -m tools.tinynpu.v2 espdl "$up/models/yolo26/models/p4/yolo26n_512_s8_p4.espdl" \
  --staged native-uart --example-root "$up" --out work/espdl/demo_y26
python -B -m tools.tinynpu.v2 inspect work/espdl/demo_y26
```

分段包中的 `plan.json` 仅用于回放这次样本的 NPU 片段。使用新输入时，请通过 `staged.infer` 重新运行主机图并生成各段输入。要仅验证 `native` 而不保存所有展开包，可执行 `python -B -m dv.npu.v2.staged native y26`。

默认的 `espdl` 命令只生成纯 NPU 包，覆盖已验证的 33 份模型。添加 `--staged compute` 后仍会优先走整图编译，另外 19 份量化图会生成主机协同包。完整分工和验证范围见[分段执行报告](../../../../docs/npu/v2/espdl_staged_zh.md)。3 份带浮点计算和流状态的 DOAnet 暂缓。

```bash
up=work/espdl/upstream
python -B -m tools.tinynpu.v2 espdl \
  "$up/models/coco_detect/models/p4/coco_detect_yolo11n_s8_v1.espdl" \
  --staged compute --example-root "$up" --out work/espdl/demo_y11
python -B -m tools.tinynpu.v2 inspect work/espdl/demo_y11
python -B -m dv.npu.v2.staged packages --root "$up" --out work/espdl/staged
```

最后一条命令按固定版本和源文件摘要生成 52 份包，写入 `index.json`，可从已通过校验的包继续。`--staged uart` 减少传输，`--staged wide` 额外拆分 INT16 稠密乘加。分段包的 `model.espdl` 保存主机算子和权重，`manifest.json` 列出每个节点的去向，`plan.json` 和命令、参数、激活、参考输出对应本次样本。换输入时需要重新生成中间激活和动态权重。

```python
from pathlib import Path
import numpy as np
from tools.tinynpu.v2.espdl.staged import infer

folder = Path("work/espdl/demo_y11")
outputs = infer(folder, check=True)
x = np.load(folder / "input.npy", allow_pickle=False)
new_outputs = infer(folder, np.zeros_like(x))
```

`infer` 接收带批次维的原图整数输入。默认在主机调用 C 模型，传入 `run(program, image) -> bytes` 可使用其他设备。传回单个物理输出，主机自动解包、拼接并继续执行。Windows 直接串口推理的步骤见[实板说明](../../../../docs/npu/v2/espdl_staged_zh.md#实时串口推理)。

## 纯 NPU 编译

当前版本增加 [P0 激活与视图](../../../../docs/npu/v2/espdl_p0_zh.md)、[P1 归约与残差](../../../../docs/npu/v2/espdl_p1_zh.md) 和 [P2 双头注意力](../../../../docs/npu/v2/espdl_p2_zh.md)。P2 支持 P4、S3 两份 `coco_detect_yolo11n_320_s8_v1.espdl`，识别特定 100 位置的 PPQ 图布局。需要配套 RTL、C 模型和 UART 启动 ROM。早期位流不能直接运行新描述符。

[全库复现与验证](../../../../docs/npu/v2/espdl_p2_zh.md) · [受阻模型](../../../../docs/npu/v2/espdl_rtl_zh.md) · [逐模型对照](../../../../evaluation/npu/v2/reports/v2_opt_compare.csv)

这条路径直接读取 ESP32-P4 和 ESP32-S3 已量化的单个 `.espdl` 文件。编译器保留模型的指数和整数参数，重新排列权重，生成纯 NPU v2.0 指令，并用主机 C 模型验证一个样本。生成包时不会连接 FPGA。

## 运行

在仓库根目录使用 Linux 或 WSL，准备 Python 3.10 以上版本、NumPy 和支持 C11 的 `cc`。使用示例图片时还需要 Pillow。以下命令假定 [ESP-DL 源码](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52) 已放在 `work/espdl/upstream`，并保留了 `models` 和 `examples` 的原目录结构。

```sh
python -m pip install -r tools/tinynpu/v2/espdl/requirements.txt
export OPENBLAS_NUM_THREADS=1
UP=work/espdl/upstream
MODEL="$UP/models/human_face_detect/models/p4/human_face_detect_mnp_s8_v1.espdl"
python -B -m tools.tinynpu.v2 espdl "$MODEL" --example-root "$UP" --out work/espdl/demo_mnp
python -B -m tools.tinynpu.v2 inspect work/espdl/demo_mnp
```

`--out` 需指向新目录。先在临时目录完成验证，再发布整个包。独立入口和主命令使用相同的参数。

```sh
python -B -m tools.tinynpu.v2.espdl "$MODEL" --input sample.npy --target p4 --out work/espdl/demo_npy
python -B -m tools.tinynpu.v2 espdl "$MODEL" --out work/espdl/demo_zero
```

- `--input` 读取逻辑输入顺序的 INT8 NumPy 数组。batch 为 1 时可省略批次轴。传入量化后的值，保留模型要求的 RGB 或 BGR 顺序，无需补齐通道。
- `--example-root` 根据模型路径选取上游样例和预处理方式。部分模型只验证单独的网络，使用中心裁剪代替检测框或人脸对齐。OCR 识别器使用手工裁出的单行。来源、裁剪范围及归一化方式见 `manifest.json` 的 `espdl.metadata`。
- 两个输入参数互斥。都省略时使用全零整数张量，适合检查流程。
- `--target p4|s3` 选择编译时的舍入策略及 NumPy 对照规则。模型直接父目录为 `s3` 或 `esp32s3` 时默认用 S3，否则用 P4。请与原模型目标保持一致。这个选项不会重做权重量化，示例图片仍按上游目录选择预处理。

## 输出包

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

`steps` 记录 `index`、`op`、输出名 `y`、物理形状、地址和跟踪文件中的位置。编译器引入的临时张量使用合成名。程序在每个有原图对应值的发射点检查逻辑 INT8 码，并再次核对最终所有输出。`espdl.compared_steps` 记录逐步比对数量，`read_words` 和 `write_words` 来自 v2 C 模型。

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

也可传入按同一加载计划读回的板端 `.raw`。解包时先去除每个像素的无效通道，再按逻辑张量名和通道偏移重组。OCR 的 `Add.107` 由 6 个物理输出组成。每片的 `tensor` 对应临时张量，`offset` 和 `channels` 以最后一维的逻辑通道为单位。末片每个时间步有 506 个有效通道，物理宽度为 508。6 片共 276,320 字节，重组后的逻辑形状是 `[1,40,6906]`。缺片、重叠、字节截断或多余数据都会报错。

## 数值含义与边界

v2 C 输出必须与采用对应 TinyNPU 策略的 NumPy 图结果一致。独立的 ESP 对照采用 P4 最近偶数或 S3 的 `floor(x+0.5)` 规则。`espdl.outputs` 按逻辑输出名列出元素数、不同元素数、最大绝对差、平均绝对差和两份逻辑字节的 SHA-256。差值单位是整数码。

下表只列恰好处在两个相邻整数中间时的选择。其他情况都取最近整数。大窗口全局均值也保留一次舍入。

| 算子 | 编译目标 P4 | 编译目标 S3 |
| --- | --- | --- |
| Conv、Gemm、MatMul、PRelu、GlobalAveragePool、ReduceMean、ReduceSum | 远离零 | 向正无穷 |
| 独立 RequantizeLinear | 查表取偶数 | 查表向正无穷 |
| 二元 Add、Mul 和局部 AveragePool | 远离零 | 远离零 |

- 对照结果只覆盖本次输入。软件包不能证明 ESP 芯片逐位一致、任务精度或 FPGA 实测性能。检查 `inspect` 只验证已有包的完整性。
- 读取未加密 EDL1 或 EDL2。纯 NPU 编译路径面向静态单输入、batch 1、对称 INT8 的受支持图。S16 和 W8A16 需要使用上文的分段路径。普通卷积和倍率为 1 的深度卷积使用 S3/P4 的 16 通道分块，普通尾部按 OHWI，深度卷积尾部按 IHWO。CPU 专用导出可能有相同尺寸和不同物理排列，文件没有可用于区分它们的布局标签。
- v2 的 A 槽为 `[0x30390000,0x304D0000)`，上限为 1,310,720 字节。单条常规计算的物理空间尺寸至多 224×224，通道至多 1280。首层折叠和末层分片只适用于编译器已验证的形状。模型还须满足指令数、窗口、指数、参数区和活跃张量的分配约束。遇到不支持的图，编译器返回错误。

## 自测

独立 W8A16 点积可调用 [compile_w8a16](../graph/w8a16.py)，输入为按像素补到偶数通道的小端 INT16。该函数生成有界投影子图，完整 S16/W8A16 模型仍需逐层适配。

```sh
python -B -m tools.tinynpu.v2.espdl.selftest
python -B -m tools.tinynpu.v2.espdl.selftest --upstream "$UP"
```

第一条验证普通卷积、深度卷积、Gemm、MatMul 的完整分块和尾部，以及乱序 OCR 分片的解包和错误拒绝。第二条再由两个 CLI 入口生成 P4 人脸 MNP 示例、S3 人脸 MNP 全零样本及 P4 OCR 固定随机输入。它也验证同一 FlatBuffer 使用 EDL1 的 `.dl` 文件和 EDL2 的 `.espdl` 文件时，产生相同的指令、参数和输出。截断文件、不支持的容器、加密标志和损坏的临时包均须被拒绝。测试全部使用临时目录。
