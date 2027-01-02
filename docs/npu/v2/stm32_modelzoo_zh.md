# TinyNPU v2 与 STM32 模型库逐文件核验

[115 条 TFLite 逐项清单](stm32_tflite_zh.md) · [离线筛选表](stm32_modelzoo.html) · [完整 CSV](../../../evaluation/npu/v2/reports/stm32_modelzoo.csv) · [TFLite 转换工具](../../../tools/tinynpu/v2/tflite/README.md) · [外链模型附表](../../../evaluation/npu/v2/reports/stm32_external.csv)

本次固定 [STMicroelectronics/stm32ai-modelzoo 的 1423c789 提交](https://github.com/STMicroelectronics/stm32ai-modelzoo/tree/1423c78953a830903485135febe1dd98ff31aed8)。完整 Git 树有 533 条模型及权重路径，含 115 个 TFLite、241 个 ONNX、117 个 Keras、60 个 PyTorch 文件。按路径保留变体和重复引用，不能把总数当作独立网络数。TFLite 和 ONNX 均取回 LFS 对象并按指针 SHA-256 核验。

**纯 NPU** 表示原图的推理算子都在 TinyNPU v2 上执行。板载 Ibex 仍负责收发、提交和等待。如果要求 CPU 连启动也不参与，当前板端固件没有这种运行方式。**PC 协同** 使用主机运行 LiteRT 或 ONNX Runtime。本次未验证由板载 Ibex 运行这些 CPU 算子。参见[板端命令入口](../../../sdk/app/u55_models/board_app.c)、[提交代码](../../../sdk/npu/v2/tn2_submit.c)和 [v2 架构](architecture_zh.md)。

## TFLite 编译器优化

本轮只改动软件，沿用当前工作树中的 TinyNPU v2 A+B 指令和 ABI `0x544e0200`。115 条路径对应 114 份内容，017 和 077 引用同一份 BlazeFace 权重。统计以通用转换器生成的包为准。之前的[专项试验与改造建议](stm32_full_npu_zh.md)保留为历史记录。

| 在原图接口下的执行方式 | 优化前 | 本轮 | 使用方法 |
|---|---:|---:|---|
| 原接口整图 NPU | 3 | **71** | 默认。设备执行所有推理算子，编译时可折叠常量和形状操作 |
| 仅接口需 CPU | 50 | **7** | `--staged` 保留原接口。可改用 `--npu-io` 接受或输出量化数据 |
| 网络内部仍需 PC | 62 | **37** | `--staged`。查看每个模型的前后段和 NPU 覆盖范围 |

原来 50 条只缺少接口变换的路径中，48 条已能直接用原接口。原来 62 条内部分段路径中，20 条成为原接口整图，另有 5 条只剩接口转换。可接受量化接口时，总共 **78 / 115** 条可在设备上完成全部网络运算。这个数字不包括后处理、文件解码等原图之外的工作。

### 哪些模型受益

| 上游序号 | 模型 | 本轮结果 |
|---|---|---|
| 001–006 | ST Conv、ST Dense 电弧故障检测 | 时序卷积重排、宽全连接和单次舍入让 4 个 ST Conv 进入量化核心组。6 个模型保留原接口时仍需要浮点输入量化和输出反量化 |
| 007–013 | MiniResNet、YAMNet | 通过输入转置、均值降维、定点计算和输出查表，7 条全部保留原接口 |
| 014、076、080 | FastDepth 224、Xinet Picasso Muse 160、ST YOLO LC v1 256 | 分别受益于长跳接保存、闭合布局变换与镜像填充、首层分块和末端反量化 |
| 081–084、086–091 | ST YOLOX-N | 10 条保留三个原始浮点输出。用一层或三层分块、复用 5×5 池化、半像素插值、通道拼接和多输出保活 |
| 085 | ST YOLOX-N 480，COCO 80 类 | 232 个原图节点中下放 229 个。最大输出为 60×60×255 个浮点数，占 3,672,000 字节，单槽可用 1,310,720 字节。PC 只做三次反量化。接受 INT8 输出时可直接使用 353 条 NPU 指令 |
| 097、112–113 | Hand Landmarks 224、两款人员重识别 MobileNetV2 | 多输出、均值、分块和 FC 已进入通用转换器，三条保留原接口 |
| 100–103、106–109 | ST MoveNet 热图 | 8 条将卷积、深度卷积和全连接的逻辑乘加全部下放。NPU 处理前 82 或 116 个节点，最后 8 个节点在 PC 上归一化热图，仍计作内部分段 |

### 还有哪些工作

| 仍需图内 PC 运算的路径 | 数量 | 下一步可研究的编译器工作 |
|---|---:|---|
| FastDepth 256/320、MobileNetV2 1.4 | 3 | 让显式补边、膨胀通道和末端上采样也能分块，跟踪跨块跳接 |
| BlazeFace | 2 | 处理通道补零和检测头重排，另需解决原始浮点输入 |
| EfficientNetV2、OSNet | 11 | 处理门控分支的动态 MUL 和存储容量。已有方案在某些量化域无法保证所有 INT8 输入组合一致 |
| ResNet50V2、YOLOv2-tiny | 7 | 处理宽窗口、超大参数和空间分块。若通过主机分阶段加载权重，应另行说明提交与搬运成本 |
| MoveNet | 14 | 处理关键点索引和解码、热图归一化中的 REDUCE_MAX、SUB、EXP、SUM 和浮点 DIV，部分分辨率还需分块 |

这些是基于当前首次失败节点和计算图的方向，尚未验证后续全部约束。对 8 个已下放所有卷积的热图模型，若直接输出原始 logits，会改变接口和结果语义，本表仍按完整原图计数。

### 指令数、参数和周期

| 模型 | 指标 | 优化前 | 本轮 |
|---|---|---:|---:|
| SqueezeNet 224，植物叶病，072 | LAUNCH / 命令字 | 69 / 668 | 42 / 397 |
| 同上 | 参数字节 | 805,472 | 780,448 |
| 同上 | 相同输入的单样本 BL4 RTL 周期 | 28,707,017 | 28,694,680 |
| YAMNet e256，ESC10，011 | LAUNCH | 204（量化核心） | 18（含原接口） |
| 同上 | 参数字节 | 254,832 | 159,392 |

072 通过 MOVE 转置和一次 PW 合并空间均值计算，减少了指令数和参数。周期只下降约 0.04%，主要耗时仍在卷积。011 两列对应的接口不同，不能用发射次数的变化估计速度。本轮未做实板时延或数据集精度测量。

### 如何重现

使用[转换工具安装说明](../../../tools/tinynpu/v2/tflite/README.md)创建环境。默认命令在遇到不可下放的运算时会报错。需要保留原接口并允许 PC 参与时，加 `--staged`。转换示例使用的模型由安装说明下载。

```bash
python -B -m tools.tinynpu.v2 tflite work/tflite/vww.tflite --out work/tflite/vww-check --max-error 0
python -B -m tools.tinynpu.v2 inspect work/tflite/vww-check
python -B -m evaluation.npu.v2.stm32_tflite /path/to/stm32ai-modelzoo --ids 2 42 85 102
```

[逐文件复核脚本](../../../evaluation/npu/v2/stm32_tflite.py)以 CSV 中的 SHA-256 验证真实 LFS 文件，重新编译并检查原接口的四组输出、执行方式、下放节点数、LAUNCH 和命令字。7 个可独立运行的量化接口还会单独比较。去掉 `--ids` 检查全部路径。也可传入以 Git blob 哈希命名的本地 `.tflite` 缓存目录。脚本不下载模型或调用 RTL。

本地包按上游三位序号放在 `work/stm32/optimized/`。其中 `pure/` 是原接口整图，`io/` 是仅保留接口变换的协同包，`segment/` 是仍需 CPU 参与网络内部计算的协同包，`core/` 是独立量化接口。017 与 077 共用 017 的包。模型权重和生成的包保存在工作目录，不随源码分发。

## ONNX

241 份原始 ONNX 均调用了现有 `v2 compile` 路径，原样通过 0 份。234 份首先报告动态或空维度。另有 157 份实际包含 DequantizeLinear，这两个条件有重叠。对单输入、非 QDQ、FP32 且符合输入尺寸筛选的 53 份另作离线适配。

| 层级 | 数量 | 验证范围 |
|---|---:|---|
| 静态化后整图 NPU | 16 | 固定 batch 1，ORT 基本优化，必要时等价处理 MaxPool 末端补边。改写前后用两份合成输入核对浮点图，PTQ 后另核对 v1、v2 整数 C 模型的全部中间张量与输出 |
| PC 转置后整个分类网络下放 | 1 | ESC10 的 `yamnet_e1024_64x96_tl_float.onnx` 在主机做 `[0,3,2,1]` 转置后，27 个卷积和分类尾部共 30 次发射。专项实验 |
| 仅验证一个卷积与 PC 的衔接 | 221 | 从真实图取一个 Conv 独立重新量化，v2 C 执行，前后节点在 ONNX Runtime。单个验证样本上有 7 份输出相等，214 份有差异。未形成通用 ONNX 混合部署包 |
| 未通过 | 3 | `stft_tcnn_medium_sigmoid` 的 257×40 及 257×sl 三个导出未满足本次输入维度和切分条件 |

16 份通过静态适配的模型均为 ImageNet 224 版本。完整文件名在表中，不含同名 QDQ、其他宽度或数据集。

| 系列 | 文件名 |
|---|---|
| DarkNet、FD-MobileNet、MNASNet | `darknettiny_pt_224.onnx`、`fdmobilenet_a025_pt_224.onnx`、`mnasnet_d050_pt_224.onnx` |
| MobileNetB | `mobilenetb_a025_pt_224.onnx`、`mobilenetb_a050_pt_224.onnx`、`mobilenetb_a075_pt_224.onnx` |
| MobileNetV2 与 V2B | `mobilenetv2_a050_pt_224.onnx`、`mobilenetv2_w035_pt_224.onnx`、`mobilenetv2b_a025_pt_224.onnx` |
| ST ResNet | `st_resnetmicro_actrelu_pt_224.onnx`、`st_resnetmilli_actrelu_pt_224.onnx`、`st_resnetnano_actrelu_pt_224.onnx`、`st_resnetpico_actrelu_pt_224.onnx` |
| 其他分类器 | `peleenet_pt_224.onnx`、`resnet18wd4_pt_224.onnx`、`squeezenetv10_pt_224.onnx` |

其余 37 份静态适配尝试首先遇到 INT32 偏置溢出 27 份、权重膨胀 3 份、Transpose 2 份、Concat 2 份、槽位 2 份、五维张量 1 份。这些结论与当前前端及合成校准输入相关。

## 源文件和外部链接

- 117 份 Keras 均检查了 ZIP 配置。其中 107 份可关联同目录的导出。另 10 份采用实际权重专项改写，分别是 ST VL53L5CX 和 VL53L8CX 手势模型，以及 mobility_v1、WISDM 两个数据集的 ST GMP 和 ST IGN 各 24、48 窗口。每份用 32 个合成输入校准、8 个独立输入验证。共 80 次 v2 C 与 BL4 RTL 一致，Top-1 与原浮点 NumPy 图一致，概率最大绝对差约 0.1813。通用 TFLite 入口不直接读取 Keras。
- 60 份 PyTorch 文件按路径和 Git 元数据核对，37 份可关联同任务同规格导出，23 份没有这样的匹配。未执行或反序列化这些权重，不把同名导出的测试结果自动赋给权重。
- 7 个仅有说明或配置的 YOLO 目录还链接到 [stm32-hotspot/ultralytics 固定快照](https://github.com/stm32-hotspot/ultralytics/tree/be7d885c94ed8fafe00f03776e5f9e5fcde61dd1)。18 个 URL 中 3 个失效，两条可对应已有姿态模型，一条另查同规格 YOLO11n 分割文件。去重后的 [16 份附加核验](../../../evaluation/npu/v2/reports/stm32_external.csv) 单独计数。14 个 TFLite 各下放一层，其余在主机，1 个合成样本的输出相等。YOLO26 的 FP32 和 QDQ 两个 ONNX 均未通过原图编译。

## 如何理解测试结果

TFLite 使用 LiteRT 2.1.2 的 `BUILTIN_REF`。NumPy `default_rng` 种子为 5532、5533、5534、5535，浮点输入均匀分布于 [−1, 1)，整数输入按相应编码范围生成。114 份独立文件共 456 次原接口比较，568 个输出张量共 10,526,624 个元素，最大绝对差为 0。7 个独立量化接口另做 28 次比较。验证重用的包时，按当前编译器的切分位置、命令字节、两区参数和输出地址与长度逐项核对。设备计算使用 v2 C 模型，主机使用 LiteRT 执行前后段或按比例因子还原浮点输出。合成样本无法覆盖全部输入，LiteRT 优化内核的舍入也可能不同。

另有 16 个匹配当前指令、参数和样本的设备包各通过一次 BL4 RTL 仿真。其中 14 个为原接口整图，2 个为仅接口需 CPU 的设备部分。周期不含主机时间，详见[逐项清单](stm32_tflite_zh.md)。本轮使用工作树中的 RTL，仿真源文件摘要为 `c09debd3436782a6398cc492d6207e2b53b9e52b9adbc9ad27219378860b04df`。本轮仅更新固定提交中的 TFLite 记录，其他格式和外链保留先前的验证范围。

ONNX 整图编译用 1 份合成输入校准和冒烟测试。单卷积实验分开使用校准样本与验证样本。不同格式的误差列分别以其输出单位计算，不能横向当作精度排序。所有结果均未在本次工作中上板，未测真实数据集精度、端到端时延或加速比。
