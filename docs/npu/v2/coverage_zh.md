# TinyNPU v2 与 U55-32 的算子覆盖

这里的 **55 个是 Vela 5.3.0 列出的 TFLite 算子名称**。[ESP-DL 的 55 份导出文件](espdl_ab_all_zh.md)按整图或分段另行验收。下表清点的是各名称至少一种可表达的静态情形。通用导入器、数学组合、三端通过的具体用例各有范围。

## 1. 复查方法

[清点脚本](../../../dv/npu/v2/coverage.py) 读取[Vela 算子表](../../../evaluation/npu/reports/npu_p2_u55_ops.csv)和三端记录。旧版输出见[流水阶段 B 报告](../../../evaluation/npu/v2/reports/v2_pipe_coverage.json)。从仓库根目录运行第一条可复核归档，第二条还要求本地 Vela 报告与测试包。

```bash
python3 -B -m dv.npu.v2.coverage
python3 -B -m dv.npu.v2.coverage --require-local --json
```

## 2. Vela 的 55 个 TFLite 名称在 TinyNPU 中如何表达

按当时的主路径统计，20 个名称由受限原语处理，13 个由 LUT 处理，6 个由静态图改写处理，16 个需要多步组合。每个名称只计一次。后续扩展见第 3 节。

| 路径 | 数量 | 对应 TFLite 名称和已知限制 |
| --- | ---: | --- |
| 受限计算原语 | 3 | `CONV_2D`、`DEPTHWISE_CONV_2D`、`FULLY_CONNECTED`。窗口和对齐见第 3 节，FC 输入为 1×1 向量 |
| 受限逐元素原语 | 5 | `ADD`、`SUB`、`MUL`、`MINIMUM`、`MAXIMUM`。须有与输出同形的主输入，第二输入可跨 H/W/C 广播 |
| 池化与平均 | 3 | `AVERAGE_POOL_2D`、`MAX_POOL_2D`、`MEAN`。局部核至 5×5，全窗口 INT8 均值池化和同时归约 H、W 的 MEAN 使用不同 GAP 零点配置 |
| 通道与放大 | 4 | `CONCATENATION`、`SLICE` 限连续对齐通道，`RESIZE_NEAREST_NEIGHBOR`、`RESIZE_BILINEAR` 限高宽各 2 倍 |
| 裁剪与分类 | 5 | `RELU`、`RELU6`、`RELU_0_TO_1`、`RELU_N1_TO_1` 可由同量化域裁剪表达。分类 `SOFTMAX` 限 1×1×C，输出尺度 1/256，零点 −128 |
| ONNX 一元查表 | 6 | `ABS`、`HARD_SWISH`、`LEAKY_RELU`、`LOGISTIC`、`NEG`、`TANH` 可按固定 INT8 域生成 256 项 LUT |
| v2 查表接口 | 7 | `ELU`、`EXP`、`GELU`、`LOG`、`PRELU`、`QUANTIZE`、`RSQRT` 可经 `compile_activation` 生成单次 LUT 启动。该接口直接接收形状与量化域 |
| 静态改写 | 6 | `RESHAPE`、`SQUEEZE`、`EXPAND_DIMS` 须保持物理索引。`SPLIT`、`SPLIT_V`、`STRIDED_SLICE` 只对应静态连续通道、4 对齐、步长 1 的子集 |
| 代数与归约组合 | 5 | `BATCH_MATMUL`、`SQUARED_DIFFERENCE`、`SUM`、`REDUCE_MAX`、`REDUCE_MIN`。常量矩阵、量化域、归约轴及暂存限制见下文 |
| 布局组合 | 8 | `TRANSPOSE`、`REVERSE_V2`、`TILE`、`PAD`、`PADV2`、`MIRROR_PAD`、`PACK`、`UNPACK`。静态小张量可用逐点卷积选择字节，部分拼接与拆分可直接执行 |
| 转置卷积组合 | 1 | `TRANSPOSE_CONV`。支持两种核与步长组合，使用卷积和行重排 |
| 索引与序列组合 | 2 | `ARG_MAX` 限末轴和单字节索引，`UNIDIRECTIONAL_SEQUENCE_LSTM` 限静态单向序列和 INT8 状态 |

[查表接口](../../../tools/tinynpu/v2/graph/activations.py) 要求 H/W 各 1～224，C 为 4 的倍数且 ≤1,280。PRELU 用标量斜率，或 16 通道独立斜率。LOG、RSQRT 要求输入零点 −128。QUANTIZE 只处理 INT8 到 INT8。[静态形状改写](../../../tools/tinynpu/v2/graph/shapes.py) 只增删单例轴，三维或五维中间张量留在改写链内。[31 例三端记录](../../../evaluation/npu/v2/reports/v2_extensions.csv)含 16 个激活和 15 个形状用例，回读 8,044 B。

### 组合映射的具体边界

下表仅描述 `tools/tinynpu/v2/graph` 下的静态组合接口。整图还需检查常量区和张量槽位生存期。`C4(n)` 表示向上补齐到 4 的倍数。

| 算子 | 实际路径 | 接受条件和缺口 |
| --- | --- | --- |
| `BATCH_MATMUL` | [矩阵乘](../../../tools/tinynpu/v2/graph/algebra.py)将批和行映射到 H、W，执行一次 PW | 左输入 [M,K] 或 [B,M,K]，右侧为各批共享的静态 [K,N] INT8 矩阵，权重零点为 0。B、M 各不超过 224，K、N 各不超过 1,280。拒绝运行时 RHS、独立批权重及可能使偏置加法溢出 INT32 的参数 |
| `SQUARED_DIFFERENCE` | EW.SUB 后接 LUT，按输出域计算平方 | 双输入同形、同量化域，C 对齐，临时差值不超过 65,536 B。必须证明差值 127 的平方已在输出域饱和到 127，避免中间裁剪改变结果 |
| `REDUCE_MAX`、`REDUCE_MIN` | [空间归约](../../../tools/tinynpu/v2/graph/reductions.py)逐轮 MAXPOOL，最小值在首尾各加一次按位取反 LUT | H、W 或两者同时归约，保留长度 1 的轴，输入输出同量化域，物理 C 为 4 的倍数。多步使用第三个主槽。无通道极值归约 |
| `SUM` | 空间归约用全 1 的 DW 核或重排后的 PW。通道归约另用 `compile_reduce_sum` | 空间核高宽各 ≤8，否则须将归约所需的整行或整图打包为 ≤1,280 个输入通道。通道和写入每像素首字节，其余三字节为输出零点。最终只做一次定点缩放与 INT8 饱和，不输出任意宽度的精确累加值 |
| `TRANSPOSE`、`REVERSE_V2`、`TILE` | [布局映射](../../../tools/tinynpu/v2/graph/layout.py)预生成 0/1 权重选择源字节 | 输入为 1～6 维连续 INT8，排列须为静态全排列，反转轴不可重复，重复次数为正整数。输入输出的变化后缀都要能折叠为 4 对齐且不超过 1,280 的通道，未变前缀要能分解为各不超过 224 的 H、W |
| `PAD`、`PADV2`、`MIRROR_PAD` | 同一布局映射，常量通过偏置写入，镜像选择对应源字节 | `PAD` 由 `PADV2(value=输入零点)` 表达。常量为同一量化域的 INT8 编码，不得把整数 0 误当成任意域的真值零。REFLECT 每侧至多补轴长减 1，SYMMETRIC 至多补轴长。仍受上述通道和槽位约束 |
| `PACK`、`UNPACK` | 优先 CONCAT 或 SLICE，其他静态轴用 PW 调序 | 只支持叠放两个同形张量或拆开长度为 2 的轴。UNPACK 输入至少二维，产生两个独立输出。布局映射必须容纳完整的常量矩阵，参数成本可能远大于张量 |
| `TRANSPOSE_CONV` | [转置卷积](../../../tools/tinynpu/v2/graph/transpose_conv.py)的 3×3 路径翻转空间核后用 DENSE3，2×2 路径按奇偶行分别 PW，再 CONCAT | batch 1，INT8 IOHW 常量权重，group 和 dilation 均为 1，output padding 为 0。3×3 仅步长 1、SAME，要求 9×C4(Ci) ≤1,280。2×2 仅步长 2、SAME 或 VALID，要求 4×W×C4(Co) ≤1,280，且 2×H×W×C4(Co) ≤65,536 B。输入输出 H/W 均不超过 224 |
| `ARG_MAX` | [通道最大值索引](../../../tools/tinynpu/v2/graph/argmax.py)用 PW 分离奇偶通道、EW.MAX 逐轮取最大，再计算到首个命中的前缀长度 | 仅最后的通道轴，逻辑 C 为 1～128，各通道同量化域。并列时取第一个有效通道，忽略补齐字节。C 大于 1 时，H×W×C4(⌈C/2⌉) ≤65,536 B。每像素输出 4 字节 `[索引,0,0,0]`，索引为 0～127，调用方须明确处理 LiteRT 的 INT32 输出类型 |
| `UNIDIRECTIONAL_SEQUENCE_LSTM` | [单向 LSTM](../../../tools/tinynpu/v2/graph/lstm.py)用 PW 计算 I、F、G、O 四门，LUT 实现 Sigmoid 和 Tanh，逐元素运算更新状态 | batch 1，输入和输出均以时间为首轴。1≤T≤60，I、H 为正的 4 倍数，I+H、4H、T×I、T×H 各 ≤1,280。每次提交从零状态开始，返回全序列，无投影和窥孔连接。隐藏状态与细胞状态均为 INT8，不能假定与 LiteRT 的 INT16 细胞状态逐位相等 |

LSTM 的输入、权重与隐藏状态固定为 2⁻⁷，偏置尺度为 2⁻¹⁴，门激活前的尺度为 2⁻⁴，细胞状态尺度为 2⁻⁵。两路乘法先分别舍入再相加。静态展开产生 1+17T 次启动。60 步、输入和隐藏宽度各 4 时，生成 1,021 次启动、9,246 个命令字，已接近每流 1,024 次启动的上限。

[66 例三端验证](../../../evaluation/npu/v2/reports/v2_math.csv)回读 77,672 B，包含布局 18、归约 19、代数 8、转置卷积 7、ArgMax 8、LSTM 6 例。组合表达式的正确性限于所列输入、形状和量化约束。

## 3. 命令流和算子变形

U55 侧参考 [Arm Ethos-U55 TRM 第 4.6 节](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18#page=80) 和 Vela 5.3.0。TinyNPU 侧以 [A+B ISA](isa_zh.md)、[几何检查](../../../rtl/npu/v1/tn_geometry.sv)和[执行器](../../../rtl/npu/v2/compute/tn_engine.sv)为准。

| 能力 | U55 公开接口或 Vela 行为 | TinyNPU v2 A+B |
| --- | --- | --- |
| 配置复用 | `cmd0` 为一个 32 位字，`cmd1` 追加载荷，`NPU_SET_*` 保持到改写 | `SET24/SET32` 增量写 D1～D15，`LAUNCH` 设 D0，`END` 收尾。字段仍耦合地址、几何和量化 |
| 计算启动 | CONV、DEPTHWISE、POOL、ELEMENTWISE。按条带、通道和算子展开 | 22 个基础操作码，D15 选择扩展。CONV3、PW、DENSE3、FC 分别处理 RGB、逐点、稠密及向量。调度由执行器决定 |
| 寻址和布局 | 区域基址、多块基址、独立 X/Y/C 步长，NHWC 与 NHCWB16 | 图像主路径采用静态 batch 1、NHWC4、固定槽位和部分通道视图。MOVE 支持二维整字步进，不能任意重排字节 |
| 稠密窗口 | 两轴独立设置，Vela 对步长大于 3 的普通卷积要求 VALID 且膨胀率 1 | 显式核高宽各 1～16，Kh×Kw×Ci ≤ 2044。四侧补边各 0～7 且小于有效核长。固定 3×3 另有宽通道路径 |
| DW 与步长 | U55 有独立 DEPTHWISE。Vela 的 DW 步长范围为 1～3 | DW 显式核高宽各 1～8，Ci=Co，纵向有效核大于 8 时输入宽 ≤114。两类显式卷积步长与膨胀率各轴只能取 1、2，通道须 4 对齐 |
| 元素、广播 | H/W/C 广播、标量、输入交换及位移等运算 | EW 支持五种双输入运算。交换后的减法可能经 LUT 反码与加法实现。无通用 CLZ、移位或任意两侧同时扩张 |
| 放大和反卷积 | 支持近邻和插零。Vela 的双线性路径在特定坐标条件下允许 2、4、8 倍 | UP2 复制像素，BILINEAR2 按非对称坐标一次舍入，输入行 ≤2,047 字。转置卷积仅有两种限定组合，缺通用插零与任意缩放 |
| 缩放和精度 | 多种特征精度、逐通道缩放与独立权重格式 | INT8 主阵列，逐输出通道偏置、乘数和移位。支持受限 W8A16 投影及 DOT_S16。整数舍入规则需逐路径核对 |
| 搬运与并行 | 显式 DMA、等待、块依赖和共享缓冲分界 | 层内自动搬运，MAC 与 POST 可重叠。MOVE 本身占用一次启动，命令按序执行 |

A+B 增加独立于上述静态组合的路径。动态权重 PW 可执行受限矩阵乘。DW 可融合 PReLU。操作码 20 除分类 Softmax 外，还可选择 Q20 行 Softmax（C≤1,280）、Q22 行 Softmax（C≤400）、MOVE 或 DOT_S16。两类行 Softmax 要求 C 四对齐，单次 1～224 行。UP2 和局部池化走串行路由，专用窗口只启用 BILINEAR2。

[27 个命令流探针](../../../evaluation/npu/reports/npu_isa_u55_32.csv)中，16×16×16 到 32 通道的 PW 在 U55 上发出 2 次计算、2 次 DMA，共 72 条命令、98 个字。Softmax 样例有 27 次计算、1 次 DMA，共 339 条命令、519 个字。TinyNPU 可分别用一次 PW 和一次 SOFTMAX 启动。两端的计算启动数、命令条数、命令字数与总周期各自独立。

[48 个窗口](../../../evaluation/npu/reports/npu_p6_windows.csv) 含 28 个普通卷积、20 个 DW。早期 v2 回归与 [P7 板测](../../../evaluation/npu/reports/npu_p7_windows.csv) 输出 CRC32 一致。另有 [36 个编译边界](../../../evaluation/npu/reports/npu_p7_boundaries.csv)，P7 接受 21 个、拒绝 15 个。例子为 5×5、Ci=80 时 K=2,000 可用，Ci=84 时 K=2,100 超过显式卷积限制。编译边界检查单独计数。

## 4. 公开模型与检测器

[五个 TFLite 模型](../../../evaluation/npu/reports/npu_u55_public_vela_summary.csv)在 Vela 下各生成一个 NPU 子图。下表给出早期 P7 转码的 178 次启动和 17 个回归输入。Top-1 和误差针对 LiteRT，区别于 TinyNPU 三端的逐字节核对。P7 MobileNetV2 与 [ESP-DL 样例](mobilenetv2_zh.md) 的模型包和命令数不同。

| 模型 | TFLite 节点 | v2 启动 / 命令 B | Top-1 与 LiteRT 一致 | 最大误差 LSB | 主要适配和缺口 |
| --- | ---: | ---: | ---: | ---: | --- |
| VWW | 31 | 30 / 920 | 3/3 | 1 | RGB 后 13 对 DW/PW，无残差。静态零权重存在等价裁剪空间 |
| ResNet8 | 16 | 14 / 704 | 3/3 | 23 | 6 次 DENSE、2 对 DW 采样与 PW 投影、3 次残差融合。首个数值偏差在首层卷积 |
| KWS | 13 | 12 / 380 | 5/5 | 1 | 49×10×1 输入在提交前重排至 25×6×4，10×4、步长 2 转为 5×2、步长 1。主机预处理另计 |
| MobileNetV2 | 68 | 63 / 2,992 | 3/3 | 5 | 34 次 PW、17 次 DW、8 次独立 ADD。处理 1,001 类尾通道和 UINT8 边界 |
| EfficientNet-Lite0 | 64 | 59 / 2,772 | 2/3 | 6 | 9 次 DW5、32 次 PW，参数跨常量区。`FudanPed00006` 的 Top-1 与 LiteRT 不同 |

### 量化误差定位

[主机重放](../../../evaluation/npu/v2/design/rounding.py) 对 Lite0、ResNet8 各三份输入试验八种舍入组合。[48 组结果](../../../evaluation/npu/v2/reports/v2_rounding_study.csv)中，调整卷积、残差和 GAP，保留 FC 和 Softmax 后，六份样本共 228 个可比张量与 LiteRT 一致。后续硬件验证范围见[量化专题](quant_exact_zh.md)。

### 全窗口平均池化上板

同域、无填充、无融合激活的 INT8 全窗口平均池化令 GAP 硬件零点为 0，直接对有符号码取均值。输入 −1 和 0、零点 −128 时，直接舍入得到 −1。先减零点再求均值舍入会得到 0。此规则不适用于一般 MEAN。[70 个用例](../../../evaluation/npu/v2/reports/v2_avgpool.csv)覆盖全部 65,536 对有序 INT8 输入、3 个 ResNet8 池化层和 3 个仅替换池化的整网样本。

### ped035 检测器

[模型](../../../evaluation/npu/yolo/ped035/ped.json) 使用 MobileNetV2-0.35 骨干和 YOLOv5 风格检测头，输入 224×224 RGBx。[打包器](../../../dv/npu/v2/yolo.py) 融合 29 个 SiLU、消除 4 个 CONCAT，将 128 次启动缩至 95 次。

[34 张留出图](../../../evaluation/npu/v2/reports/v2_yolo_all.csv)的三个输出头合计 699,720 B，三端一致。[主机解码与 NMS](../../../evaluation/npu/v2/reports/v2_yolo_all_detections.csv)采用置信度 0.35、NMS IoU 0.45，101 个预测框按 IoU ≥0.5 匹配 84 个标注中的 69 个。

[同权重 LiteRT 结果](../../../evaluation/npu/v2/reports/v2_yolo_all_litert.csv)有 103 个预测框、67 个真阳性。每头 20 通道中只比较前 18 个，629,748 个有效码中 415,787 个与 FPGA 不同，平均绝对误差 1.5664 码，最大 48 码。[Vela](../../../evaluation/npu/v2/reports/v2_yolo_all_vela.csv) 对同一 TFLite 图的 Deep、High End 估算分别为 8,827,575、8,790,603 拍。

### VWW 等价图

[裁剪器](../../../tools/tinynpu/v2/graph/prune.py)分析单支路图。若末端 PW 的某一输入列对所有有效输出权重均为零，就能删除上游 PW 和 DW 对应通道。末尾 PW → GAP → FC 还可删除严格恒为输入零点的通道。裁剪按 4 通道对齐。

三份 VWW 输入的 [C 回放](../../../evaluation/npu/v2/reports/v2_pruned_equivalence.json)各核对 191,444 B 保留张量，[裁剪图三端记录](../../../evaluation/npu/v2/reports/v2_pruned.csv)含 9 次实板运行。逻辑 MAC 从 7,489,664 降至 3,774,684，参数从 242,528 B 降至 44,264 B。启动仍为 30 次，流从 920 B 增至 960 B。KWS 同样扫描后未发现可删除的完整通道组。上述改写改变了图和工作量，应独立列出周期并保留 P7 同图基线。

保留 `work/p1/v2_benchmark` 时用 `python3 -B -m dv.npu.v2.pruned v2_pruned_check` 比较原图和裁剪图。
