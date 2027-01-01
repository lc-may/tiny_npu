# TinyNPU v2.0 与 Ethos-U55-32 功能覆盖

下文反映阶段 B 的框架映射和算子约束。新版本补充了[逐通道 Q31、残差 Q16 和平均池化](quant_exact_zh.md)，其逐张量对齐范围仅限已核验的模型和输入。当前资源与板测见[紧凑版验证](compact_zh.md)。

**五个公开分类网络均已在 TinyNPU 上运行至 Softmax，ped035 检测器已运行至三个原始检测头。** 这六条路径采用已有模型转换或专用打包工具。当前 v2 编译入口支持静态 ONNX 子集和纯 NPU 包转换，不能直接导入任意 TFLite、Vela 命令流或 YOLO 图。

本地 Vela 5.3.0 的 U55/U65 TFLite 表列出 **55 个名称，TinyNPU 对每个名称都能给出至少一种受限的数学映射**。其中一些只适用于小张量、静态常量、指定数据类型或专用接口。尤其是 ArgMax 的输出宽度和 LSTM 的状态精度与 LiteRT 有差异。不能据此推断任意模型可编译、量化结果相同或达到了 U55 的周期效率。

本文区分三个问题。Vela 能否把一个框架算子映射到 U55，TinyNPU 是否有相应的整数运算，以及某组实际输入是否已经过 C Model、BL4 RTL 仿真和 FPGA 校验。一个框架节点可能被折叠、拆成若干启动，或仅改变张量视图。下面分别统计这三层证据。

## 1. 复查方法

从仓库根目录运行[清点脚本](../../../dv/npu/v2/coverage.py)，只读取归档和本地生成物，不使用开发板。Python 标准库即可运行。

```bash
python3 -B -m dv.npu.v2.coverage
python3 -B -m dv.npu.v2.coverage --require-local --json
```

- 默认依据 [Vela 算子名归档](../../../evaluation/npu/reports/npu_p2_u55_ops.csv)、[命令流探针](../../../evaluation/npu/reports/npu_isa_u55_32.csv)、[五模型 Vela 结果](../../../evaluation/npu/reports/npu_u55_public_vela_summary.csv)及 v2 报告清点。算子映射由脚本逐类列出，保留 P2 当时的证据标签供查阅。
- 本机 `work/u55-compare/SUPPORTED_OPS.md` 由 Vela 5.3.0 的 `--supported-ops-report` 生成。脚本只读取 `Ethos-U55 and Ethos-U65 TFLite Summary Table`，核对版本和 55 个名称。U85 和 TOSA 表不计入。具体约束仍需检查报告中各算子小节。
- 有 `work/p1/v2_full/` 时，逐一复核成功用例的输入包摘要，解码命令并核对描述符 SHA-256。有 `work/p1/v2_yolo/` 时，复核检测器的权重、输入包与命令。`--require-local` 要求三处文件都在场。缺少本地文件时，默认模式会标出 `vela_table_checked=false` 或 `streams_checked=false`，省略无法重算的直方图。
- 模型表按描述符 SHA-256 关联[逐层工作负载](../../../evaluation/npu/v2/perf/workload.csv)与[板测记录](../../../evaluation/npu/v2/reports/v2_benchmark.csv)。按样本名取[历史输出和 LiteRT 输出](../../../evaluation/npu/reports/npu_u55_public_outputs.csv)，恢复 UINT8 边界变换和物理尾通道，要求每次板测的输出 SHA-256 完全一致，再计算有效类别的最大误差和 Top-1。该检查复核归档，重新运行硬件见[三端验证](verification_zh.md)。

## 2. Vela 的 55 个 TFLite 名称在 TinyNPU 中如何表达

| 路径 | 数量 | 对应 TFLite 名称和已知限制 |
| --- | ---: | --- |
| 受限计算原语 | 3 | `CONV_2D`、`DEPTHWISE_CONV_2D`、`FULLY_CONNECTED`。窗口和对齐见下表，FC 输入为 1×1 向量 |
| 受限逐元素原语 | 5 | `ADD`、`SUB`、`MUL`、`MINIMUM`、`MAXIMUM`。须有与输出同形的主输入，第二输入可跨 H/W/C 广播 |
| 池化与平均 | 3 | `AVERAGE_POOL_2D`、`MAX_POOL_2D`、`MEAN`。局部核至 5×5，全窗口 INT8 均值池化和同时归约 H、W 的 MEAN 使用不同 GAP 零点配置 |
| 通道与放大 | 4 | `CONCATENATION`、`SLICE` 限连续对齐通道，`RESIZE_NEAREST_NEIGHBOR`、`RESIZE_BILINEAR` 限高宽各 2 倍 |
| 裁剪与分类 | 5 | `RELU`、`RELU6`、`RELU_0_TO_1`、`RELU_N1_TO_1` 可由同量化域裁剪表达。`SOFTMAX` 限 1×1×C，输出尺度 1/256，零点 −128 |
| ONNX 一元查表 | 6 | `ABS`、`HARD_SWISH`、`LEAKY_RELU`、`LOGISTIC`、`NEG`、`TANH` 可按固定 INT8 域生成 256 项 LUT |
| v2 查表接口 | 7 | `ELU`、`EXP`、`GELU`、`LOG`、`PRELU`、`QUANTIZE`、`RSQRT` 可经 `compile_activation` 生成单次 LUT 启动。该接口直接接收形状与量化域 |
| 静态改写 | 6 | `RESHAPE`、`SQUEEZE`、`EXPAND_DIMS` 须保持物理索引。`SPLIT`、`SPLIT_V`、`STRIDED_SLICE` 只对应静态连续通道、4 对齐、步长 1 的子集 |
| 代数与归约组合 | 5 | `BATCH_MATMUL`、`SQUARED_DIFFERENCE`、`SUM`、`REDUCE_MAX`、`REDUCE_MIN`。常量矩阵、量化域、归约轴及暂存限制见下文 |
| 布局组合 | 8 | `TRANSPOSE`、`REVERSE_V2`、`TILE`、`PAD`、`PADV2`、`MIRROR_PAD`、`PACK`、`UNPACK`。静态小张量可用逐点卷积选择字节，部分拼接与拆分可直接执行 |
| 转置卷积组合 | 1 | `TRANSPOSE_CONV`。支持两种核与步长组合，使用卷积和行重排 |
| 索引与序列组合 | 2 | `ARG_MAX` 限末轴和单字节索引，`UNIDIRECTIONAL_SEQUENCE_LSTM` 限静态单向序列和 INT8 状态 |

合计 **20 类受限原语、13 类一元 LUT、6 类静态改写、16 类组合映射**。每一类只要求存在受限的数学表达。即使能表达某一形状，也可能在广播、量化、补边、坐标或内存约束上拒绝其他实例。这些数字不表示 TFLite 导入成功率、U55 指令覆盖率或已通过三端测试的算子数。当前 ONNX 分派见[算子入口](../../../tools/tinynpu/v1/lower.py)、[逐元素运算](../../../tools/tinynpu/v1/elementwise.py)和[张量与池化](../../../tools/tinynpu/v1/tensor_ops.py)。

[v2 一元函数接口](../../../tools/tinynpu/v2/graph/activations.py)要求 H/W 各 1～224，C 为 4 的倍数且限 4～1,280。`PRELU` 使用常量标量或 16 通道独立斜率，`GELU` 使用高斯分布函数，`LOG` 和 `RSQRT` 要求输入零点 −128，输入真值零分别映射至 −128、127。`QUANTIZE` 仅作 INT8 到 INT8 重缩放。这里的七项由专用接口生成，通用 ONNX 导入和 LiteRT 舍入一致性需分别核查。

[ONNX 形状改写](../../../tools/tinynpu/v2/graph/shapes.py)使用静态 `Squeeze` 和 `Unsqueeze` 对应删减或插入长度为 1 的轴。中间的三维或五维张量只能留在改写链内部，不能作为 NPU 可见张量。编译前逐样本比较改写前后的 FP32 输出。动态轴、重复轴、删除非单例轴及改变 NHWC4 索引的变换会被拒绝。

[16 组查表用例](../../../dv/npu/v2/activations.py)覆盖每张表全部 256 项、非对称量化域、半值舍入及独立斜率。[5 张形状图](../../../dv/npu/v2/shapes.py)各用 3 份输入。这批[扩展回归](../../../evaluation/npu/v2/reports/v2_extensions.csv)独立于首版 247 组，31 例均通过 C、DV 和实板，读回 8,044 B，其中 LUT 7,936 B，形状图 108 B。

[首版 v2 功能回归](../../../evaluation/npu/v2/reports/v2_full.csv)有 235 个正常用例和 12 个预期错误。正常流含 1,712 次启动，其中 1,024 次来自同一上限压力用例。**22 个操作码都有单次启动的正常样例**。EW 的 ADD、SUB、MUL、MIN、MAX 分别出现 4、3、6、2、2 次。P2 表中 SUB、MINIMUM、MAXIMUM 当时标为未实现，后续已有 EW，BILINEAR2 也有独立操作码。查表指令通过不能代替逐个验证所有可能的一元函数。

### 组合映射的具体边界

这些接口接受静态尺寸、整数数据及量化域，返回命令流与参数。要在整图内使用，还需确保 A、B、C 等槽位和常量区在当前张量生存期内可用。下文用 `C4(n)` 表示向上取整到 4 的倍数。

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

| `v2_math` 子套件 | 样例数 | 实板回读 B | 重点 |
| --- | ---: | ---: | --- |
| [v2_layout](../../../dv/npu/v2/layout.py) | 18 | 4,004 | 静态置换、镜像边界、两输入堆叠与多输出拆分 |
| [v2_reductions](../../../dv/npu/v2/reductions.py) | 19 | 272 | 奇数尺寸、长轴、极值反码、DW 和 PW 两种求和 |
| [v2_algebra](../../../dv/npu/v2/algebra.py) | 8 | 66,632 | 常量矩阵、尾通道、半值舍入、同一量化域内全部 65,536 对 INT8 差值输入 |
| [v2_tconv](../../../dv/npu/v2/transpose_conv.py) | 7 | 5,524 | 脉冲、重叠窗口、行宽边界和 VALID |
| [v2_argmax](../../../dv/npu/v2/argmax.py) | 8 | 640 | 并列、最小码、填充字节大于有效输入、128 通道 |
| [v2_lstm](../../../dv/npu/v2/lstm.py) | 6 | 600 | 单步与多步、状态饱和、60 步边界 |

[66 例实板记录](../../../evaluation/npu/v2/reports/v2_math.csv)全部通过 C、DV、FPGA 三端验证，共回读 77,672 B。清点脚本按各前缀核对用例、输入摘要、启动数、重复次数和回读字节数。缺少归档时 `math.report_checked=false`。

## 3. 命令流和算子变形

U55 列依据 [Arm Ethos-U55 TRM 第 4.6 节](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18#page=80)和本地 Vela 5.3.0。TinyNPU 列只列[已实现的 v2.0 流](isa_zh.md)和[当前执行约束](../v1/npu_isa_zh.md)。[后续架构计划](../../../npu/md/README.md)中的分组和分块指令单独验收。

| 能力 | U55 公开接口或 Vela 行为 | TinyNPU v2.0 实现与缺口 |
| --- | --- | --- |
| 配置复用 | `cmd0` 为一个 32 位字，`cmd1` 追加载荷，`NPU_SET_*` 保持到改写 | `SET24/SET32` 增量写 D1～D15，`LAUNCH` 设 D0，`END` 收尾。字段仍耦合地址、几何和量化 |
| 计算启动 | CONV、DEPTHWISE、POOL、ELEMENTWISE。按条带、通道和算子展开 | 22 个操作码。CONV3、PW、DENSE3、FC 分别处理 RGB、逐点、稠密及向量。调度由执行器决定 |
| 寻址和布局 | 区域基址、多块基址、独立 X/Y/C 步长，NHWC 与 NHCWB16 | 固定槽位、静态 batch 1、INT8 NHWC4。部分卷积支持通道视图。缺任意行跨度、区域重定位和通用布局转换 |
| 稠密窗口 | 两轴独立设置，Vela 对步长大于 3 的普通卷积要求 VALID 且膨胀率 1 | 显式核高宽各 1～16，Kh×Kw×Ci ≤ 2044。四侧补边各 0～7 且小于有效核长。固定 3×3 另有宽通道路径 |
| DW 与步长 | U55 有独立 DEPTHWISE。Vela 的 DW 步长范围为 1～3 | DW 显式核高宽各 1～8，Ci=Co，纵向有效核大于 8 时输入宽 ≤114。两类显式卷积步长与膨胀率各轴只能取 1、2，通道须 4 对齐 |
| 元素、广播 | H/W/C 广播、标量、输入交换及位移等运算 | EW 支持五种双输入运算。交换后的减法可能经 LUT 反码与加法实现。无通用 CLZ、移位或任意两侧同时扩张 |
| 放大和反卷积 | 支持近邻和插零。Vela 的双线性路径在特定坐标条件下允许 2、4、8 倍 | UP2 复制像素，BILINEAR2 按非对称坐标一次舍入，输入行 ≤2,047 字。转置卷积仅有两种限定组合，缺通用插零与任意缩放 |
| 缩放和存储 | U55 支持多种特征精度、逐通道缩放与独立权重格式 | 有符号 INT8，逐输出通道 bias、乘数、移位。量化域不同时有额外重缩放，舍入与 LiteRT 可不同 |
| 搬运和并行 | 显式 DMA、等待、块依赖和共享缓冲分界 | 层内隐式搬运。执行器内部的 MAC 与 POST 并行不会赋予命令流跨层依赖或显式预取能力 |

[27 个命令流探针](../../../evaluation/npu/reports/npu_isa_u55_32.csv)中，16×16×16 到 32 通道的 PW 在 U55 上发出 2 次计算、2 次 DMA，共 72 条命令、98 个字。Softmax 样例有 27 次计算、1 次 DMA，共 339 条命令、519 个字。TinyNPU 可分别用一次 PW 和一次 SOFTMAX 启动。两端的计算启动数、命令条数、命令字数与总周期各自独立。

[48 个窗口](../../../evaluation/npu/reports/npu_p6_windows.csv)包含 28 个普通卷积、20 个 DW。Vela 在全部 48 个上给出纯 NPU 路径，v2 的同名回归输出 CRC32 与 [P7 板测](../../../evaluation/npu/reports/npu_p7_windows.csv)一致。另有 [36 个编译边界](../../../evaluation/npu/reports/npu_p7_boundaries.csv)，P7 默认配置接受 21 个、拒绝 15 个。例如 5×5 时 Ci=80 通过，Ci=84 超过 2044。步长 3、DW 倍率 2 和输入高 225 的样例被拒绝。部分步长 4 或膨胀率 3 的图可经编译改写通过，硬件字段范围仍为 1～2。这 36 项是编译检查，不能计入三端通过数。

## 4. 公开模型与检测器

五个公开 TFLite 模型均由 Vela 5.3.0 以 `ethos-u55-32` 编译为一个 NPU 子图、零 CPU 算子。TinyNPU 使用已转换的 P7 图，五网共 178 次启动。17 份输入各做一次 C 与 DV 比对、三次实板回读，合计 51 次板测。下表采用同一批归档输入，不含后续裁剪图。

| 模型 | TFLite 节点 | v2 启动 / 命令 B | Top-1 与 LiteRT 一致 | 最大误差 LSB | 主要适配和缺口 |
| --- | ---: | ---: | ---: | ---: | --- |
| VWW | 31 | 30 / 920 | 3/3 | 1 | RGB 后 13 对 DW/PW，无残差。静态零权重存在等价裁剪空间 |
| ResNet8 | 16 | 14 / 704 | 3/3 | 23 | 6 次 DENSE、2 对 DW 采样与 PW 投影、3 次残差融合。首个数值偏差在首层卷积 |
| KWS | 13 | 12 / 380 | 5/5 | 1 | 49×10×1 输入在提交前重排至 25×6×4，10×4、步长 2 转为 5×2、步长 1。主机预处理另计 |
| MobileNetV2 | 68 | 63 / 2,992 | 3/3 | 5 | 34 次 PW、17 次 DW、8 次独立 ADD。处理 1,001 类尾通道和 UINT8 边界 |
| EfficientNet-Lite0 | 64 | 59 / 2,772 | 2/3 | 6 | 9 次 DW5、32 次 PW，参数跨常量区。`FudanPed00006` 的 Top-1 与 LiteRT 不同 |

这些小样本只检查回归一致性。模型准确率需独立验证集。周期以[同一基准的实测与 Vela 估算](../../../evaluation/npu/v2/reports/v2_benchmark_summary.csv)分列，U55 一侧没有实板周期。Vela 报告中的 SRAM 是网络运行时分配，例如 VWW 72.73 KiB、KWS 21.78 KiB，不能和芯片内部共享缓冲或 TinyNPU 的 32,000 B 本地预算直接比较。首版执行器仅主要数组已有 55,968 B，详见[资源记录](verification_zh.md)。

### 量化误差定位

[主机逐层重放](../../../evaluation/npu/v2/design/rounding.py)使用原始未融合的 P7 图，从输入开始独立传播激活。基线核对所有存档张量和实板最终输出摘要。分组替换计算规则后，与 LiteRT 2.1.2 的 `BUILTIN_REF` 比较。[48 次数值实验](../../../evaluation/npu/v2/reports/v2_rounding_study.csv)覆盖 Lite0 和 ResNet8 各三份输入、每份八种模式。

- Lite0 的 `FudanPed00006` 样本中，第 400、608 类的 Softmax 前得分在 TinyNPU 为 3、2，在 LiteRT 为 −1、1。首层已有 2,968 个元素相差 1 码。只改卷积乘数精度仍有 2,967 个不同。卷积改为归一化 Q31 高字舍入和右移舍入后，前九个张量一致，首次残差加法仍有 18,473 个元素不同。
- 两支输入先各自左移 20 位并按公共尺度对齐，求和后统一重定标，配合上述卷积改动，该样本 61 个可比张量全部一致。ResNet8 还需在 GAP 直接对原始有符号码求均值舍入，避免在半整数处因零点平移改变舍入方向。
- 将三项组合并保留原 FC 和 Softmax，六份输入的 228 个可比张量及六份分类输出全部与 LiteRT 一致。若同时把 FC 改为双舍入，只有 226 个张量一致。该实验只在主机运行，当前位流仍采用原有舍入，三端报告和上表维持实测值。

在安装了 [U55 依赖](../../../sdk/app/u55_models/tools/requirements.txt)、有原始模型与 `work/p7/models` 归档的环境中执行 `OPENBLAS_NUM_THREADS=1 python -B -m evaluation.npu.v2.design.rounding`。

### 全窗口平均池化上板

对输入输出量化域相同、无填充、无融合激活的 INT8 全窗口 `AVERAGE_POOL_2D`，[编译器](../../../tools/tinynpu/v2/graph/reductions.py)将 GAP 的硬件零点设为 0，保留前后层的真实量化域。这样对有符号码的均值直接舍入。例如输入码 −1 和 0，零点 −128，原来先减零点得到 127.5，舍入再加零点得到 0。直接对 −0.5 舍入得到 −1。这个规则不能套用到一般的 `MEAN`。

[70 个用例](../../../dv/npu/v2/avgpool.py)完成 [C、DV、FPGA 验证](../../../evaluation/npu/v2/reports/v2_avgpool.csv)，回读共 65,764 B。

- 64 个分块覆盖 65,536 对有序 INT8 输入。三端结果与 LiteRT 的 1×2 平均池化、整数公式一致。
- 直接输入 LiteRT ResNet8 的三份 8×8×64 中间张量，三端输出均与其 64 个通道逐字节一致。实板分别为 2,004、2,000、2,000 拍。
- 只替换池化指令的三份 ResNet8 整网变体验证了 `gap_raw` 参考，实板均值 693,146 拍，Top-1 均与 LiteRT 一致。上游卷积和残差仍沿用原量化，最终概率的最大误差从 23 码增至 27 码。因此编译器只对显式声明此语义的池化启用该路径，五网主表保留原 P7 流。

### ped035 检测器

[该模型](../../../evaluation/npu/yolo/ped035/ped.json)采用 MobileNetV2-0.35 骨干和 YOLOv5 风格检测头，输入 224×224 RGBx，单类行人，参数 382,448 B。[原始 128 次启动](../../../evaluation/npu/yolo/ped035/ped.cmd)用于标量参考。[优化打包](../../../dv/npu/v2/yolo.py)在权重不变时融合 29 个 SiLU、消除 4 个 CONCAT，保留 95 次启动，包括 59 个 PW、17 个 DW、6 个 DENSE3、7 个 CONCAT、3 个 MAX5、2 个 UP2 和 1 个 CONV3。

[原板测](../../../evaluation/npu/v2/reports/v2_yolo.csv)与[流水版复测](../../../evaluation/npu/v2/reports/v2_pipe_yolo.csv)在相同三张图上核对步长 8、16、32 的原始检测头，每张 15,680 + 3,920 + 980 = 20,580 B。流水版三例均通过 C、DV、FPGA，合计回读 61,740 B。输入包、描述符与输出 SHA-256 及数据读写字数与前版相同。每张平均板端周期从 8,188,115 降至 6,839,486，下降 16.47%。

[全部 34 张留出图](../../../evaluation/npu/v2/reports/v2_yolo_all.csv)的三头结果共 699,720 B，三端一致。[框解码与 NMS](../../../evaluation/npu/yolo/decode.py)在主机执行，[逐图结果](../../../evaluation/npu/v2/reports/v2_yolo_all_detections.csv)恢复出 101 个预测框，在 IoU ≥ 0.5 时匹配到 84 个标注框中的 69 个。此项未覆盖通用 YOLO 导入、多类模型、任意输入分辨率或板端 NMS。

[同权重跨框架比较](../../../evaluation/npu/v2/design/ped_compare.py)先核对参数包与逐张输入、金标和板端回读摘要，再将 RGBx 去掉第 4 字节供 LiteRT 运行。每个检测头保留原始 20 个通道，解码和误差统计只用前 18 个。[LiteRT 逐图结果](../../../evaluation/npu/v2/reports/v2_yolo_all_litert.csv)共 103 个预测框、67 个真阳性。与 FPGA 回读比较，629,748 个有效输出中有 415,787 个不同，平均绝对误差 1.5664 码，最大 48 码。[Vela 周期](../../../evaluation/npu/v2/reports/v2_yolo_all_vela.csv)取同一 TFLite 图的编译估算，未获取 U55 芯片的检测结果或周期。

### VWW 等价图

[裁剪器](../../../tools/tinynpu/v2/graph/prune.py)只接受单支路分类图。对于 PW → DW → PW，若末端 PW 的某个输入列对所有有效输出均为零，则删除上游 PW 对应输出和 DW 对应通道不会改变末端点积。末尾 PW → GAP → FC 另可删除严格恒为 FC 输入零点的通道。要求该 PW 的整行权重为零、偏置非正、中间零点与输出零点均为 −128，且裁剪保留 −128。GAP 对常量零点求均值仍为零点。通道数向上补齐到 4 时保留原来无贡献的通道，不插入新的算术。

[独立检查入口](../../../dv/npu/v2/pruned.py)读取 `work/p1/v2_benchmark`，按原始板测摘要校验输入、常量与输出，重放原图及新图，逐字节比较每层保留通道和最后 4 B。新套件复用原始 `.gold`，另存 `equivalence.json`，包含通道映射、命令、参数、输入与输出的 SHA-256。已有目录会被拒绝。

```bash
python3 -B -m dv.npu.v2.pruned v2_pruned_check
```

三份 VWW 输入的 [C 回放](../../../evaluation/npu/v2/reports/v2_pruned_equivalence.json)各核对 191,444 B 保留张量，[裁剪图三端记录](../../../evaluation/npu/v2/reports/v2_pruned.csv)含 9 次实板运行。逻辑 MAC 从 7,489,664 降至 3,774,684，参数从 242,528 B 降至 44,264 B。启动仍为 30 次，流从 920 B 增至 960 B。KWS 同样扫描后未发现可删除的完整通道组。上述改写改变了图和工作量，应独立列出周期并保留 P7 同图基线。
