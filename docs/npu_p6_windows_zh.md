# P6 卷积窗口与算子融合

[文档总览](npu_index_zh.md) · [ISA 与 C 模型](npu_isa_zh.md) · [48 组窗口](../evaluation/npu/reports/npu_p6_windows.csv) · [U55 融合命令流](../evaluation/npu/reports/npu_p6_fusion.csv) · [板测对照](../evaluation/npu/reports/npu_p6_board_pairs.csv) · [全部读回记录](../evaluation/npu/reports/npu_p6_board.csv) · [UART 原始日志](../evaluation/npu/reports/npu_p6_board_uart.txt)

**P6 保留 22 个操作码和 64 B 描述符。** 在相同的 48 组卷积上，原 ONNX 路径能编译 8 组，P6 全部生成单条指令，均在 Tang Nano 20K 上通过。Vela 5.3.0 为 U55-32 编译这 48 组时也都只启动一次计算。P6 整机 Logic 比 P5 少 186，BSRAM 和 DSP 持平，Ibex 保留 32 KiB SRAM。

使用 `-P2 p6` 位流、`TN_MODEL_P6` 和 `--target p2_p6` 编译目标。常用 1×1、3×3 和 DW5 优先使用原有快速路径。主要收益是新增可以直接执行的形状，并减少中间张量搬运。普通大窗口卷积的权重和输入带宽仍是瓶颈。

## 1. FPGA 资源和时序

同一 GW2AR-LV18QN88C8/I7，Gowin Education V1.9.11.03。下表取[完整 SoC 布局布线结果](../evaluation/npu/reports/npu_p6_resources.csv)，均含 Ibex、Flash XIP、32 路 INT8 MAC 和 BL4 SDRAM 控制器。P5 详见[基线报告](npu_p5_ew_zh.md)。

| 布局布线项 | P5 | P6 | P6 − P5 |
| --- | ---: | ---: | ---: |
| Logic | 19,250 | 19,064 / 20,736 | −186 |
| LUT | 14,850 | 14,870 | +20 |
| ALU | 3,926 | 3,726 | −200 |
| Register | 6,890 | 6,817 | −73 |
| CLS | 10,097 | 10,028 / 10,368 | −69 |
| BSRAM | 46 | 46 / 46 | 0 |
| SSRAM (RAM16) | 79 | 78 | −1 |
| DSP | 18.75 | 18.75 / 24 | 0 |
| NPU 域估算 Fmax | 54.915 MHz | 54.308 MHz | −0.607 MHz |
| CPU 域估算 Fmax | 33.290 MHz | 32.323 MHz | −0.967 MHz |
| 最小 setup / hold 裕量 | +0.309 / +0.256 ns | +0.105 / +0.256 ns | −0.204 / 0 ns |

[构建脚本](../sdk/fpga-build.ps1)分别约束 Logic、Register、CLS、BSRAM、SSRAM 和 DSP 不超过 P5 总量。Logic 内的 LUT 子项多 20 个。单列综合阶段的 `u_npu` 层级，LUT 8,510 → 8,462，ALU 3,356 → 3,159，寄存器 4,007 → 3,934，BSRAM 29 → 29。两种统计来自不同阶段，不能混加。

两个时钟域满足 54/27 MHz 约束。BSRAM 已用满，CLS 占约 97%，建立时间裕量窄，重新布局布线需复查。原有 `clk_27m_d` 通用时钟布线警告 `PR1014` 仍在。测试只覆盖本次板卡和运行条件。P6 位流 SHA-256 为 `b3552a5c93327d85deee64584988f1922fc23a4542192b82b19d774bb62ed90b`。

### 如何腾出资源

- [几何检查](../rtl/npu/tn_geometry.sv)复用池化的尺寸检查和原乘法器，用两个准备周期算出核面积与内积长度。普通卷积沿用[取窗单元](../rtl/npu/tn_route.sv)，每条指令只计算一次补边起点，无需在 SDRAM 物化 im2col。
- DW 复用[输入缓存](../rtl/npu/tn_operand_cache.sv)。有效核高不超过 8 时使用 8 行 × 256 字布局，更高时将列地址的最高位用作行号，改为 16 行 × 128 字。按最大补边选 1、3 或 7 个保护像素，不增加存储。
- [MAC](../rtl/npu/tn_mac.sv)对相邻乘积求和用 17 位，累加用 30 位。旧 3×3 宽通道路径的上界为 `9 × 1280 × 255 × 128 = 376012800 < 2^29`。符号扩展到 INT32 之后才加偏置。软件仍须满足偏置相加不溢出的约束。
- [GAP](../rtl/npu/tn_gap.sv)累加 `x+128`，因 `224 × 224 × 255 < 2^24`，每个和只需 24 位。除法恰好半单位时按相对零点的方向舍入。[量化器](../rtl/npu/tn_quant.sv)将符号恢复与舍入合并，并独立检查高位溢出。独立与融合 SiLU 共用查表逻辑。

## 2. 卷积窗口与 U55 的边界

| 属性 | P5 | P6 | U55 参考 |
| --- | --- | --- | --- |
| 普通卷积 | PW、3×3 | 另支持矩形核，两轴各 1–16，`Kh × Kw × Ci ≤ 2044` | 核宽、高独立配置，支持 8×8 或 4×4 核分解 |
| DW | 3×3、5×5 | 两轴各 1–8，倍率 1。有效核高 > 8 时输入宽 ≤ 114 | 独立的 DEPTHWISE 计算路径 |
| 步长 | 固定窗口两轴相同 | 两轴分别选 1 或 2 | 两轴分别选 1–3 |
| 膨胀率 | 1 | 两轴分别选 1 或 2 | 两轴分别选 1 或 2 |
| 补边 | 由固定窗口决定 | 四边分别 0–7，每侧小于该轴有效核长 | 四边可设 |
| 激活 | 部分卷积可选裁剪或 SiLU | 可依次叠加残差、裁剪、Q4.4 SiLU | 可设激活上下限、tanh、sigmoid 或 LUT |

U55 参数见 [Arm Ethos-U55 r2p0 TRM 第 85 页](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18?token=#page=85)。P6 缺少步长 3、通用大核分解和可编程的融合 LUT。P6 的通用窗口要求输入和输出通道数为 4 的倍数。RGB 3×3 可继续走 `TN_CONV3`，单通道等特殊输入也可由软件补齐并补零权重。大通道固定 3×3 仍可走原路径，不能套用显式窗口的 K 限制。

`TN_F_WINDOW` 为 D0 的 bit 12，仅用于 `TN_DENSE3` 和 `TN_DW`。D11 高半字编码 `Kw−1、Kh−1、Sx−1、Dx−1、Dy−1`，保留 D11 的裁剪端点以及 D12–D15 的缩放或通道视图字段。`Sy` 使用 D0 原步长。每轴有效核长为 `1+(K−1)×D`，输出长为 `1+floor((N+前补边+后补边−有效核长)/S)`，限 1–224。权重只打包真实采样点。详见 [SDK](../sdk/include/tiny_npu_ops.h) 和 [C11 校验](../tools/tinynpu/tn_model.c)。

```c
// KWS 首层的窗口示例。调用者另填地址、权重、量化参数和零点。
tn_op_desc d = {0};
d.cmd = TN_ABI_V1 | TN_DENSE3;
d.hin = 49; d.win = 10; d.cin = 4; d.cout = 64;
d.top = 4; d.bottom = 5; d.left = d.right = 1;
if (tn_window_config(&d, 10, 4, 2, 2, 1, 1)) return -1;
// hout=25, wout=5, reserved=0x193
```

### 同形状编译和板测

[48 项明细](../evaluation/npu/reports/npu_p6_windows.csv)使用 16×16×16 输入和 16 输出通道，覆盖 SAME、VALID、步长 1/2、膨胀 2 和不等步长。P5 统计原有通用 ONNX 编译器（P4 快速路径，P5 继承），未计手工补零等离线改写。8 组可编译，其中 7 组为单条，1 组为 DW + PW。P6 采用 41 条显式窗口和 7 条原有快速指令。U55 的 48 个 TFLite 图均无 CPU 算子。

| 类型 | P6 板测周期合计 | U55-32 Vela 估算周期合计 | 合计之比 | 单例周期比中位数 |
| --- | ---: | ---: | ---: | ---: |
| 28 个普通卷积 | 1,708,711 | 780,205 | 2.19× | 2.13× |
| 20 个 DW | 254,492 | 393,003 | 0.65× | 0.83× |
| 全部 48 个 | 1,963,203 | 1,173,208 | 1.67× | 1.37× |

P6 取 `p6_onnx_board_cycles`。U55 使用 Vela 5.3.0、Ethos-U55-32、High End Embedded、Shared SRAM。两边时钟为 54 MHz 和 500 MHz，内存系统不同。各形状各执行一次的周期合计用于识别瓶颈，不能推算实际网络加速比或 U55 芯片延迟。P6 的普通大核仍逐点取数，DW 靠行缓存复用，两者受带宽影响不同。

两组 TinyNPU 测试有意分开。[ONNX 测试](../tools/tinynpu/p6_selftest.py)使用 PTQ，独立 NumPy、C、RTL 和板上读回匹配。[显式窗口测试](../dv/p6_vectors.py)强制走 WINDOW，以与 LiteRT 相同的 INT8 输入、权重和量化尺度做对照。48 组输出与 LiteRT 参考的最大绝对差均为 1 个量化单位。两组使用相同源滤波器，PTQ 后的数值不能互换。普通 3×3、步长 1 的板测分别为 37,710 和 57,776 拍，保留固定路径可以利用原行缓存。

## 3. 算子融合可组合到什么程度

按 9 个操作码分别统计 `ADD`、`clip`、`SiLU` 的非空标志组合，P5 为 10 种，P6 为 **47 种**。这个计数不展开 EW 的 5 种模式，也不对窗口、步长或广播重复计数。它衡量编码灵活性，不能作为性能分数。

| 起始算子 | 可选后处理，按执行顺序 | P6 非空组合 |
| --- | --- | ---: |
| CONV3、PW、DW、DENSE3、DW5 | 同形残差 ADD → clip → SiLU | 5 × 7 |
| FC、ADD、MUL、EW | clip → SiLU | 4 × 3 |

- MAC 先按通道重定标、加 `zm` 并饱和到 INT8。残差加法读取这个中间值，与 RHS 分别缩放舍入，再求和、加 `zy` 并饱和到 INT8。之后才按 D11 裁剪并执行 SiLU。FC 补齐通道保持 `zy`。融合不改变中间 INT8 舍入点。
- SiLU 要求激活输入输出为有符号 Q4.4，`zy=0`。不含残差的 MAC 还要求 `zm=0`。硬件能校验零点，生成方负责量化尺度。`VIEW` 和残差都用 D12–D15，不能同时编码。通用窗口可以和视图组合，普通卷积只支持输出视图。
- [ONNX 编译器](../tools/tinynpu/lower.py)合并相邻、单消费者的卷积和同形 Add，可以继续合入 ReLU 或 Clip。输入顺序反转时同时交换两组缩放。`Conv → ReLU → Add` 不会被改成 `Conv → Add → ReLU`。一般量化域的 SiLU 保留 LUT 实现。EW、视图及显式 Q4.4 组合可以通过 SDK 构造。P6 目标只生成纯 NPU 包，TNHY 沿用原版本。

### 7×7 残差实测

16×16×16 输入，步长 1，SAME，残差取原输入。拆分版本为卷积与带 ReLU 的 ADD，融合版本在卷积描述符中设置 ADD 和裁剪。两组使用 [ONNX 生成的程序](../tools/tinynpu/p6_selftest.py)，在同一 P6 位流上运行，输出分别逐字节一致。

| 图 | P6 拆分周期 | P6 融合周期 | 变化 | 减少 DMA |
| --- | ---: | ---: | ---: | ---: |
| Conv → Add → ReLU | 294,396 | 307,163 | **+4.34%** | 8,192 B |
| DW → Add → ReLU | 45,052 | 40,407 | **−10.31%** | 8,192 B |

[执行器](../rtl/npu/tn_engine.sv)在量化开始时预读首个残差字，发射前一组末通道时请求下一个字。残差读取共用 DMA，融合时关闭下一组权重预取。7×7 普通卷积的 `K=784`，等待权重的代价超过省下的写回和读取。DW 的 `K=49`，受益于减少中间张量。部署带大核残差的网络时，可用 `--no-fuse-residual` 生成拆分版对测。当前编译器按合法性融合，不会根据板上周期自动择优。

[U55 的六个对照图](../evaluation/npu/reports/npu_p6_fusion.csv)使用相同形状与源滤波器。Vela 5.3.0 均生成一个 NPU 分区，CPU 算子为 0。单卷积启动一次，增加残差后启动两次，分别执行 CONV 或 DEPTHWISE 和 ELEMENTWISE.ADD。显式 ReLU 使 ADD 的激活范围从 [−128,127] 变为 [0,127]，启动次数不变。[脚本](../evaluation/npu/u55/p6_fusion.py)对照了编译后的二进制命令和寄存器日志。U55 与 TinyNPU 的命令粒度、量化域和缓存调度不同，不能用命令数判断两者快慢。

## 4. 实板表现

Tang Nano 20K 临时加载 FPGA SRAM，未写 Flash。NPU 周期含取指、计算、访存和写回，排除上传、回读及 CPU 前后处理。除注明的历史基线外，每个配置和输入运行一次，短程序会受刷新相位影响。DMA 统计为硬件计数器接受的读写字数乘 4，不包含取指。

### 与 P5 成对对照

下表抽取自 [26 组同输入实测](../evaluation/npu/reports/npu_p6_board_pairs.csv)。中间列在 P6 执行原有 P5 程序，最后一列正数表示少搬运。22 组融合小图相对列出的拆分基线少用 29.98%–74.72% 周期。这些样例含显式拆开的激活操作，可用来衡量一次消除多个中间结果的收益，不能推算整网性能。

| 负载 | P5 | P6 跑旧程序 | P6 优化后 | 相对 P5 | 节省 DMA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 1×3，原为补零 3×3 | 37,726 | 37,716 | 24,874 | −34.07% | −3,648 B |
| DW 3×1，原为补零 3×3 | 13,600 | 13,588 | 12,025 | −11.58% | 96 B |
| DW 3×3 膨胀 2，原为补零 5×5 | 17,977 | 17,976 | 14,014 | −22.04% | 256 B |
| PW 已含残差，再合入 clip | 16,528 | 12,621 | 7,787 | −52.89% | 2,376 B |
| 普通 3×3 + ADD + clip | 4,810 | 4,815 | 3,368 | −29.98% | 1,120 B |
| DW + ADD + clip + SiLU | 5,278 | 5,257 | 2,338 | −55.70% | 1,680 B |
| EW SUB + clip | 4,987 | 4,987 | 2,771 | −44.44% | 1,080 B |
| ResNet8 | 910,472 | 910,413 | 895,798 | −1.61% | 32,768 B |

1×3 普通卷积减少了无效乘法，但通用取窗没有使用固定 3×3 的行缓存，DMA 多了 3,648 B。PW 原有的融合残差也能从预读中获益。[ResNet8](../dv/p6_resnet.py) 使用 `FudanPed00001`，只将第 3 条 DENSE3 和第 4 条 ADD 合并，17 条指令减到 16 条。保留的 16 个张量共 104,536 B 与原程序匹配，板上输出 CRC32 为 `2372C588`。

### 关键词识别

[KWS 改写](../dv/p6_kws.py)用一条 `10×4`、步长 `2×2` 的普通卷积替代 Ibex im2col 和首条 PW。输入为已经量化的 49×10 MFCC 特征。第一个物理通道承载数据，另外三个通道的权重补零。12 条 NPU 指令都无需 CPU 运算内核，五个样本的 60 个保留张量逐字节匹配原混合路径。

| 项目 | P4 混合执行 | P6 纯 NPU |
| --- | ---: | ---: |
| CPU 算子数 / NPU 指令数 | 1 / 12 | 0 / 12 |
| NPU 平均周期 | 320,900.3 | 399,360.4 |
| 参数字节数 | 30,096 | 37,776 |
| CPU 内核平均用时 | 9.293 ms | 0 ms |
| 从提交到完成的平均耗时 | 15.341 ms | **7.404 ms** |

[原 P4 板测](../evaluation/npu/reports/npu_p4_dense_uart.txt)每个样本取两次，共十次。P6 取同五个样本各一次。耗时为 `cpu_ticks / 27000` 毫秒，含 CPU 调度和等待，不含音频特征提取、JTAG 与 UART。首层多计算了补齐通道，NPU 周期增加 24.45%，外部 SDRAM 参数增加 7,680 B。去掉 CPU 展窗后，提交到完成的耗时缩短 **51.74%（2.07×）**。这里只验证这五个输入的输出一致性，未重测全数据集精度。

## 5. 验证与复现

### C、RTL 和编译器

在仓库根目录的 Linux 或 WSL 中执行。需要 C11、Python 3.10 或更新版本、Icarus Verilog、Verilator，另为 ONNX 安装[编译器依赖](../tools/tinynpu/requirements.txt)。`TN_PY` 指向该 Python 环境。仅跑基础和专项时使用 `bash dv/run_p6.sh`。包含整网时先按 [P4 复现](npu_p4_dense_zh.md#复现)准备 `work/p1/u55_32_p4` 和 `work/p4/vision`，按 [P5 分类回放](npu_p5_ew_zh.md#6-使用和验证)生成 `work/p5/vision/resnet8__FudanPed00001.cmd` 及其参数、输入和张量跟踪。

```bash
export TN_PY=/path/to/onnx-env/bin/python
bash dv/run_p6_math.sh
bash dv/run_p6.sh --models
grid=$(cat work/p6/onnx/latest.txt)
"$TN_PY" -B -m dv.p6_board --prepare --kws --onnx "$grid"
```

- [独立算术测试](../dv/tb_p6_math.sv)校验量化输出 21,080 项、GAP 输出 66,092 项以及 K=11,520 的 64 个 MAC 极值结果。[C11 已知答案](../dv/tb_tn_model.c)还检查显式空洞卷积、残差前饱和、先裁剪后 SiLU 和错误参数不改描述符。
- [回归脚本](../dv/run_p6.sh)先在 P5 重放 127 个 P5 程序与 26 个对照，再在 P6 用可变延迟模型和 BL4 SDRAM 各跑 387 个程序。其中 150 组专项、2 个 ResNet8 版本、5 个 KWS 样本、103 个基础回归和 127 个 P5 程序。两轮都核对张量及读写字数，153 个未改写的 P5 程序与原硬件模型一致。
- [独立整数参考](../dv/p6_vectors.py)覆盖 189 个张量、218,920 B，各类后处理组合、非对称补边、16×16 普通卷积、K=2044、DW 行缓存宽度边界和视图保护字节。另在 [RTL 测试台](../dv/tb_npu.cpp)验证非法标志、越界、错误尺寸和不兼容配置。
- 另用 BL4 执行 48 个编译器窗口程序和 4 个 7×7 残差程序。`work/p6/onnx/latest.txt` 记录本次生成目录。最终 BL4 周期见 `work/p6/stream.log` 和 `work/p6/onnx/rtl.log`。

### Tang Nano 20K

PowerShell 中运行以下命令，替换实际串口。已有对应位流时，两条构建命令可使用 `-CheckOnly`。脚本验证芯片 ID，临时配置 FPGA，加载测试固件并覆盖 SDRAM 测试区。

```powershell
.\sdk\fpga-build.ps1 -P2 p5
.\sdk\fpga-build.ps1 -P2 p6
.\sdk\yolo-board.ps1 -Port COM27 -P2 p5 -Suite p6_p5
.\sdk\yolo-board.ps1 -Port COM27 -P2 p6 -Suite p6_p6
.\sdk\yolo-board.ps1 -Port COM27 -P2 p6 -Suite p6_kws
.\sdk\yolo-board.ps1 -Port COM27 -P2 p6 -Suite tn_model_p6
.\sdk\yolo-board.ps1 -Port COM27 -P2 p6 -Suite p6_onnx
```

在 WSL 中核对上传文件、位流与固件指纹、执行状态、CRC、读回字节、DMA、计数器和心跳。板上只回读有效输出和指定父张量，逐层跟踪在仿真中完成。

```bash
grid=$(cat work/p6/onnx/latest.txt)
TN_P2=p6 python3 -B -m dv.tn_model_vectors --board
python3 -B -m dv.p6_board --kws --legacy --onnx "$grid"
```

| 套件 | 位流 | 执行次数 | 读回字节 |
| --- | --- | ---: | ---: |
| p6_p5 | P5 | 26 | 21,696 |
| p6_p6 | P6 | 152 | 204,540 |
| p6_kws | P6 | 5 | 60 |
| tn_model_p6 | P6 | 103 | 462,420 |
| p6_onnx | P6 | 52 | 149,760 |
| 合计 | | **338** | **838,476** |

本次五个套件均通过，未出现上传重试。输出在 `work/p6/board/{runs.csv,pairs.csv,resources.csv,uart.txt}`。

### Vela 对照

为 [U55 工具](../evaluation/npu/u55/requirements.txt)另建环境，`U55_PY` 与 `vela` 位于同一 bin 目录。命令在仓库根目录执行。尚未跑板时省略 `--board work/p6/board/runs.csv`，只测试编译覆盖时也可省略 `--rtl`。

```bash
export U55_PY=/path/to/vela-env/bin/python
"$TN_PY" -B evaluation/npu/u55/p6_windows.py --vela-python "$U55_PY" \
  --rtl --board work/p6/board/runs.csv > work/p6/windows.csv
"$U55_PY" -B evaluation/npu/u55/p6_fusion.py > work/p6/fusion.csv
```
