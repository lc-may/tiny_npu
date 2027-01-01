# P2 的 YOLO11n、混合精度投影与 UART 启动

P2 在 [P0 算子融合](espdl_p0_zh.md)和 [P1 归约与预取](espdl_p1_zh.md)的基础上，新增 COCO-320 的 P4、S3 两份整网。ESP-DL [固定版本](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models)共 55 个文件，统计按文件计，同一网络的不同芯片导出分别计数。

**33 份整网通过 C 模型、BL4 RTL DV 和实板验证，22 份编译受阻。** 33 份合计 3,844 条 LAUNCH，C 模型与 NumPy 核对 3,542 个保留张量。DV 核对全部 157,159,596 B 中间和最终结果。板上回读 1,215,560 B，与 C 输出逐字节相同。FPGA 合计 590,752,183 周期，DV 合计 590,752,247，单模型最大相对周期差 0.01167%。每份实测一次，初始 SDRAM 时序会影响周期。

另有 37 个专项用例，包括 18 个动态矩阵、注意力、Softmax 及兼容性正例，6 个 W8A16 投影，13 个预期拒绝。权重未对齐返回 `0x304`，其余越界、别名、非法字段等返回 `0x404`，错误组均为零发射、零张量读写。加上 P0 的 5 个和 P1 的 18 个，三个阶段共核验 93 次实板执行。

## 同一批 31 份模型的周期变化

对 [914cbef 基线](espdl_board_zh.md)的 31 份文件，逐一核对源文件、输入及全部输出的 SHA-256。三项均保持一致。FPGA 总周期从 **578,215,835 降至 445,635,954，减少 22.93%**。下表使用同一输入的 54 MHz 硬件计数。降幅按相对基线计算，空项表示该阶段未单独测量。

| P4 导出 | 基线 | P0 | P1 | P2 | 累计降幅 |
|---|---:|---:|---:|---:|---:|
| 人脸检测 MNP | 950,285 | 376,029 | 372,697 | 372,613 | 60.79% |
| 人脸特征 MFN | 42,222,688 | — | — | 18,463,514 | 56.27% |
| 人脸特征 MBF | 63,199,475 | — | — | 30,978,399 | 50.98% |
| PP-OCR v6 识别 | 19,333,632 | 18,690,375 | 12,683,109 | 12,683,091 | 34.40% |
| ReID OSNet | 11,111,463 | — | 9,158,788 | 9,158,797 | 17.57% |
| 行人检测 | 7,172,170 | 7,170,739 | 6,596,935 | 6,596,378 | 8.03% |
| ESPDet 224 猫 | 8,092,407 | 7,738,448 | 7,731,447 | 7,731,680 | 4.46% |
| MobileNetV2 手势 | 3,163,476 | — | 3,027,047 | 3,027,019 | 4.31% |
| MobileNetV2 ImageNet | 21,581,901 | — | — | 20,904,686 | 3.14% |

31 份的 LAUNCH 数从 4,673 降到 3,276，指令流从 155,932 B 降到 107,800 B，参数与张量总流量从 476,520,904 B 降到 397,596,792 B。P2 在原有包上保持 P1 的指令数和总流量。两平台的 MFN、MBF 四份包贡献了 111,962,200 个节省周期，占总收益 84.45%。收益主要来自前两阶段对分解算子和中间张量的优化。P1 和 P2 同网测量相差几十至几百个周期，无法据此归因于启动方式变化。

## 与 ESP-DL 的公开数据比较

[逐模型实板表](espdl_p2_board_zh.md)和[逐配置 CSV](../../../evaluation/npu/v2/reports/v2_opt_compare.csv)覆盖 85 条公开计时中的 52 条。实板时间与公开模型时间之比的中位数为 P4 的 3.154、S3 的 1.195、S31 的 1.913。4 条耗时短于公开计时，均对应 S3 的手势、MSR 和 ImageNet 单核与多核设置，其中多核只差约 0.1%。S31 使用对应 P4 导出。两边硬件、时钟、运行时及计时范围不同，不能据此推断同频效率或已达到 U55-32 Deep。

- 新增 YOLO11n 320 实测约 1,344 ms，分别是 P4 公开 312.5 ms 的 4.300 倍、S3 公开 961.5 ms 的 1.397 倍。P4 包对照 S31 公开的 529.9 ms 为 2.536 倍。
- [任务输出](../../../evaluation/npu/v2/reports/v2_opt_semantics.csv)使用实板回读与主机模拟的 ESP 运算规则比较。16 份 S3 样例的逻辑码完全一致。P4 的半值取偶与部分 TinyNPU 算子的半值远离零会造成差异。P4 COCO-320 有 163,430 / 302,400 个码不同，最大相差 21，最高分框 IoU 为 0.922436，S3 为 1.0。两份 ImageNet 都得到 `281 tabby`，OCR 两边均为“示例分区B”。
- 每份模型只检查一个输入。三端一致性以 TinyNPU 的量化规则为准。未在 ESP 芯片上复测，也未做全数据集准确率或 COCO mAP 评估。

## YOLO11n 320 的动态权重与逐行 Softmax

两个包均为单输入 320×320 RGB、252 节点的 PPQ 图。编译器验证注意力子图的拓扑、形状、量化指数、常量、切片和转置顺序。输入在主机折叠为 160×160×12。Ibex 负责装载、提交、等待和读回，两个动态 MatMul 和中间的 Softmax 均在 NPU 上完成。无需 CPU 读回中间矩阵后再发第二段图。

1. **动态 PW** 复用点积阵列和量化单元。[D15 标记](isa_zh.md)为 `0x4d4d`，D4 从独占的 64 KiB 暂存槽起点取 OC4 布局的右矩阵，D5 从主参数区取量化系数。K、N 均四对齐，K×N ≤ 65,536，权重不得与输入或输出槽重叠。保留普通 PW 的静态参数检查。
2. **注意力布局** 将 10×10×256 的 QKV 分为两头。每头 Q、K、V 的宽度为 32、32、64。K 用常量置换矩阵和一次 PW 重排，V 用 16 组切片和树形拼接重排。每头执行 100×32 乘 32×100，再执行 100×100 乘 100×64。保留位置编码支路和残差前的 INT8 饱和边界。
3. **逐行 Softmax** 先以 LUT 完成 89/64 的缩放并舍入到 INT8。D15 为 `0x534d` 时 H=1，W 表示行数，C 表示每行元素数。256 项 Q20 指数表只装载一次。每行减最大值、累加指数后用逐位除法得到 Q0.7，输出上限为 127。旧的单向量路径仍可用。具体见[编译器](../../../tools/tinynpu/v2/espdl/attention.py)、[硬件](../../../rtl/npu/v2/compute/tn_softmax.sv)及 [C 模型](../../../tools/tinynpu/v2/cmodel/tn2_model.c)。

| 整网 | LAUNCH | 指令字 | BL4 DV 周期 | FPGA 周期 | 54 MHz 毫秒 |
|---|---:|---:|---:|---:|---:|
| P4 COCO-320 | 284 | 2,166 | 72,558,087 | 72,558,084 | 1,343.67 |
| S3 COCO-320 | 284 | 2,166 | 72,558,044 | 72,558,145 | 1,343.67 |

每个包读 13,972,923 字、写 2,664,600 字。DV 逐步比对 10,658,400 B，实板回读全部检测头 302,400 B。[整网记录](../../../evaluation/npu/v2/reports/v2_opt_320.csv)与[逐条 DV 记录](../../../evaluation/npu/v2/reports/v2_opt_320_profile.csv)分别保留。周期包含指令取指、发射和执行，排除串口传输、输入预处理、解码及 NMS。

| P4 的 DV 开销 | LAUNCH | 周期 | 占比 |
|---|---:|---:|---:|
| DENSE3 | 35 | 29,262,428 | 40.33% |
| LUT | 57 | 12,618,858 | 17.39% |
| 静态 PW，含 K 重排 | 47 | 11,212,220 | 15.45% |
| CONCAT、SLICE | 115 | 13,962,925 | 19.24% |
| 动态 PW | 4 | 83,600 | 0.12% |
| 逐行 Softmax | 2 | 441,075 | 0.61% |

表中列主要操作。按解码后的 D15 区分动态 PW，四次的发射序号为 96、131、135、170，Softmax 为 98、137。两类新增操作合计只占 0.72%，重排的开销已计入静态 PW、切片和拼接。下一轮应优先检查 DENSE3 的窗口复用、卷积后查表和跨层张量写回。整网较慢不能直接归因于 CPU 回退。

## W8A16 的适用范围

独立接口 [compile_w8a16](../../../tools/tinynpu/v2/graph/w8a16.py) 接受 `(H,W,K)`、INT8 权重 `[N,K]`、偏置和逐通道右移。激活和结果为小端 INT16，每像素补齐到偶数通道。每个投影生成 10 条现有 INT8 操作，分解有符号高字节、重定位低字节、展开权重，再以间隔 255 码的多个窗口累加并恢复结果。支持半值远离零、取偶和向正无穷。编译器检查 INT32 溢出、展开宽度、张量槽及参数容量。没有新增原生 INT16 MAC。

| [三端用例](../../../evaluation/npu/v2/reports/v2_opt_p2.csv) | DV 周期 | FPGA 周期 | 板端字节 |
|---|---:|---:|---:|
| P4 两头注意力子图 | 1,099,190 | 1,099,231 | 12,800 |
| S3 两头注意力子图 | 1,099,275 | 1,099,221 | 12,800 |
| LT-DETRv2 的 val_1938，通道 0 至 3，半值远离零 | 595,004 | 595,030 | 2,400 |
| 同层通道 108 至 111，半值取偶 | 4,376,708 | 4,377,051 | 2,400 |

LT-DETRv2 取原包权重、偏置和指数，使用 300 行确定性合成输入，后一个通道组有四个值能区分取偶与远离零。两个通道组的展开宽度不同，不能用两行周期相除估计舍入成本。另有四个板测投影覆盖有符号极值、饱和和半值。完整 LT-DETRv2 仍未支持。

[扩展测试](../../../evaluation/npu/v2/reports/v2_opt_w16_extended.csv)仅在主机运行。每种舍入方式以 12 组各 32 个通道核对该层全部 115,200 个输出，另查 65,536 个有符号码和 64 组随机投影。13 种不合法的主机参数均被拒绝。这些额外测试单独计数。

## 去掉 v2 的 Flash XIP

仅 `-Npu -NpuVersion 2` 使用 844 B 的 `boot_uart` ROM。无论 S2 电平如何，复位后都进入 UART 等待。应用装入 0x20000000 开始的片内 SRAM，断电后需重新装载。原 0x10000000 至 0x103fffff 不再映射。v1、SDRAM 和独立 XIP 工程仍保留原启动方式。本次配置写入易失 FPGA SRAM，未擦写板载 Flash。

| 同一 P2 计算核 | [保留 XIP 的布局布线对照](../../../evaluation/npu/v2/reports/v2_opt_p2_xip_resources.csv) | [UART 实板版](../../../evaluation/npu/v2/reports/v2_opt_p2_resources.csv) |
|---|---:|---:|
| 顶层引脚 | 21 | 15 |
| 全片 Logic / 寄存器 | 19,680 / 6,721 | 19,767 / 6,678 |
| CLS，器件共 10,368 | 10,192 | 10,204 |
| BSRAM / RAM16 / DSP | 30 / 126 / 18.75 | 30 / 126 / 18.75 |
| NPU / CPU 时序报告上限，MHz | 54.676 / 32.931 | 54.086 / 32.119 |
| Setup / Hold 裕量，ns | +0.229 / +0.074 | +0.030 / +0.256 |

去掉 XIP 省出 6 个引脚、43 个寄存器。重新综合和布局后 CLS 增加 12 个，余 164 个，未获得更多 CLS 余量。实际频率仍为 NPU/SDRAM 54 MHz、CPU 27 MHz。Gowin 仍报告 PR1014，`clk_27m_d` 使用普通布线，建立时间余量很小，修改后必须重跑时序。保留 XIP 的 P2 仅作资源对照。

NPU 片上存储按 13×2,304 B BSRAM、102×8 B RAM16 和 4,551 位寄存器向上取整计 **31,337 B**，低于严格的 32,000 B 限额 663 B。全片其余 24 个 RAM16 属于 Ibex 寄存器堆。SoC 的 CPU SRAM 和外部 SDRAM 均单列。

最终重建与板测文件仅第 20 行生成时间注释不同。板测文件 SHA-256 为 `b63e1fe66cb7fd58a69d26bc3ac3201c21bcca795dcbba2be86eb10aa8840438`。去掉所有以 `//` 开头的注释，余行以 LF 连接且不补尾换行，两版 SHA-256 均为 `4af36b882baea7932afa69eedd5553ea6ae060e2c6c8aba84ed5f6d16a7501fa`。

[整机仿真](../../../dv/npu/v2/uart/uart_boot.sh)使用 2∶1 行为 PLL、真实 Ibex 和构建清单。961,814 个 CPU 周期内验证三次 UART 启动、无效下载地址、错误 CRC、SRAM 程序读出 ABI `0x544e0200`，并确认旧 XIP 区的读、写及取指都产生两拍 AHB ERROR 和陷阱。独立寄存器堆仿真核对 25,923 个样本，含 65 次异步复位。

## 还未转换的 22 份文件

[逐文件记录](../../../evaluation/npu/v2/reports/v2_opt_results.csv)列编译器最先遇到的错误。对具有动态 MatMul 的其他图，首个错误可能是 COCO-320 模式不匹配。下表进一步区分编译器工作和硬件需求，详见[原图结构分析](espdl_rtl_zh.md)。

| 文件组 | 份数 | 下一步与硬件边界 |
|---|---:|---|
| YOLO11n 640 检测、姿态、分割 | 8 | 先做保留卷积边缘和步长相位的二维分块。首层 320×320×16 为 1,638,400 B，超过主槽 1,310,720 B。400 位置的注意力还需拆行、重排及适配尾部分支 |
| PP-OCR v6 检测 | 1 | 736 输入需分块，图改写应避免全图物化插零。若分块需频繁复制，可再评估带行距的二维 DMA |
| YOLO26 | 4 | 512 输入折叠后仍为 256，超过常规轴长 224。还需两组注意力和 INT16 检测头，现有投影只覆盖部分数学操作 |
| PP-OCR v6 识别 S16、说话人 TDNN | 4 | 全图或前端使用 INT16，需扩展卷积、统计归约及激活通路，或另做经校准的 INT8 导出 |
| DOAnet、LT-DETRv2 | 5 | 前者涉及流状态、GRU 和浮点，后者涉及混合精度、动态采样、参数容量和排序。每层单独评估分解成本与宽数据路径 |

## 复现与审计

仓库根目录下执行。仅核查 Git 内归档时，用 `python3 -B -m dv.npu.v2.optimization_gate`。它校验历史 P0、P1 各自的源码签名和 P2 当前源码，逐项比对 UART、返回码、读写计数、DV 逐指令哈希和位流标识。使用 `--local` 时还要有本机的 P2 运行目录和回读文件。

完整重跑需先按[基线准备步骤](espdl_zh.md#复现)取固定版本到 `work/espdl/upstream`，安装 [Python 依赖](../../../tools/tinynpu/v2/espdl/requirements.txt)。使用新的工作目录生成以下各组，已有相同包时可用 `optimization --p2 --check` 在临时目录重编核对。P0 和 P1 的精确复现实验请分别检出 `f64f2d8` 和 `13f4659`。

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m tools.tinynpu.v2.espdl.selftest --upstream work/espdl/upstream
python -B -m tools.tinynpu.v2.isa.selftest
python -B -m dv.npu.v2.optimization --p2
python -B -m dv.npu.v2.attention
python -B -m dv.npu.v2.w8a16
python -B -m dv.npu.v2.w8a16 --extended --report work/opt/w16_current.csv
python3 -B -m dv.npu.v2.suite bundle v2_opt_p2 v2_attention v2_opt_w16
bash dv/npu/v2/ibex_rf.sh
bash dv/npu/v2/uart/uart_boot.sh
TN_SIM_JOBS=2 TN_CASE_JOBS=2 bash dv/npu/v2/run.sh v2_opt_320 v2_opt_p2 \
  v2_opt_qsmall v2_opt_q224 v2_opt_q416 v2_opt_qocr v2_opt_qlarge
```

在 PowerShell 使用本机 UART 端口及未用过的运行标签。构建命令会自动调用 `sdk/build.cmd out/boot_uart.hex`。重跑实板会更新本地 `v2_opt_*` 记录。Gowin 每次生成的时间注释会改变文件哈希，所以资源记录需使用本次实际下载的同一个文件。

```powershell
.\sdk\fpga-build.ps1 -Npu -NpuVersion 2
.\dv\npu\v2\regression.ps1 -Suite v2_opt_p2 -Port COM27 -RunTag p2test -ResumeAfterDV
.\dv\npu\v2\espdl_regression.ps1 -P2 -Port COM27 -RunTag p2test -ResumeAfterDV
```

最后在 WSL 下从本次构建和运行记录生成资源、任务语义和实板统计。基线与 P2 报表分开保存。

```bash
python3 -B -m dv.npu.v2.compact_resources > work/opt/p2_build.csv &&
  cp work/opt/p2_build.csv evaluation/npu/v2/reports/v2_opt_p2_resources.csv
python3 -B -m evaluation.npu.v2.espdl.compare --p2 --require-complete --check
python -B -m evaluation.npu.v2.espdl.semantics --p2 --board
python3 -B -m dv.npu.v2.optimization_gate --local
```

在保留工作目录时可用 `python3 -B -m evaluation.npu.v2.espdl.export --p2 converter` 导出独立转换工具。将末参数换为 `packages` 或 `verification` 分别导出 33 份模型包或验证记录。ZIP 及 SHA-256 校验文件位于 `work/espdl/release/`，权重与生成包不随源码提交。
