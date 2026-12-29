# TinyNPU 验证说明

[文档总览](npu_index_zh.md) · [设计说明](npu_design_zh.md) · [配置与 ABI](npu_config_zh.md) · [使用指南](npu_usage_zh.md)

## 1. 验证层次

| 验证层次 | 源码及入口 | 检查内容 |
| --- | --- | --- |
| C11 参考模型 | [run_tn_model.sh](../dv/run_tn_model.sh)、[说明](npu_c_model_zh.md) | 全部 20 个操作码、定点边界、错误码、逐层输出、DMA 计数及完整检测图 |
| MAC | [run_tn_mac.sh](../dv/run_tn_mac.sh)、[tb_tn_mac.sv](../dv/tb_tn_mac.sv) | 16/32 路阵列，首项乘积、有符号极值、PW/DW 路径与行为／Gowin 原语模型 |
| 时钟桥 | [tb_tn_bridge.sv](../dv/tb_tn_bridge.sv) | 快慢时钟域的 APB 与 SDRAM CPU 事务及应答 |
| 量化裁剪 | [tb_tn_clip.sv](../dv/tb_tn_clip.sv) | `TN_P2_POST_CLIP` 的 INT8 裁剪结果与原比较函数，遍历 256³ 组输入 |
| SDRAM | [run_sdram.sh](../dv/run_sdram.sh)、[tb_sdram.sv](../dv/tb_sdram.sv) | 普通和流式 SDRAM 访问、AHB 接口 |
| 指令与执行器 | [run_npu.sh](../dv/run_npu.sh)、[tb_npu.cpp](../dv/tb_npu.cpp) | 提交、错误描述符、指令链、计数以及 C 整数参考逐张量对比 |
| NPU/SDRAM 联合 | [tb_tn_stream.sv](../dv/tb_tn_stream.sv) | 同一执行器接入 SDRAM 流式控制器，检查功能及周期、读写字数 |
| [P0 优化](npu_p0_zh.md) | [p0_compare.py](../dv/p0_compare.py) | 42 组同输入 RTL 对照、实板回读和四个公开网络同样本周期对比 |
| [P1 访存优化](npu_p1_memory_zh.md) | [p1_compare.py](../dv/p1_compare.py) | BL4 引脚及 DMA 队列测试、47 组 C/RTL/FPGA 对照、四个公开网络和布局布线时序 |
| [P2 窗口优化](npu_p2_window_zh.md) | [p2_compare.py](../dv/p2_compare.py) | 67 组 C/RTL/FPGA 回归、三组同输入板测、ONNX 编译测试 |
| [P3 五算子优化](npu_p3_stream_zh.md) | [p3_compare.py](../dv/p3_compare.py) | 83 组 C/RTL 回归、20 组算子和五个 KWS 输入、ONNX 串联测试 |
| [P4 普通 3×3 卷积](npu_p4_dense_zh.md) | [p4_compare.py](../dv/p4_compare.py) | 103 组 C/RTL 回归、ResNet8 逐层计数、四个视觉网络及 20 组单算子和 KWS 板测 |
| 检测图 | [run_yolo.sh](../dv/run_yolo.sh)、[compile_yolo.py](../evaluation/npu/yolo/compile_yolo.py) | 合成向量、指令映射及主机检测输出解码 |
| 实际网络及层 | [evaluation/npu/u55](../evaluation/npu/u55) | P1/P2 算子定向测试、固定公开模型层与分类图、软件数值对照 |
| FPGA | [fpga-build.ps1](../sdk/fpga-build.ps1)、[yolo-board.ps1](../sdk/yolo-board.ps1) | 布局布线、资源、时序、位流绑定、SDRAM 写入 CRC、CPU/NPU 执行及输出回读 |

`dv/run_npu.sh` 默认直接实例化 `apb_tiny_npu` 并使用测试台的 DMA 模型。设置 `TN_STREAM=1` 时，编译目标改为 `tb_tn_stream`，经 [prepare_sdram.py](../fpga/prepare_sdram.py) 准备流式 SDRAM 控制器。两种方式均包含 C++ 检查器。[配置与 ABI](npu_config_zh.md)给出各宏对应的能力范围。

## 2. 基础回归

从 WSL/Linux 仓库根目录执行，使用 Icarus Verilog、Verilator、C++ 编译器及 Python 3。`run_tn_mac.sh` 可通过 `GOWIN_PRIM` 指定 GW2A 原语仿真文件。缺少该文件时仅跳过原语测试。

```bash
bash dv/run_tn_mac.sh
bash dv/run_npu.sh
bash dv/run_sdram.sh
```

基础 NPU 回归自动生成 15 份合成指令表，并选择四个默认 `.cmd` 文件执行，包括 96×96 的融合、显式与独立裁剪方案，以及一份 128×128、1000 类融合分类图。通过标准是检查器报告 `PASS` 且脚本退出码为 0。输出的 `clocks`、`R`、`W` 分别是仿真 NPU 周期、执行期间 DMA 读字数与写字数。

可以独立启动裁剪测试。

```bash
mkdir -p work
iverilog -g2012 -DTN_P2_POST_CLIP -s tb_tn_clip -o work/tnclip.vvp \
  rtl/npu/tn_post.sv rtl/npu/tn_quant.sv dv/tb_tn_clip.sv
vvp work/tnclip.vvp
```

## 3. P1、P2 与完整配置回归

公开模型的对照脚本使用 Python 环境中的 NumPy、LiteRT、Ethos-U Vela 等依赖。模型准备与版本固定信息见 [使用指南](npu_usage_zh.md) 和 [models.json](../sdk/app/u55_models/tools/models.json)。

在生成测试向量后，可按下列方式直接调用 RTL 回归。仿真环境变量必须显式开启所需功能。`TN_P2=full_pipe` 与 `TN_P1=full` 均需设置才能对应 FPGA `-P2 full_pipe` 的功能集合。

```bash
export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1
export TN_PACKED=1 TN_P1=full TN_P2=full_pipe
bash dv/run_npu.sh work/p1/p2_softmax/*.cmd \
  work/p1/p2_reuse/dense_cancel_ci512_relu6.cmd
```

以上命令使用现有 `work/p1` 向量。若尚未准备该目录，先使用 `evaluation/npu/u55/p2.sh reuse` 和 `evaluation/npu/u55/p2.sh full_pipe` 在相应模型环境中生成、运行及比对测试。P1 的入口为 `bash evaluation/npu/u55/p1.sh <stage>`，支持 `pool`、`dw5`、`lut`、`mul`、`full`、`unary`、`mbv3`、`lite0`。

完整流水回归复用已经生成且比对过的 `full`、`p2_reuse`、`p2_softmax`、`p2_lite0_softmax`、`mbv3`、`mbv2` 参考用例。准备好这些集合后执行：

```bash
python evaluation/npu/u55/p2_pipe_replay.py
export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1
export TN_PACKED=1 TN_DUMP_TENSORS=1 TN_P1=full TN_P2=full_pipe
bash dv/run_npu.sh work/p1/p2_pipe_sim/*/*.cmd
python evaluation/npu/u55/p2_pipe_replay.py --compare
```

比较脚本验证描述符字节、参考输出、DMA 读写计数一致性，并生成 `evaluation/npu/reports/npu_p2_full_pipe_rtl.csv`。`TN_DUMP_TENSORS=1` 使测试台保存指令中间张量用于后续比较。模型向量与 LiteRT 的偏差、板级输出与 C 整数参考的一致性是不同的比较对象。

## 4. 本次文档核对期间的复跑结果

| 测试 | 本次结果 |
| --- | --- |
| `dv/run_tn_mac.sh` | 16 路和 32 路，每种均通过行为与 Gowin 原语仿真，各 96 个求和检查 |
| `dv/run_npu.sh` | 时钟桥 200 次事务通过；mailbox 测试通过；默认四组分类图通过 |
| `dv/run_sdram.sh` | 普通与流式 SDRAM 的仲裁、掩码、译码、刷新检查通过；四组 DMA stride 和四组 MAC 探针检查通过 |
| `tb_tn_clip` | 全部 16,777,216 组 INT8 输入、上下界组合的裁剪等价性检查通过 |
| full_pipe 九个定向 `.cmd` | 时钟桥、mailbox、P1/P2 非法描述符、融合 PW+SiLU、SiLU 定向检查，以及八个 Softmax 和一个跨段宽卷积测试均通过 |
| full_pipe 完整流水回归 + `p2_pipe_replay.py --compare` | 当前 RTL 42 组 `.cmd` 全部通过，再与参考记录校验通过，共 16,395,496 字节中间及最终张量，结果写入 [流水仿真明细](../evaluation/npu/reports/npu_p2_full_pipe_rtl.csv) |
| 使用指南的 C 示例和自定义检测图 | RISC-V GCC `-Wall -Wextra -Werror` 语法检查通过，自定义 YOLO 示例生成 99 条描述符 |
| 报告生成器 | 算子表生成、U55 交互报告生成、三步优化报告生成和 P2 流水对照输出均在新路径执行成功 |
| `fpga-build.ps1 -P2 full_pipe -CheckOnly` | 已有位流的 32 个 PADD9、32 个 MULT9X9、55 个 SDRAM 信号、21 个板级引脚及 Setup/Hold 检查通过 |
| P2 已保存的板测数据复核 | `p2_report.py` 的 `collect` 和 `routed` 校验通过，144 条原始回读、参考输出、CRC、计数、位流及板测 CSV 一致 |

本次 full_pipe 九个定向用例结果如下，使用已有打包向量与当前 RTL。周期是该次流式仿真计数，执行顺序可影响 SDRAM 刷新所处的位置。完整流水回归的周期另见 CSV。

| 用例 | 核对输出字节数 | 周期 | DMA 读字数 | DMA 写字数 |
| --- | ---: | ---: | ---: | ---: |
| Softmax classes1000 | 1000 | 25221 | 1006 | 250 |
| Softmax classes1280 | 1280 | 25257 | 1216 | 320 |
| Softmax equal | 12 | 2448 | 265 | 3 |
| Softmax single | 4 | 2239 | 259 | 1 |
| Softmax softmax | 12 | 2438 | 265 | 3 |
| Softmax tail17 | 20 | 2616 | 271 | 5 |
| Softmax tail257 | 260 | 7046 | 451 | 65 |
| Softmax tail3 | 4 | 2277 | 259 | 1 |
| DENSE3 Cin512 跨段抵消 + ReLU6 | 36 | 54820 | 20108 | 9 |

## 5. FPGA 时序与保存的板测证据

在仓库根目录的 PowerShell 中可重新构建与检查配置。`-CheckOnly` 使用已有综合布局布线产物。

```powershell
.\sdk\fpga-build.ps1 -P2 full_pipe
.\sdk\fpga-build.ps1 -P2 full_pipe -CheckOnly
```

本工作区现存 `fpga/p2_full_pipe/impl/pnr/tangnano20k_p2_full_pipe.fs` 的 SHA-256 为 `c44d18ac89e721f7a7c1451638a57a3e0d8a71d558bb60393192a5bcdd7807cc`，已与 CSV 资源表及 UART 日志的位流标识核对一致。该位流记录中的整个 SoC 资源和最差时序如下。

| 资源或指标 | 保存结果 |
| --- | ---: |
| Logic | 17,053 / 20,736 |
| Register | 6,706 / 15,915 |
| CLS | 9,522 / 10,368 |
| BSRAM | 44 / 46 |
| DSP | 20 / 24 |
| 54 MHz 域 Fmax（静态时序估计） | 59.735 MHz |
| 最差 Setup | +1.778 ns |
| 最差 Hold | +0.219 ns |

资源数据来自 [npu_p2_fpga.csv](../evaluation/npu/reports/npu_p2_fpga.csv)。Gowin 的 PR1014 普通布线时钟警告仍由检查脚本报告。实际 NPU 时钟为 54 MHz。Fmax 是静态时序计算结果。

此前同一 SHA-256 位流的 [UART 原始记录](../evaluation/npu/reports/npu_p2_full_pipe_p2_final_uart.txt) 与 [板测 CSV](../evaluation/npu/reports/npu_p2_board.csv) 包含 `p2_full_pipe` 的 72 组用例、每组两轮，共 144 条回读记录，核对输出共 1,382,744 字节。20 个固定 U55 对照规格的细节保存在 [npu_p2_probes.csv](../evaluation/npu/reports/npu_p2_probes.csv)。这些数据使用固定测试形状与量化参数，各组 LiteRT 对照的最大偏差为 1 LSB。它们反映已记录的测试范围。

本次核对检查了已有位流的哈希和静态报告，并复跑了上节所列软件及 RTL 验证，尚未重新布局布线或重新执行实体板测试。

## 6. 板级复现与计数解释

模型和参考计划准备好后，`p2_final.py` 将已验证的十组套件合成一份板测计划，再由 `yolo-board.ps1` 执行。PowerShell 的端口按实际板卡设置。

```bash
python evaluation/npu/u55/p2_final.py
```

```powershell
.\sdk\yolo-board.ps1 -P2 full_pipe -Suite p2_final -Repeat 2 -Port COM27
```

该命令临时配置 FPGA 并覆盖 SDRAM 测试区，生成 `work/p1/p2_final/board-p2_full_pipe/uart.log`，其中记录位流 SHA-256、传输 CRC、`rc/status/index`、NPU 和 CPU 计数及输出回读校验。报告程序 [p2_report.py](../evaluation/npu/u55/p2_report.py) 读取现有各阶段日志、参考 CSV 和布局布线产物，验证后输出到 `evaluation/npu/reports`。

计算时间时，NPU 计数以寄存器 0x30 返回的 54,000,000 Hz 换算，CPU tick 以 27,000,000 Hz 换算。普通指令执行的 NPU ticks 包含取指、检查、计算和 DMA 等待。tile 路径的 NPU report 汇总多次提交，CPU 时间还包含 halo 搬运与拼接。UART 传输、主机预处理和检测后处理的耗时需要单独从相应步骤测量。

板级成功条件为测试程序返回 `rc=0`、完成状态 `status=2`，计划中的回读字节与参考数据匹配，传输 CRC 有效。运行多个网络时应逐组检查这些记录及所用位流 SHA-256。

## 7. 输出位置与历史评估

当前设计手册位于 `docs/`。报告生成器统一将长期保存的 CSV、文本和 HTML 评估结果写到 [evaluation/npu/reports](../evaluation/npu/reports/README.md)。仿真中间文件与生成向量位于 `work/`，SDK 固件及下载日志位于 `sdk/out/`，Gowin 布局布线产物位于 `fpga/<variant>/impl/`。

新增 CPU/NPU 混合计划的独立 C Runtime 回归、CPU kernel 边界测试、混合 RTL 逐张量对比和 Ibex SDK 链接结果见 [混合执行验证](npu_hybrid_zh.md)。

五个固定公开量化模型本次 Vela U55 编译、原始 LiteRT 比较、TinyNPU 逐张量 C/RTL 验证及 44 次实体 FPGA 推理记录见 [公开 U55 模型验证](npu_u55_models_zh.md)。

评估数据记录了各阶段不同配置与固定输入下的结果。核对其适用范围时需要同时读取对应变体、测试形状、量化参数和比较对象。支持某项有限规格及其数值参考用例，不代表所有相同名称算子、任意模型或外部命令流均能直接执行。
