# TinyNPU CPU/NPU 混合图分区与执行 Runtime

[模型编译工具链](npu_toolchain_zh.md) · [硬件配置与 ABI](npu_config_zh.md) · [SDK 使用指南](npu_usage_zh.md)

工具链 0.2.0 的混合执行首版工作在 `P2 full_pipe` 配置，CPU 为 Ibex RV32IMC 27 MHz，NPU/SDRAM 为 54 MHz。CPU 定点算子和 NPU 计算使用同一片 8 MiB SDRAM、同一种 INT8 NHWC4 存储格式。编译时决定算子执行设备及张量地址，运行时按依赖顺序执行计划。

## 1. 端到端架构

```mermaid
flowchart TD
    A[PyTorch / ONNX FP32] --> B[静态图优化与PTQ校准]
    B --> C[逐节点NPU lowering及能力校验]
    C -->|符合硬件约束| N[NPU描述符]
    C -->|不符合且CPU内核已注册| P[CPU描述符]
    C -->|均不可执行| E[编译错误及节点原因]
    N --> D[联合张量存活与SDRAM布局]
    P --> D
    D --> G[相邻NPU描述符合并为段]
    G --> H[TNHY执行计划]
    H --> R[Ibex混合Runtime]
    R -->|NPU段| T[tn_submit / tn_wait]
    R -->|CPU算子| K[INT8 CPU kernel]
    T --> M[(共享SDRAM张量)]
    K --> M
```

在工具链 `compile` 命令中加入 `--hybrid`，启用 CPU fallback。普通编译继续生成现有纯 NPU 描述符格式，遇到未映射操作会返回错误。在混合模式，编译器优先尝试 NPU lowering；仅当 NPU 不可执行并存在经过校验的 CPU 实现时，才生成 CPU stage。所选设备与 NPU 拒绝原因记录在 `schedule.csv` 和 `execution_plan.json`。

代码入口：[lower.py](../tools/tinynpu/lower.py)、[backend.py](../tools/tinynpu/backend.py)、[pipeline.py](../tools/tinynpu/pipeline.py)。

## 2. CPU 算子注册范围

| CPU opcode | 内核 | 可用的静态规格 |
| ---: | --- | --- |
| 1 | Resize linear | NCHW 同通道空间双线性插值，支持 half_pixel、align_corners、asymmetric、pytorch_half_pixel |
| 2 | Resize nearest | NCHW 同通道最近邻插值，支持同上的坐标模式及 floor、ceil、两种 nearest tie 规则 |
| 3 | Pad constant | NCHW 空间常量填充，四边 pad 由描述符字节字段表示，填充值应属于原量化域 |
| 4 | Sub | 两个等形 INT8 张量分别按各自的零点、乘数及位移转换到输出量化域，再相减并饱和 |
| 5 | Transpose | 静态 NCHW 四维排列，batch 轴固定，按目标 ONNX 形状重新组织 NHWC4 物理字节 |
| 6 | MaxPool | 静态二维 kernel、stride、padding，可使用 NPU 局部池化不支持的矩形步长或较大 kernel |
| 7 | AvgPool | 同 MaxPool 的静态窗口，支持包含或排除填充值的均值 |
| 8 | IM2COL | 静态二维 kernel/stride、空间补边，逐窗口展开为 `[ky,kx,ic]` 顺序的向量，`Cout=Kh*Kw*Cin` |

坐标和窗口语义须能由静态尺寸及描述符准确表达。Resize 参数须为恒定 sizes 或数值精确等于输出/输入尺寸比的二进制浮点 scales；非精确比例建议通过 ONNX 的静态 sizes 表达。池化 dilation 与 ceil_mode 等不在首版注册范围内。CPU 算子允许非 4 对齐的真实通道数，物理字节仍补到 4 的倍数。CPU 产出的张量如需继续输入 NPU，仍须满足下一条 NPU 指令的形状、通道对齐及量化约束。

除 SUB 外，以上内核保留输入的量化域。Bilinear resize 对中心化整数执行精确有理坐标的加权及舍入。SUB 使用两路经检查的 31 位乘数与 0–31 位右移；AVGPOOL 对原始 INT8 采样值求平均，需包含补边时将其填为输入零点。每个 CPU 输出像素的无效尾部通道填入输出零点。

当前 ONNX 通用 `compile --hybrid` 的 fallback 注册范围为前七个 CPU 内核。IM2COL 是用于静态 TFLite 图变换的额外内部 stage，当前由 [KWS 转换脚本](../sdk/app/u55_models/tools/kws_board.py) 生成。该 stage 从 NHWC4 输入逐个提取真实通道，忽略每个输入像素的无效尾字节，补边写 `zx`，只对整个输出向量进行 OC4 尾部补齐。未注册的 ONNX 算子或不符合注册条件的规格继续返回编译错误。扩大 coverage 时须同时增加 CPU lowering、内核、后端和 Runtime 校验及对应回归。

## 3. 图分区与 SDRAM 生命周期

编译器以同一份量化张量元数据和拓扑顺序生成 CPU、NPU 两类步骤。跨设备数据依赖使用同一 SSA 张量名。NPU contiguous 序列组成一个 NPU stage，每个 CPU 算子为一个 CPU stage。输出给下一设备的张量由统一 allocator 保持到最后一次使用完成才回收。

地址约束仍为 A/B/C 三个主槽、10 个扩展槽、第一及可选第二参数区。若使用第二参数区，所有 CPU 和 NPU 步骤的 C 槽容量都为前 128 KiB。输入位于 A，输出张量保持到全模型结束。每个阶段只读取已有输入并写向独立输出槽，由于共享 SDRAM，无额外的 NPU→CPU→NPU 特征图复制步骤。

## 4. TNHY-v1 执行计划格式

完整计划从 CPU 地址 `TN_LIST=0x30750000` 开始加载，最大为 64 KiB，结束地址不超过 `0x30760000`。计划中所有字段使用 little-endian，记录按 64 字节对齐。

```text
TN_LIST  + 0                      64 B TNHY header
         + 64                     stage[0]，64 B
         + ...                    stage[stage_count-1]
         + desc_offset            NPU descriptor[0]，64 B
         + ...                    NPU descriptor[npu_count-1]
         + total_bytes            计划结束（不含）
```

`tn_hybrid_header` 为 16 个 32 位字。

| 字偏移 | 字段 | 含义 |
| ---: | --- | --- |
| 0 | magic | `0x59484e54`，字节串 `TNHY` |
| 1 | version | `1` |
| 2 | stage_count | CPU stage 与 NPU segment 的总数，非零 |
| 3 | npu_count | 所有 NPU 描述符的总数，可为零（CPU-only 计划） |
| 4 | desc_offset | `64*(1+stage_count)` |
| 5 | total_bytes | `desc_offset+64*npu_count`，不超过 65536 |
| 6 | flags | bit0 表示使用第二常量区，因此 C 槽只允许前 128 KiB |
| 7–15 | reserved | 全为 0 |

阶段记录沿用 [tn_op_desc](../sdk/include/tiny_npu_ops.h) 的 64 字节物理结构。`cmd=0` 表示 NPU 段，此时 `x` 为第一条 NPU 描述符索引，`rhs` 为段内描述符数量，余字段零。Runtime 对段执行 `tn_submit(TN_LIST+desc_offset+64*first,count)`。各段 NPU 索引必须按顺序连续覆盖全部 NPU descriptor。

`cmd=1..8` 表示 CPU stage，其 `x/rhs/y`、H/W/C、零点和扩展字段由下列规则决定。opcode 8 使用已扩展的 SDK runtime，既有 opcode 0–7 的记录语义保持一致。

| 操作 | D9 | D11 | D12–D15 |
| --- | --- | --- | --- |
| Resize linear | 全零 | — | D12 坐标模式 0–3；其余零 |
| Resize nearest | 全零 | — | D12 坐标模式 0–3；D13 nearest 模式 0=floor、1=ceil、2=round_prefer_floor、3=round_prefer_ceil；D14/D15零 |
| Pad constant | T/B/L/R | `clip_min` 为填充 INT8 值 | 全零 |
| Sub | 全零 | — | 两路乘数和右移 |
| Transpose | 全零 | — | D12 四个低至高字节为 NCHW 排列轴，首字节为0；其他零 |
| MaxPool / AvgPool | T/B/L/R | — | D12=`Kw|(Kh<<8)`；D13=`Sw|(Sh<<8)`；D14=0；AVGPOOL D15 取0/1（是否计入补边），MAXPOOL D15=0 |
| IM2COL | T/B/L/R | — | D12=`Kw|(Kh<<8)`，D13=`Sw|(Sh<<8)`，D14=D15=0；kernel、stride 为 1..255；输出高宽按 floor window geometry 计算 |

CPU Resize 坐标模式 0=half_pixel、1=align_corners、2=asymmetric、3=pytorch_half_pixel。CPU stage D4/D5 权重参数地址为零。

源码协议 [tiny_npu_hybrid.h](../sdk/include/tiny_npu_hybrid.h)，编译 [backend.py](../tools/tinynpu/backend.py)。普通 NPU 控制寄存器及原 `tn_op_desc` ABI 保持原版本。

## 5. 编译与验证命令

在 WSL 的仓库根目录执行。

```bash
python -m tools.tinynpu compile model.onnx \
  --hybrid --calibration calibration.npy --validation validation.npy \
  --target p2_full_pipe --out work/p1/my_hybrid_model

python -m tools.tinynpu verify work/p1/my_hybrid_model
```

| 部署文件 | 用途 |
| --- | --- |
| `model.hybrid` | TNHY header、CPU/NPU stages 及所有 NPU descriptors |
| `model.params`, `model.params2` | NPU 常量与量化参数 |
| `execution_plan.json` | 可读的分段顺序与 NPU 段 descriptor index/count、CPU fallback 原因 |
| `schedule.csv` | 每个逻辑算子的设备、stage 索引、物理地址、量化域与输出长度 |
| `instruction_quantization.json` | CPU/NPU 相应量化字段和 NPU 的每通道定点参数 |
| `manifest.json` | `format=hybrid_v1`、`stage_count`、`npu_count`、`cpu_count`、输入输出和文件哈希 |
| `sample_XXXX.hybrid*`、`.reference.tensors`、`.gold` | 混合计划的输入、参数和整数参考输出，供验证与下载 |
| `plan.json` | 当前板级 UART 测试脚本的兼容清单；受测试固件输入装载窗口限制 |

主机 C 参考使用真实 SDK portable runtime，其中 NPU segment callback 执行原有 C 整数 reference，CPU stage 调用实际 CPU kernel。RTL 仿真使用相同的 portable runtime，将 NPU callback 改为 Verilator RTL，CPU kernel 直接在模拟 SDRAM 内存中执行。每条 NPU 指令和每个 CPU stage 的输出都进入逐张量 trace，使用保存的 C 参考进行完整比较。仿真的 NPU 周期真实来自 RTL 计数器；主机执行 CPU kernel 的时间不代表 27 MHz Ibex 的周期。

CPU-only 计划仍可通过同一编译与验证流程，NPU 指令计数、周期和时钟频率字段为0。

## 6. Ibex Runtime 与板级执行

公共入口定义见 [tiny_npu_hybrid.h](../sdk/include/tiny_npu_hybrid.h)。

```c
#include "tiny_npu_hybrid.h"

tn_hybrid_report report;
int rc = tn_hybrid_run(270000000u, &report);
```

应用先按 manifest 与具体计划加载 SDRAM 参数、输入及 `TN_LIST` 的 hybrid blob。`tn_hybrid_run` 使用 CPU 计时器刻度作为整个计划的预算，执行前确认设备空闲。`tn_hybrid_validate` 校验 plan header、段覆盖、记录大小和 CPU/NPU 访问地址。CPU 与 NPU 段之间使用内存 fence 保证顺序；NPU 完成后才启动依赖其输出的 CPU kernel。计时从计划预检通过后开始，CPU kernel ticks 只累积各 CPU 内核的运行时间，总 CPU ticks 包含段调度与 NPU 等待。

返回结构包含已完成的 stage 数、最后尝试 stage 索引、已执行 NPU 指令数、CPU stage 数、CPU kernel ticks、总 CPU ticks 及所有 NPU 段的累积计数。超时或任何段出错会停止后续调度。CPU kernel 的超时在 stage 边界检查，NPU 超时不会撤回已经提交的 DMA，调用方必须等待 NPU 空闲后再覆盖相关内存。

portable 实现 [tiny_npu_hybrid.c](../sdk/bsp/tiny_npu_hybrid.c) 与目标包装 [tiny_npu_hybrid_driver.c](../sdk/bsp/tiny_npu_hybrid_driver.c) 已纳入 SDK 构建入口，同时保持纯 NPU API `tn_submit`、`tn_wait` 可用。

已有模型板测脚本增加 hybrid case 分支。生成 `plan.json` 后在 PowerShell 根目录运行。

```powershell
.\sdk\fpga-build.ps1 -P2 full_pipe
.\sdk\yolo-board.ps1 -P2 full_pipe -Suite my_hybrid_model -Port COM27 -Repeat 2
```

`yolo-board.ps1` 编译当前 `yolotest.frame`，加载计划至 `TN_LIST`，通过新 `H` 命令传送计划总字节数并执行 Runtime。固件依次返回 14 个小端 32 位值：`rc, stages_completed, stage_index, npu_commands, cpu_stages, npu_status, cycles, fetch, exec, reads, writes, hz, cpu_kernel_ticks, cpu_ticks`。主机核对 NPU 计数与段数、最后阶段索引及所有输出字节，分别记录 NPU 周期和包括 CPU kernel 的 CPU 定时器刻度。

板级命令临时配置 FPGA 并覆盖 SDRAM 测试区。应用 SRAM 为 28 KiB，现有 CPU 内核使用共享 SDRAM 直接读写张量和少量栈空间。每个 CPU fallback 的真实耗时需通过板测计数评估。

## 7. 开发验证与下一步

首版验收入口。

```bash
bash dv/run_hybrid_runtime.sh
python -m tools.tinynpu.hybrid_selftest --out work/p1/hybrid_test --rtl
python -m tools.tinynpu.hybrid_selftest --cpu-only --out work/p1/hybrid_cpu_test --rtl
```

混合模式测试覆盖 NPU→CPU→NPU、多个连续 CPU kernels、张量分支与多输出保活，CPU-only 测试覆盖非 OC4 的真实通道数。两个模型在纯 NPU 模式拒绝不支持的节点。未注册的 Sin 算子在混合模式中也会明确拒绝。独立 [Runtime C 回归](../dv/tb_tn_hybrid.c) 覆盖计划损坏、CPU 算子边界、第二常量区地址限制、NPU 失败或超时停止后续 stage、计数聚合和 CPU tail 通道。

### 本次开发验证结果

| 模式 | 阶段/指令 | 验证结果 |
| --- | --- | --- |
| CPU/NPU 交替混合图 | 10 stages、5 条 NPU 指令、7 个 CPU 算子 | 3 个验证样本，逐中间张量各核对 2,168 B，全部通过；最终输出最大绝对误差约 0.006484 |
| CPU-only 3 通道图 | 5 CPU stages、0 NPU 指令 | 3 个样本，各核对 1,080 B，全部通过；最终输出最大绝对误差约 0.008194 |
| Hybrid 格式纯 NPU 图 | 1 NPU segment、7 条 NPU 指令、0 CPU stage | 1 个样本核对 852 B，全部通过，NPU 计数 9,724 cycles |
| 原纯 NPU 格式 | 7 条 NPU 指令 | 3 个样本，各核对 852 B，与原流程一致 |
| Runtime C 回归 | 计划校验、CPU kernel、故障及超时、阶段计数 | 主机 C 运行通过，ASan/UBSan 检查通过 |
| Ibex SDK 编译 | `yolotest.frame`、`nputest.frame`、`sram.frame` | RISC-V 交叉编译和链接全部通过，Hybrid 板测固件 `.elf` 的 text 15,576 B、data 16 B、bss 5,188 B，满足 28 KiB SRAM 链接约束 |

该混合图覆盖通用 ONNX 注册的 7 个 CPU 内核，与 RTL 回调的 NPU 阶段联合执行。3 个样本的 NPU 周期分别为 6,115、6,120、6,120，每个样本 NPU DMA 读 478 字、写 132 字。在该 RTL 仿真中，CPU 内核运行于主机模拟 SDRAM 内存空间。IM2COL 的专项测试见下文 KWS 验证。

### 实体 FPGA 板测（2026-12-29）

使用 COM27、Gowin GW2AR-18C 及现有 `p2_full_pipe` 位流，以 JTAG 临时配置 SRAM 并通过 UART 下载当前 `yolotest.frame`。检查位流的引脚、DSP 实例及 Setup/Hold 均通过。板测所用位流 SHA-256 为 `c44d18ac89e721f7a7c1451638a57a3e0d8a71d558bb60393192a5bcdd7807cc`，固件 frame SHA-256 为 `fe2a5766e1e14f29a3f24e7ed1848aa5c483ffe825d7144c3ca08e9defb84394`。

全部 24 次实际推理均 `rc=0`，校验 3,756 字节最终输出与 C 整数参考完全一致。上传包 CRC、输出 CRC、阶段数、NPU 计数及 FreeRTOS 心跳均通过复核。

| 测试模式 | 实测次数 | 执行结构 | NPU 平均周期 | NPU 时间（ms） | CPU kernel 时间（ms） | Runtime 总时间（ms） | 输出校验 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 混合 CPU/NPU | 9 | 10 stages，5 NPU、7 CPU | 6,112.67 | 0.113198 | 10.671370 | 11.234630 | 9×12 B PASS |
| CPU-only | 9 | 5 CPU stages | 0 | 0 | 4.398597 | 4.590984 | 9×400 B PASS |
| TNHY 纯 NPU 计划 | 3 | 1 NPU segment，7 条指令 | 9,711 | 0.179833 | 0 | 0.242605 | 3×8 B PASS |
| 原纯 NPU 指令列表 | 3 | 7 条指令 | 9,720 | 0.180000 | 0 | 0.188444 | 3×8 B PASS |

前两组各有 3 个输入，每个输入执行 3 次。后两组使用完全相同的 NPU 描述符、输入和权重，各执行 3 次，最终输出相同。混合图的 Runtime 总耗时在 11.227–11.243 ms 之间，CPU kernel 占平均总执行时间约 94.99%；NPU、CPU kernel 及其他调度/等待时间分别约为 0.113、10.671、0.450 ms。CPU-only 图还验证了 3 通道 NHWC4 尾部和多个输出的真实 SDRAM 交接。

Runtime 时间使用 27 MHz CPU timer，NPU 时间使用 54 MHz 计数器；UART 传输与 TNHY 计划预检位于表中 Runtime 计时范围之外。纯指令列表的时间来自原 `R` 命令，从提交至等待完成；TNHY 计划使用 `H` 命令，额外包含分段调度。本次使用已有位流，未重新进行综合布局布线。

完整证据见 [逐次板测 CSV](../evaluation/npu/reports/npu_hybrid_fpga_board.csv)、[耗时汇总 CSV](../evaluation/npu/reports/npu_hybrid_fpga_summary.csv) 以及 UART 原始记录（[混合](../evaluation/npu/reports/npu_hybrid_fpga_mixed_uart.txt)、[CPU-only](../evaluation/npu/reports/npu_hybrid_fpga_cpu_only_uart.txt)、[TNHY 纯 NPU](../evaluation/npu/reports/npu_hybrid_fpga_hybrid_npu_only_uart.txt)、[原纯 NPU](../evaluation/npu/reports/npu_hybrid_fpga_pure_npu_uart.txt)）。

### MLCommons Tiny KWS 的 CPU IM2COL 验证（2026-12-29）

公开 `kws_ref_model.tflite` 的原始训练后 INT8 权重来自固定提交的 MLCommons Tiny 仓库。模型首层输入为 `49×10×1`、零点 83，卷积核 `10×4`、步长 2、四边补 4/5/1/1，输出 `25×5×64`。对应每个窗口的 40 个真实输入码按原 kernel 顺序展开为 `25×5×40`，随后使用 PW 计算原始 dot product，量化参数与原模型一致。后续 DW3、PW、GAP、FC 和 Softmax 均使用既有 NPU 操作，共 12 条 NPU 描述符。

输入采用 EEMBC EnergyRunner 的 [kws01 公共 MFCC 数据](https://github.com/eembc/energyrunner/tree/cf7c2f2634608a7c0ea7458ab7cb3379f2863424/datasets/kws01) 前五个 Stop/Left/Right/Up/On 样本，逐文件校验 Git blob SHA-1，类别标签对照 MLCommons 固定版本的 [y_labels.csv](https://github.com/mlcommons/tiny/blob/4addd0fa08d216e20637637874e084895f289da4/benchmark/evaluation/datasets/kws01/y_labels.csv)。该测试范围为五个真实 MFCC，未进行完整 1000 样本准确率测试、音频 MFCC 提取或正式 MLPerf 测量。

| 执行路径 | 上传输入 | 计划及 SDRAM 地址 | C/RTL 逐张量核对 |
| --- | --- | --- | --- |
| 主机展开、板上纯 NPU（R） | 5000 B 展开张量 `25×5×40` 到 A | 768 B 指令表至 TN_LIST，最终输出 A 处 12 B | 每例 72,088 B，5/5 PASS |
| 板上 CPU IM2COL + NPU（H） | 490 B 原始特征按 NHWC4 布局填充为 1960 B 到 A | 960 B TNHY 计划至 TN_LIST，CPU 展开输出 B 处 5000 B，NPU 段终输出 B 处 12 B | 每例 77,088 B，5/5 PASS |

A=`0x30390000`、B=`0x304D0000`、TN_LIST=`0x30750000`，两种路径的相同权重与参数共 30,096 B，存放于 `0x30000000`。CPU 展开通过独立 Python 坐标枚举逐字节校验，两个路径随后 72,088 B NPU 中间与最终结果逐字节相同。所有样本的最终类别与 LiteRT 及公开标签一致；Softmax 最终最大差异为 1 LSB。

从仓库根目录、已配置 LiteRT/Vela 的 WSL 环境执行 [SDK 五模型应用](../sdk/app/u55_models/README.md) 的 KWS 分组。主机工具默认获取并校验上述五个固定输入，独立的 `tools/kws_board.py --synthetic` 可运行合成压力用例。

```bash
bash sdk/app/u55_models/run.sh fetch
bash sdk/app/u55_models/run.sh prepare --group kws
bash sdk/app/u55_models/run.sh rtl --group kws
```

主机参考程序先生成 `plan.json` 与 `.gold`，RTL 步骤额外核对中间张量及计数。每例两种路径的 RTL NPU 周期均相同（442,746–442,810），读字数 26,799、写字数 18,022。[纯 NPU RTL 明细](../evaluation/npu/reports/npu_u55_kws_rtl.csv) · [混合 RTL 明细](../evaluation/npu/reports/npu_u55_kws_hybrid_rtl.csv)

在 PowerShell 仓库根目录执行，板测脚本会编译包含 IM2COL opcode 的当前 SDK，位流仍使用同一个 `p2_full_pipe`。

```powershell
.\sdk\app\u55_models\board.ps1 -Suite kws-host -Repeat 2 -Port COM27 -RunTag u55-sdk-app
.\sdk\app\u55_models\board.ps1 -Suite kws-hybrid -Repeat 2 -Port COM27 -RunTag u55-sdk-app
```

实体 FPGA 两种路径各 10 次均通过 12 B 输出校验。包含 IM2COL 的固件 text 15,840 B、data 16 B、bss 5,188 B。

| 路径 | NPU 平均时间 | CPU IM2COL 平均时间 | 提交/Runtime 平均总时间 |
| --- | ---: | ---: | ---: |
| 主机展开、板上纯 NPU | 8.199707 ms | 主机预处理未计入 | 8.207893 ms |
| 板上 CPU IM2COL + NPU | 8.199824 ms | 8.954519 ms | 17.255552 ms |

两种计时均从特征数据已装载 SDRAM 开始，UART 上传及上游 MFCC 提取时间位于上述计时范围之外。板上 CPU 内核时间使用 27 MHz CPU timer，NPU 计数使用 54 MHz，混合路径总时间还包括分段调度。完整 [R 路径 UART 记录](../evaluation/npu/reports/npu_u55_public_kws_uart.txt) · [H 路径 UART 记录](../evaluation/npu/reports/npu_u55_public_kws_hybrid_uart.txt)。

下一阶段优先扩展实际模型需要的 CPU 算子（通用逐元素广播、输出后处理等），在 Ibex 上测量 CPU kernel 的带宽和周期，选择可等价折叠为现有 NPU 指令的子图。在现有正确静态分区基础上优化数据布局、融合级数、CPU 核心循环、分块和分段代价，减少 CPU 路由对端到端延迟的影响。
