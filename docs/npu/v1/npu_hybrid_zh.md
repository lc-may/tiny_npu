# TinyNPU CPU/NPU 混合图分区与执行 Runtime

[模型编译工具链](npu_toolchain_zh.md) · [硬件配置与 ABI](npu_config_zh.md) · [SDK 使用指南](npu_usage_zh.md)

**混合图与纯 NPU 图共用 `-Npu` 位流。** `compile --hybrid` 生成 TNHY-v1 计划，由 Ibex 调度 CPU 内核和 NPU 指令段。两种模型包都使用 `target=tinynpu_v1`。

混合计划中的 NPU 段需通过 [SDK 的 `valid_npu` 校验](../../../sdk/bsp/tiny_npu_hybrid.c)。当前只允许操作码 1–21，`TN_F_WINDOW` 和 `TN_F_VIEW` 必须为零，输出像素数至多 65,535。模型需要使用 EW、显式卷积窗口或通道视图时，优先尝试纯 NPU 编译。

Ibex RV32IMC 运行于 27 MHz，NPU/SDRAM 运行于 54 MHz。CPU 定点算子和 NPU 共享 8 MiB SDRAM，张量采用 INT8 NHWC4 格式。编译时决定每个算子的执行设备及数据地址，运行时按依赖顺序执行。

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

混合模式下，[编译器](../../../tools/tinynpu/v1/lower.py) 优先尝试生成混合计划允许的 NPU 描述符。仅当节点不满足这些约束，且有已注册的 [CPU 实现](../../../tools/tinynpu/v1/cpu_fallback.py) 时，才生成 CPU 阶段。设备选择与回退原因记录在 `schedule.csv` 和 `execution_plan.json`。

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

坐标和窗口语义须能由静态尺寸及描述符准确表达。Resize 参数须为恒定 sizes 或数值精确等于输出/输入尺寸比的二进制浮点 scales。非精确比例建议通过 ONNX 的静态 sizes 表达。池化 dilation 与 ceil_mode 等不在注册范围内。CPU 算子允许非 4 对齐的真实通道数，物理字节仍补到 4 的倍数。CPU 产出的张量如需继续输入 NPU，仍须满足下一条 NPU 指令的形状、通道对齐及量化约束。

除 SUB 外，以上内核保留输入的量化域。Bilinear resize 对中心化整数执行精确有理坐标的加权及舍入。SUB 使用两路经检查的 31 位乘数与 0–31 位右移。AVGPOOL 对原始 INT8 采样值求平均，需包含补边时将其填为输入零点。每个 CPU 输出像素的无效尾部通道填入输出零点。

当前 ONNX 通用 `compile --hybrid` 的 fallback 注册范围为前七个 CPU 内核。IM2COL 是用于静态 TFLite 图变换的额外内部 stage，当前由 [KWS 转换脚本](../../../sdk/app/u55_models/tools/kws_board.py) 生成。该 stage 从 NHWC4 输入逐个提取真实通道，忽略每个输入像素的无效尾字节，补边写 `zx`，只对整个输出向量进行 OC4 尾部补齐。未注册的 ONNX 算子或不符合注册条件的规格继续返回编译错误。扩展算子时须同时增加 CPU lowering、内核、后端和 Runtime 校验及对应回归。

## 3. 图分区与 SDRAM 生命周期

编译器以同一份量化张量元数据和拓扑顺序生成 CPU、NPU 两类步骤。跨设备数据依赖使用同一 SSA 张量名。相邻的 NPU 指令组成一个 NPU stage，每个 CPU 算子为一个 CPU stage。输出给下一设备的张量由统一 allocator 保持到最后一次使用完成才回收。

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

阶段记录沿用 [tn_op_desc](../../../sdk/include/tiny_npu_ops.h) 的 64 字节物理结构。`cmd=0` 表示 NPU 段，此时 `x` 为第一条 NPU 描述符索引，`rhs` 为段内描述符数量，余字段零。Runtime 对段执行 `tn_submit(TN_LIST+desc_offset+64*first,count)`。各段 NPU 索引必须按顺序连续覆盖全部 NPU descriptor。

`cmd=1..8` 表示 CPU stage，其 `x/rhs/y`、H/W/C、零点和扩展字段由下列规则决定。opcode 8 使用已扩展的 SDK runtime，既有 opcode 0–7 的记录语义保持一致。

| 操作 | D9 | D11 | D12–D15 |
| --- | --- | --- | --- |
| Resize linear | 全零 | — | D12 坐标模式 0–3，其他字段为零 |
| Resize nearest | 全零 | — | D12 坐标模式 0–3，D13 nearest 模式 0=floor、1=ceil、2=round_prefer_floor、3=round_prefer_ceil，D14/D15 为零 |
| Pad constant | T/B/L/R | `clip_min` 为填充 INT8 值 | 全零 |
| Sub | 全零 | — | 两路乘数和右移 |
| Transpose | 全零 | — | D12 四个低至高字节为 NCHW 排列轴，首字节为 0，其他字为零 |
| MaxPool / AvgPool | T/B/L/R | — | D12=`Kw\|(Kh<<8)`，D13=`Sw\|(Sh<<8)`，D14=0，AVGPOOL D15 取0/1（是否计入补边），MAXPOOL D15=0 |
| IM2COL | T/B/L/R | — | D12=`Kw\|(Kh<<8)`，D13=`Sw\|(Sh<<8)`，D14=D15=0。核长和步长均为 1–255，输出高宽向下取整 |

CPU Resize 坐标模式 0=half_pixel、1=align_corners、2=asymmetric、3=pytorch_half_pixel。CPU stage D4/D5 权重参数地址为零。

计划格式见 [tiny_npu_hybrid.h](../../../sdk/include/tiny_npu_hybrid.h)，编码实现见 [encoding.py](../../../tools/tinynpu/v1/encoding.py)。NPU 段复用普通的控制寄存器和 `tn_op_desc` 布局。

## 5. 编译与验证命令

在 WSL 的仓库根目录执行。

```bash
python -m tools.tinynpu compile model.onnx \
  --hybrid --calibration calibration.npy --validation validation.npy \
  --out work/p1/my_hybrid_model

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
| `plan.json` | 板测 UART 清单，受测试固件输入装载窗口限制 |

主机 C 参考和 RTL 仿真共享 SDK 运行时及 CPU 定点内核。前者由 C 整数模型执行 NPU 段，后者由 Verilator 驱动 RTL 执行 NPU 段。验证程序逐一比较每条 NPU 指令和每个 CPU 阶段的输出。仿真中的 NPU 周期来自 RTL 计数器，CPU 内核在主机上执行，Ibex 耗时需上板另测。

CPU-only 计划仍可通过同一编译与验证流程，NPU 指令计数、周期和时钟频率字段为 0。

## 6. Ibex Runtime 与板级执行

公共入口定义见 [tiny_npu_hybrid.h](../../../sdk/include/tiny_npu_hybrid.h)。

```c
#include "tiny_npu_hybrid.h"

int run_loaded_plan(tn_hybrid_report *report) {
    return tn_hybrid_run(270000000u, report);
}
```

应用先按 manifest 与具体计划加载 SDRAM 参数、输入及 `TN_LIST` 的 hybrid blob。`tn_hybrid_run` 使用 CPU 计时器刻度作为整个计划的预算，执行前确认设备空闲。`tn_hybrid_validate` 校验 plan header、段覆盖、记录大小和 CPU/NPU 访问地址。CPU 与 NPU 段之间使用内存屏障，在 NPU 完成后才启动依赖其输出的 CPU 内核。计时从计划预检通过后开始，CPU kernel ticks 只累积各 CPU 内核的运行时间，总 CPU ticks 包含段调度与 NPU 等待。

返回结构包含已完成的 stage 数、最后尝试 stage 索引、已执行 NPU 指令数、CPU stage 数、CPU kernel ticks、总 CPU ticks 及所有 NPU 段的累积计数。超时或任何段出错会停止后续调度。CPU kernel 的超时在 stage 边界检查，NPU 超时不会撤回已经提交的 DMA，调用方必须等待 NPU 空闲后再覆盖相关内存。

portable 实现 [tiny_npu_hybrid.c](../../../sdk/bsp/tiny_npu_hybrid.c) 与目标包装 [tiny_npu_hybrid_driver.c](../../../sdk/bsp/tiny_npu_hybrid_driver.c) 已纳入 SDK 构建入口，同时保持纯 NPU API `tn_submit`、`tn_wait` 可用。

生成 `plan.json` 后，在仓库根目录打开 PowerShell 并替换实际串口。

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\yolo-board.ps1 -Npu -Suite my_hybrid_model -Port COM27 -Repeat 2
```

`yolo-board.ps1` 编译当前 `yolotest.frame`，加载计划至 `TN_LIST`，通过 `H` 命令传送计划总字节数并执行 Runtime。固件按 [UART 协议](npu_usage_zh.md) 依次返回 14 个小端 32 位值。主机核对 NPU 计数与段数、最后阶段索引及所有输出字节，分别记录 NPU 周期和包括 CPU kernel 的 CPU 定时器刻度。

板级命令临时配置 FPGA 并覆盖 SDRAM 测试区。应用 SRAM 为 28 KiB，现有 CPU 内核使用共享 SDRAM 直接读写张量和少量栈空间。每个 CPU fallback 的真实耗时需通过板测计数评估。

## 7. 验证混合调度与 CPU 内核

从仓库根目录执行以下回归。后两条使用 [ONNX 编译环境](npu_toolchain_zh.md)，输出目录应为新路径。

```bash
bash dv/run_hybrid_runtime.sh
python -m tools.tinynpu.hybrid_selftest --out work/p1/hybrid_test --rtl
python -m tools.tinynpu.hybrid_selftest --cpu-only --out work/p1/hybrid_cpu_test --rtl
```

混合模式测试覆盖 NPU→CPU→NPU、多个连续 CPU kernels、张量分支与多输出保活，CPU-only 测试覆盖非 OC4 的真实通道数。两个模型在纯 NPU 模式拒绝不支持的节点。未注册的 Sin 算子在混合模式中也会明确拒绝。独立 [Runtime C 回归](../../../dv/tb_tn_hybrid.c) 覆盖计划损坏、CPU 算子边界、第二常量区地址限制、NPU 失败或超时停止后续 stage、计数聚合和 CPU tail 通道。

## 8. 关键词识别的三种映射

MLCommons Tiny KWS 的输入是 49×10×1 的量化 MFCC。首层为 10×4、步长 2 的卷积。可用同一模型比较三种输入表示。

| 路径 | 上传张量 | 首层处理 |
| --- | --- | --- |
| SDK `kws-host` | 25×5×40，5000 B | 主机先展开窗口，NPU 运行 PW |
| SDK `kws-hybrid` | 49×10×4，1960 B | Ibex 执行 IM2COL，NPU 运行 PW |
| `p7_kws` 优化程序 | 25×6×4，600 B | 2×2 子块打包到四个通道，NPU 运行 5×2、步长 1 的参数化卷积 |

前两条路径使用相同的 NPU 权重。混合路径把 CPU 输出写入 B 槽，后续 NPU 段直接读取。第三条路径需要匹配的新权重布局和指令。它的输入打包发生在提交前，测量端到端耗时时应单独加入打包耗时。

在 WSL 中按 [五模型应用](../../../sdk/app/u55_models/README.md) 配置独立的 LiteRT/Vela 环境，准备五个固定 MFCC 样本及参考输出。

```bash
bash sdk/app/u55_models/run.sh fetch
bash sdk/app/u55_models/run.sh prepare --group kws
bash sdk/app/u55_models/run.sh rtl --group kws
```

在 PowerShell 中使用第 6 节构建的位流，分别运行两组板测。

```powershell
.\sdk\app\u55_models\board.ps1 -Suite kws-host -Repeat 2 -Port COM27 -RunTag kws-test
.\sdk\app\u55_models\board.ps1 -Suite kws-hybrid -Repeat 2 -Port COM27 -RunTag kws-test
```

第三条路径的程序准备和测量方法见 [P7 模型验证](npu_verification_zh.md)。对比 `R` 和 `H` 时，应区分 NPU 时钟周期、CPU 内核时间和提交或混合调度总耗时。UART 上传和从音频提取 MFCC 均需另外计时。

历史记录保存在 [混合计划板测明细](../../../evaluation/npu/reports/npu_hybrid_fpga_board.csv)、[混合计划汇总](../../../evaluation/npu/reports/npu_hybrid_fpga_summary.csv)、[主机展开日志](../../../evaluation/npu/reports/npu_u55_public_kws_uart.txt) 和 [Ibex 展开日志](../../../evaluation/npu/reports/npu_u55_public_kws_hybrid_uart.txt)。这些记录使用当时的位流。核对当前实现时请使用新构建的哈希、运行日志和回读文件。
