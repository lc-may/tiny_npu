# TinyNPU 使用手册

[文档总览](npu_index_zh.md) · [RTL 设计](npu_design_zh.md) · [ISA](npu_isa_zh.md) · [配置与 ABI](npu_config_zh.md) · [模型工具链](npu_toolchain_zh.md) · [验证与板测](npu_verification_zh.md)

**所有 TinyNPU 用例共用一套 32 MAC 硬件。** `-Npu` 构建支持 TinyNPU v1 的 SoC。编译器选择指令组合和数据布局，与手写描述符使用同一份位流。切换模型时只需更换 SDRAM 中的命令、常量和输入。

从仓库根目录运行以下命令。第一次上板可直接执行第 2、3 节。使用自有模型时先在 WSL 中执行第 5、6 节，再用 PowerShell 执行第 7 节。`COM27` 是示例串口，请按实际板卡替换。上板命令会临时配置 FPGA、覆盖应用 SRAM 和 SDRAM 测试区，均不写 Flash。

## 1. 开发环境与目录

| 环境 | 工具与用途 |
| --- | --- |
| Windows PowerShell | 执行 FPGA 综合、JTAG 临时配置、UART 下载与板级验收脚本 |
| WSL `Ubuntu2204` | 执行 `bash`、GNU Make、Python、宿主 GCC/G++、RISC-V 交叉 GCC 和 binutils |
| Gowin 教育版 | `sdk/fpga-build.ps1` 和板级脚本固定从仓库父目录的 `Gowin_V1.9.11.03_Education_x64` 查找 `IDE/bin/gw_sh.exe` 与 `Programmer/bin/programmer_cli.exe` |
| RTL 运行环境 | `iverilog`、`vvp`、`verilator`，`dv/run_npu.sh` 优先加载 `$HOME/fpga-tools/oss-cad-suite/environment`（若存在） |
| Python 模型评估环境 | 基础算子生成使用 Python 3，LiteRT/Vela 流程使用 Python 3.12，依赖版本以 `sdk/app/u55_models/tools/requirements.txt` 为准 |

`sdk/build.cmd` 固定通过 `wsl.exe -d Ubuntu2204` 调用 `sdk/build.sh`。后者把 `$HOME/fpga-tools/rv-gcc10/usr/bin` 加入 PATH，并执行 Make，默认交叉工具前缀为 `riscv64-unknown-elf-`。SDK 编译选项包含 `-march=rv32imc -mabi=ilp32`。如在其他 Linux 环境运行，可从 `sdk/` 直接执行 `make`，按实际安装位置配置 PATH 或 `CROSS`。

非 NPU 构建的 SDRAM 控制器和 FPGA PLL 由 [prepare_sdram.py](../../../fpga/prepare_sdram.py) 从固定版本的 Sipeed NESTang 源码生成。脚本先尝试仓库父目录的 `examples`（也可用环境变量 `SIPEED_EXAMPLES` 指定），找不到所需文件时下载固定提交，并校验 Git blob SHA-1。生成物位于 `work/sipeed/`，构建时自动准备。NPU 直接使用仓库中的 [BL4 控制器](../../../rtl/memory/tn_sdram_bl4.sv)。

| 工程位置 | 用途 |
| --- | --- |
| [rtl/npu/v1/](../../../rtl/npu/v1/) | NPU RTL |
| [rtl/fpga/](../../../rtl/fpga/) | SoC 外设选择及 FPGA 顶层 |
| [sdk/include/tiny_npu_ops.h](../../../sdk/include/tiny_npu_ops.h) | ABI、地址、算子编号、描述符和量化记录结构 |
| [sdk/include/tiny_npu.h](../../../sdk/include/tiny_npu.h) | SDK 驱动接口 |
| [sdk/bsp/tiny_npu.c](../../../sdk/bsp/tiny_npu.c)、[tiny_npu_tile.c](../../../sdk/bsp/tiny_npu_tile.c) | 提交/轮询及 CPU 辅助空间分块 |
| [sdk/tests/npu.c](../../../sdk/tests/npu.c)、[board_app.c](../../../sdk/app/u55_models/board_app.c) | 板级 NPU 自测及模型传输应用固件 |
| [dv/run_npu.sh](../../../dv/run_npu.sh)、[tb_npu.cpp](../../../dv/tb_npu.cpp) | RTL 仿真入口及 C++ 驱动 |
| [tools/tinynpu/v1/](../../../tools/tinynpu/v1/) | ONNX 编译器、部署包生成、C 模型和 RTL 差分验证 |
| [evaluation/npu/](../../../evaluation/npu/) | 指令生成、C 参考运算、模型转换和评估 |
| [evaluation/npu/reports/](../../../evaluation/npu/reports/) | 评估脚本的报告输出及历史验证数据 |
| `work/`、`sdk/out/`、`fpga/<variant>/` | 模型数据、仿真日志、固件和 FPGA 构建产物 |

## 2. 构建 FPGA 位流

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\fpga-build.ps1 -Npu -CheckOnly
```

[构建脚本](../../../sdk/fpga-build.ps1)准备 Boot ROM，经 [build_npu.tcl](../../../fpga/build_npu.tcl) 调用 Gowin 综合和布局布线。`-Npu` 同时启用 XIP 和 8 MiB SDRAM。CPU、UART、CPU 定时器使用 27 MHz，NPU 和 SDRAM 使用 54 MHz。无参数的 XIP 工程和 `-Sdram` 工程不含 `TN_BASE=0x40005000` 处的 NPU 外设。

- 位流位于 `fpga/npu/impl/pnr/tangnano20k_npu.fs`，日志位于 `fpga/npu/build.log`。资源、引脚和时序报告位于 `fpga/npu/impl/` 下。
- `-CheckOnly` 检查现有文件的 ROM 初始化、DSP 映射、资源、引脚、时钟与 setup/hold 报告。修改 RTL、约束或 Boot ROM 后应重新构建，再核对本次生成的位流。

## 3. SDK 自测与应用下载

关闭占用串口和 JTAG 的程序，连接目标板。内置自测不需要下载模型或安装 ONNX 依赖。

```powershell
.\sdk\download.ps1 -LoadFpga -NpuTest -Port COM27
```

[download.ps1](../../../sdk/download.ps1) 为 `-NpuTest` 自动选择 NPU 位流并启用 `-Test`。脚本构建 `sdk/out/nputest.frame`、核验构建产物和单器件 JTAG 链，用 Gowin Programmer 操作 17 临时配置 GW2AR-18C，然后以 115200、8N1 通过 UART 将固件下载到片上 SRAM。自测需要 `-LoadFpga`，监听时间至少 180 秒。

验收包括 `NPU PASS`、`QPARAM PASS 4x8`、`PW PASS bytes=110592`、两次 54 条与一次 99 条指令的节点检查、三次 1000 字节输出检查。三次 `FULL54` 的 NPU 与提交至完成耗时均应小于 1000 ms，二者差值不超过 1 ms。最后核对 FreeRTOS 启动、字符 Z 回显和至少两次心跳。该阈值只适用于内置测试。位流 SHA-256 与串口输出保存在 `sdk/out/nputest-uart.txt`。

在 `sdk/app/*.c` 中开发应用时，执行以下命令编译并下载自己的代码。

```powershell
.\sdk\build.cmd out/sram.frame
.\sdk\download.ps1 -LoadFpga -Npu -Port COM27
```

如果位流已加载且只改了应用，按住 S2，按下并松开 S1，再松开 S2 进入 BOOT。此时可执行 `.\sdk\download.ps1 -Port COM27`。只有自带的 FreeRTOS 示例需要加 `-Test` 来检查特定字符串。

## 4. 在自己的 C/FreeRTOS 应用调用 NPU

SDK 编译默认包含 `sdk/app/*.c`，应用的 SRAM 可用空间为 28 KiB。NPU 张量与参数使用外部 SDRAM，调用方通过内存地址填写描述符。SDK 提供以下接口。

| 接口 | 行为 |
| --- | --- |
| `tn_submit(list_addr, count)` | 检查列表基址、对齐和范围、硬件 ABI 标识及忙状态，将表基址和数量写入 CSR，再敲门铃 |
| `tn_poll(report)` | 查询状态。忙时返回 `TN_PENDING`，此时不更新 report。空闲时进行内存栅栏、读取状态和计数寄存器，并根据状态返回结果 |
| `tn_wait(timeout_clocks, report)` | 轮询直到完成、失败或 CPU 定时器达到指定刻度数。超时时仍读取当时的计数快照 |
| `tn_conv3_tiled(full,tile_h,tile_w,timeout_clocks,report)` | CPU 自动拆分 3×3 卷积输出空间、打包 halo、提交每块到 NPU、裁剪并拼接输出 |

`tn_rc` 返回值为 `TN_OK=0`、`TN_PENDING=1`、`TN_BUSY=-1`、`TN_INVALID=-2`、`TN_FAILED=-3`、`TN_TIMEOUT=-4`、`TN_VERSION=-5`。`report` 可以传 NULL。`TN_VERSION` 对应 ID 寄存器与 `0x544e0101` 不一致。该 ID 标识 ABI 版本。核对硬件构建请使用位流哈希。

### 4.1 最小指令链示例

以下示例与 [tb_npu.cpp 的 check_mailbox()](../../../dv/tb_npu.cpp) 使用相同的两个 `TN_RELU6` 描述符、数据和预期输出，可放入应用中，在板级初始化且 SDRAM 已可访问后调用。两条指令在一次 `tn_submit` 中连续执行。函数假定调用方独占 NPU 和三个张量槽。

```c
#include "tiny_npu.h"

int npu_example(tn_report *report) {
    if (tn_poll(NULL) == TN_PENDING)
        return TN_BUSY;

    volatile int8_t *x = (volatile int8_t *)TN_A;
    volatile const int8_t *y = (volatile const int8_t *)TN_C;
    volatile tn_op_desc *list = (volatile tn_op_desc *)TN_LIST;
    const int8_t input[4] = {-128, -1, 20, 127};
    const int8_t expected[4] = {-3, -1, 20, 21};

    tn_op_desc d = {0};
    d.cmd = TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_RELU6;
    d.hin = d.win = d.hout = d.wout = 1;
    d.cin = d.cout = 4;
    d.x = TN_A;
    d.y = TN_B;
    d.clip_min = -3;
    d.clip_max = 100;
    list[0] = d;

    d.x = TN_B;
    d.y = TN_C;
    d.clip_min = -4;
    d.clip_max = 21;
    list[1] = d;
    for (unsigned i = 0; i < 4; ++i)
        x[i] = input[i];

    int rc = tn_submit(TN_LIST, 2);
    if (rc != TN_OK)
        return rc;
    rc = tn_wait(27000000u, report);
    if (rc != TN_OK)
        return rc;
    for (unsigned i = 0; i < 4; ++i) {
        if (y[i] != expected[i])
            return TN_FAILED;
    }
    return TN_OK;
}
```

应用可用 `board.h` 中的 `uart_puts` 打印结果。编译和下载见第 3 节。

### 4.2 缓冲区管理和执行结果

- 通常使用 HWC 的 INT8 张量，按 4 字节对齐。RGB `TN_CONV3` 输入每像素占 4 字节（RGBx），卷积/FC 权重按 OC4 打包，每输出通道对应一条 12 字节 `tn_qparam` 记录。描述符每条 64 字节并以 64 字节边界放置。
- 先准备 SDRAM 中的输入、参数、描述符和所有依赖，然后提交指令表。跨指令张量的存活时间、量化参数相容性与分支槽复用由应用或模型生成器负责。
- 硬件指令区为 `[TN_LIST, TN_YOLO_SCRATCH)`，即 `[0x30750000, 0x30760000)`。从区首提交时最多 1024 条。`tn_submit` 在提交前检查该范围，越界返回 `TN_INVALID`。[P7 C 模型](npu_c_model_zh.md)的 `tn_model_run` 与硬件对越界指令表均报告 `status=0x104`。
- 建议单一 FreeRTOS 任务管理 NPU。多任务共用时由外部调度或互斥保护整个缓冲准备、提交和完成过程，避免一个任务覆盖另一个任务的命令和张量。
- `tn_wait` 的超时按 CPU 定时器 27 MHz 计数，例如 `27000000u` 对应 1 秒。超时返回不会停止 DMA，须确认 NPU 空闲才能再使用或修改该任务占据的存储区域。
- `tn_report.status` 是原始状态，`index` 是当前或最后完成/出错的零基指令序号。正常完成时 `status=2`、`index=count-1` 且 `clocks=fetch_clocks+exec_clocks+count`。`read_words` 和 `write_words` 统计 NPU 数据 DMA 的 32 位字数，描述符取指另有 `fetch_clocks`。
- 报告 `clock_hz` 是 NPU 时钟频率寄存器读值，驱动对零值回退为 27000000。耗时计算为 `report.clocks / (double)report.clock_hz` 秒。外部预处理、模型上传、后处理、CPU 分块拷贝等均需要另行计时。

### 4.3 参数化窗口与通道视图

- 在 `TN_DENSE3` 或 `TN_DW` 描述符中先填 `cmd`、`hin/win/cin` 及上、下、左、右补边。调用 `tn_window_config(&d, kh, kw, sy, sx, dy, dx)`，成功时会设置 `TN_F_WINDOW`、步长、窗口字段及 `hout/wout`，失败返回 −1 并保留原描述符。仍需填写 `cout`、地址、量化记录与其他字段。
- `TN_EW` 将二元运算和右输入的 H/W/C 广播掩码编码在 `top` 字节。广播维度长度为 1，通道广播的每个像素仍占 4 字节，只读其中最低字节。
- `TN_F_VIEW` 的 X/Y 携带通道字节偏移。用 `tn_tensor_base(&d, d.y)` 取得父槽起点，按 `lhs_shift` 指定的输出父通道数计算像素步距。多条指令写入同一父槽的不同通道时，保留整槽直到所有消费者完成。操作码及与残差的互斥规则见 [ISA](npu_isa_zh.md)。

### 4.4 空间分块 API

`tn_conv3_tiled` 支持 `TN_CONV3`、`TN_DW` 与 `TN_DENSE3` 的 stride 1/2、对称填充及合法 SAME_UPPER。该 API 的 halo、权重长度和拼接算法固定为 3×3，请勿传入带 `TN_F_WINDOW` 或 `TN_F_VIEW` 的描述符。该接口拒绝 residual ADD 及非零 `rhs`，检查输入/输出通道、形状、边界、内存区间重叠与单块容量。

`tile_h/tile_w` 表示单块输出尺寸。CPU 拷贝输入块与 halo 到 TN_A，以 `zx` 填充图像外区域，NPU 将局部结果写入 TN_B，再由 CPU 裁剪有效中心输出并拷贝至全图输出地址。权重及量化参数常驻 SDRAM。局部输入 `hin/win` 分别为 `stride * tile_h + 2` 和 `stride * tile_w + 2`（最后一块使用实际剩余尺寸），必须分别不超过 224，而且局部输入/输出分别不超过 A/B 的 0x140000 字节槽容量。完整输入、输出及参数区间须合法、互不重叠，且避开 A、B 使用区间与 TN_LIST 的首条描述符。

成功时 `report.index` 为最后的零基分块序号，周期与字数为各块 NPU 计数之和。`timeout_clocks` 用于每块的等待过程，整个 CPU 分块函数需要使用调用方计时器另外测量耗时。参考板级 `T` 命令处理与 [p2_layers.py](../../../evaluation/npu/u55/p2_layers.py) 的分块仿真、拼接实现。

## 5. 在 WSL 中验证 RTL

```bash
bash dv/run_tn_mac.sh
bash dv/run_npu.sh
TN_STREAM=1 bash dv/run_npu.sh
bash dv/run_tn_model.sh --rtl
```

[run_npu.sh](../../../dv/run_npu.sh) 先运行 Icarus 邮箱桥检查，再由 Verilator 执行 32 MAC NPU。无参数时运行合成分类图，传入路径时可一次回放多个程序。编译日志位于 `work/npu-compile.log`。更多定向测试与整网命令见 [验证说明](npu_verification_zh.md)。

| 运行变量 | 用途 |
| --- | --- |
| `TN_STREAM=1` | 以真实 BL4 SDRAM 控制器和引脚模型运行，默认使用可变停顿 DMA 模型 |
| `TN_PACKED=1` | 读取配套的 `.cmd.params`、`.cmd.rgbx` 与按需提供的 `.cmd.params2`、`.cmd.rhs`，与 P7 C 模型逐张量核对 |
| `TN_DUMP_TENSORS=1` | 保存各条指令的输出快照至 `.cmd.tensors`，含补齐字节，视图按父张量跟踪 |
| `TN_DUMP_SDRAM=0` | 跳过每个用例的 8 MiB `.cmd.sdram` 镜像，需解码或核对最终输出时保留默认值 |
| `TN_HYBRID=1` | 读取 `.hybrid` 和配套输入，用主机 C 内核执行 CPU 段，RTL 执行 NPU 段 |

纯 NPU 模型的 `.cmd.stats` 包含 `count total_bytes clocks reads writes`。读写计数以 32 位字为单位。视图只写部分通道，跟踪张量长度可能大于写回的字节数。

## 6. 准备模型和输入

### 6.1 自有 ONNX 或 PyTorch 模型

在已安装 [编译器依赖](../../../tools/tinynpu/v1/requirements.txt) 的 WSL 环境中，准备静态 FP32 ONNX、与训练预处理一致的校准集及验证集。下面使用新的输出目录 `work/p1/my_model`。

```bash
python -m tools.tinynpu inspect model.onnx
python -m tools.tinynpu compile model.onnx \
    --calibration calibration.npy --validation validation.npy --out work/p1/my_model
python -m tools.tinynpu verify work/p1/my_model
```

核对 `accuracy.json` 的量化误差和 `rtl_verification.json` 的逐张量结果。部署自有输入时读取 `manifest.json` 的 `input.layout`。若存在 `mono2x2`，必须使用与首层权重配套的 2×2 打包方式。详见 [模型工具链](npu_toolchain_zh.md)。默认生成纯 NPU 包。需要 CPU 算子时，在 `compile` 命令中加 `--hybrid`，详见[混合计划](npu_hybrid_zh.md)。

### 6.2 固定模型和检测图

| 场景 | WSL 命令及产物 |
| --- | --- |
| 固定的五个公开 TFLite 模型 | 按 [SDK 五模型应用](../../../sdk/app/u55_models/README.md) 安装 LiteRT/Vela 依赖，执行 `bash sdk/app/u55_models/run.sh all-host`。该流程使用固定模型转换器 |
| 公开模型 P7 优化前后对比 | 按 [完整回归](npu_verification_zh.md) 准备输入与参考，运行 `bash dv/run_p7.sh --models` |
| 合成 MobileNetV2 | [program.py](../../../evaluation/npu/operators/program.py) 生成 `work/npu_ops/vectors/` 下的 explicit、clip、fused 列表 |
| 合成自定义检测拓扑 | `bash dv/run_yolo.sh` 生成并运行 v5/v8/v11 检测图，主机负责解码和 NMS |
| 行人检测 ped035 | `bash evaluation/npu/yolo/run_ped.sh` 校验 Penn-Fudan 输入，使用 [已打包权重](../../../evaluation/npu/yolo/ped035/) 和标量参考，输出到 `work/ped/`。需 NumPy、Pillow、PyTorch、宿主 C 编译器 |

单独生成合成检测图时可以固定分辨率、通道系数、类别和 SiLU 融合方式。

```bash
python3 evaluation/npu/yolo/compile_yolo.py --versions 5 --size 96 \
    --alpha .35 --classes 80 --fused3 --fuse-silu --pin-input --out work/custom
TN_STREAM=1 bash dv/run_npu.sh work/custom/v5_96_a0.35_c80_f3_pin_silu.cmd
python3 evaluation/npu/yolo/decode.py work/custom/v5_96_a0.35_c80_f3_pin_silu.cmd
```

[生成器](../../../evaluation/npu/yolo/compile_yolo.py) 的 `--fused3` 选 DENSE3，`--fuse-silu` 将激活放入可融合的生产者，`--pin-input` 保留 TN_A 输入槽。已有匹配拓扑的 INT8 权重时，用 [pack_weights.py](../../../evaluation/npu/yolo/pack_weights.py) 把各节点的 `<name>.i8`、`<name>.q` 和 RGBx 输入转换为打包文件，再加 `TN_PACKED=1` 回放。

## 7. 在 FPGA 上执行模型

### 7.1 选择测试计划

从仓库根目录在 PowerShell 运行。以下三条为独立示例，分别要求已有第 6.1 节的模型包、已生成的 ped035 计划或完整的 P7 套件。

```powershell
.\sdk\yolo-board.ps1 -Npu -Port COM27 -Suite my_model -Repeat 2
.\sdk\yolo-board.ps1 -Npu -Port COM27
.\sdk\yolo-board.ps1 -Npu -Port COM27 -Suite p7_kws -Repeat 3
```

[yolo-board.ps1](../../../sdk/yolo-board.ps1) 检查位流，编译 `out/yolotest.frame`，经 JTAG 配置 FPGA 并用 UART 加载 [推理服务](../../../sdk/app/u55_models/board_app.c)。`-Firmware u55_models` 选择五模型应用固件。`-Suite <name>` 读取 `work/p1/<name>/plan.json`，不指定套件或分类清单时使用 `work/ped/plan.json`。目录中的 `p1` 是测试数据路径。`-Classifier` 从 `work/step05/<classifier>.json` 选择已生成的分类清单。`-Repeat` 取 1–100，`-RunTag` 区分日志目录。`-ProfileOps` 用于检测图逐条提交，需要 `-RunTag`，不能与 `-Suite` 或 `-Classifier` 同用。

### 7.2 UART 测试协议

测试固件在 SDK 初始化后输出 `YOLO1`，串口初始为 115200、8N1。主机发送 `F` 时，固件将 UART 分频寄存器置 53，等待后使用 500000 波特率通信。`-Slow` 时发送 `S` 并保持原波特率。固件返回 `Y` 后进入命令循环。`get32/put32` 使用小端 32 位整数，地址字段使用相对 `SDRAM_BASE` 的字节偏移。

| 命令 | 主机发送 | 固件响应 |
| --- | --- | --- |
| `W` | offset、length，等待 A 后发送 length 字节 | A 与写后 CRC-32。写入仅限固件中允许的参数、输入、指定中间槽和命令区范围 |
| `C` | offset、length | 该 SDRAM 范围的 CRC-32 |
| `D` | offset、length | 原始字节及 CRC-32 |
| `R` | 指令条数（1..1024） | rc、status、index、cycles、fetch、exec、reads、writes、hz、cpu_ticks，共 10 个 32 位值 |
| `T` | 输出块高度、宽度 | 以 TN_LIST 处的完整 3×3 描述符调用 `tn_conv3_tiled`，响应布局与 `R` 相同 |
| `H` | TNHY 计划总字节数 | 执行 TN_LIST 中的混合计划，依次返回 rc、已完成 stage 数、stage index、NPU 指令数、CPU stage 数、NPU status、cycles、fetch、exec、reads、writes、hz、CPU kernel ticks、CPU total ticks，共 14 个 32 位值 |
| `P` | 指令条数（1..1024） | 每条指令分别提交，依次返回 index、cycles、fetch、exec、reads、writes，每条 6 个 32 位值 |
| `Q` | 无 | 恢复 115200 波特率，退出测试进入 FreeRTOS |

`W/C/D` 的 offset、length 必须为 4 字节对齐、length 非零且 SDRAM 范围合法。固件将写入进一步限制在 [board_app.c](../../../sdk/app/u55_models/board_app.c) 的条件范围内。主机按清单记录的文件、offset、length、crc 逐项上传，收到完整但 CRC 不符的 W 包后可重发，每包最多尝试三次。

板级脚本验证 `R/T` 返回 `rc=0`、`status=2`、`index+1=count`、`hz=54000000`、`cycles=fetch+exec+count`，再通过 `D` 每次最多读取 2048 字节，将所有输出拼合并逐字节比对 `<case>.gold`。日志、结果 JSON、原始输出分别为 `work/ped/board-npu/uart.log`、`<case>-<mode>.json`、`<case>-<mode>.raw`，分类和 `-RunTag` 会改变输出目录后缀，套件的输出则位于对应的 `work/p1/<suite>/board-npu/`。日志记录位流 SHA-256 和重复次数。脚本最后要求 `Q` 后 `FreeRTOS` 与 `tick` 输出。

`H` 命令按混合计划核对完成阶段、CPU/NPU 数量、NPU 累计计数与输出字节。CPU-only 计划的 `npu_status`、`hz` 和 NPU 周期、DMA 计数均为 0。实际板测数据见 [CPU/NPU 混合执行验证](npu_hybrid_zh.md)。

## 8. 结果验证和常见问题

| 表现 | 从当前实现定位 |
| --- | --- |
| 构建找不到 `gw_sh.exe` 或交叉编译器 | 检查脚本固定的 Gowin 路径、WSL 发行版和 `sdk/build.sh` 中的 PATH |
| FPGA 检查出现缺少 ROM、DSP 数量、引脚或时序错误 | 阅读当前构建的 `build.log`、综合资源 XML 与 `*_tr_content.html`，确认选择了正确的位流与当前源码 |
| 下载阶段收不到 BOOT 或 A/K | 确认串口正确且未被占用、JTAG 链正确、进入 BOOT 状态，检查串口加载帧与 CRC |
| 访问 NPU 报错或 `TN_VERSION` | 确认所加载位流启用了 NPU，并核对 ABI ID |
| `TN_FAILED` | 读取 status 的错误码与 index，核对当前描述符、几何形状、对齐、地址、融合标志及量化限制 |
| `TN_TIMEOUT` | 确认设备是否仍忙，保留当前指令表、输入、输出、参数缓冲，再查计数器和错误状态 |
| 仿真提示缺少 `.cmd.params`、`.cmd.rgbx` 或 `.cmd.rhs` | 核对 `TN_PACKED`、对应的生成/准备脚本和文件名称、大小。不同模式生成的文件需配套 |
| 板级 `CRC mismatch` 或输出字节不一致 | 检查对应 `plan.json`、上传文件、参考 `.gold` 和位流哈希，参考实际 `uart.log` |

验证变更时应从当前 RTL 重新构建、重新生成输入或指令，再运行对应的 RTL 和板级用例。实际资源占用、时序裕量、DMA 流量、模型耗时和模型误差都以新生成的综合报告、仿真统计及实际 UART 日志为准。
