# TinyNPU 使用与验证手册

本手册对应当前工程的 SDK、FPGA 构建脚本、RTL 仿真及模型评估程序。寄存器与描述符字段见 [配置手册](npu_config_zh.md)，硬件结构及算子实现见 [设计说明](npu_design_zh.md)，当前源码的验证情况见 [验证说明](npu_verification_zh.md)。以下命令以仓库根目录为基准，分别标明 PowerShell 和 WSL 环境。运行板级测试前需连接 Tang Nano 20K，并将命令中的 `COM27` 替换为实际板载串口。

使用 `-P2 p1` 时，PLL 仍由准备脚本生成，SDRAM 控制器使用仓库内的 [tn_sdram_bl4.sv](../rtl/memory/tn_sdram_bl4.sv)。完整的构建、47 组对照和临时上板流程见 [P1 访存优化](npu_p1_memory_zh.md)。

使用 `-P2 p2` 可加速无补边、步长 2 的 AVGPOOL 2×2、MAXPOOL 3×3，并启用 `TN_BILINEAR2`。见 [P2 配置与板测](npu_p2_window_zh.md)。`-P2 p3` 继承上述功能，并加速 LUT、GAP、CLIP、CONCAT 和 UP2，见 [P3 使用与验证](npu_p3_stream_zh.md)。以普通 3×3 卷积为主的模型可选 [`-P2 p4`](npu_p4_dense_zh.md)，保留 GAP、UP2 加速，LUT、CLIP 和 CONCAT 走通用路径。

## 1. 开发环境与目录

| 环境 | 工具与用途 |
| --- | --- |
| Windows PowerShell | 执行 FPGA 综合、JTAG 临时配置、UART 下载与板级验收脚本 |
| WSL `Ubuntu2204` | 执行 `bash`、GNU Make、Python、宿主 GCC/G++、RISC-V 交叉 GCC 和 binutils |
| Gowin 教育版 | `sdk/fpga-build.ps1` 和板级脚本固定从仓库父目录的 `Gowin_V1.9.11.03_Education_x64` 查找 `IDE/bin/gw_sh.exe` 与 `Programmer/bin/programmer_cli.exe` |
| RTL 运行环境 | `iverilog`、`vvp`、`verilator`，`dv/run_npu.sh` 优先加载 `$HOME/fpga-tools/oss-cad-suite/environment`（若存在） |
| Python 模型评估环境 | 基础算子生成使用 Python 3，LiteRT/Vela 流程使用 Python 3.12，依赖版本以 `sdk/app/u55_models/tools/requirements.txt` 为准 |

`sdk/build.cmd` 固定通过 `wsl.exe -d Ubuntu2204` 调用 `sdk/build.sh`。后者把 `$HOME/fpga-tools/rv-gcc10/usr/bin` 加入 PATH，并执行 Make，默认交叉工具前缀为 `riscv64-unknown-elf-`。SDK 编译选项包含 `-march=rv32imc -mabi=ilp32`。如在其他 Linux 环境运行，可从 `sdk/` 直接执行 `make`，按实际安装位置配置 PATH 或 `CROSS`。

SDRAM 与 PLL 源码由 [prepare_sdram.py](../fpga/prepare_sdram.py) 从固定版本的 Sipeed NESTang 源码生成。脚本先尝试仓库父目录的 `examples`（也可用环境变量 `SIPEED_EXAMPLES` 指定），找不到所需文件时下载固定提交，并校验 Git blob SHA-1。生成物位于 `work/sipeed/`，NPU FPGA 构建时会自动准备这些文件。

| 工程位置 | 用途 |
| --- | --- |
| [rtl/npu/](../rtl/npu/) | NPU RTL |
| [rtl/fpga/](../rtl/fpga/) | 不同构建档位的宏配置及 FPGA 顶层 |
| [sdk/include/tiny_npu_ops.h](../sdk/include/tiny_npu_ops.h) | ABI、地址、算子编号、描述符和量化记录结构 |
| [sdk/include/tiny_npu.h](../sdk/include/tiny_npu.h) | SDK 驱动接口 |
| [sdk/bsp/tiny_npu.c](../sdk/bsp/tiny_npu.c)、[tiny_npu_tile.c](../sdk/bsp/tiny_npu_tile.c) | 提交/轮询及 CPU 辅助空间分块 |
| [sdk/tests/npu.c](../sdk/tests/npu.c)、[board_app.c](../sdk/app/u55_models/board_app.c) | 板级 NPU 自测及模型传输应用固件 |
| [dv/run_npu.sh](../dv/run_npu.sh)、[tb_npu.cpp](../dv/tb_npu.cpp) | RTL 仿真入口及 C++ 驱动 |
| [evaluation/npu/](../evaluation/npu/) | 指令生成、C 参考运算、模型转换和评估 |
| [evaluation/npu/reports/](../evaluation/npu/reports/) | 评估脚本的报告输出及历史验证数据 |
| `work/`、`sdk/out/`、`fpga/<variant>/` | 模型数据、仿真日志、固件和 FPGA 构建产物 |

## 2. FPGA 构建和档位选择

NPU 构建同时启用 XIP 与 8 MiB SDRAM。NPU/SDRAM 时钟为 54 MHz，CPU、UART 和 CPU 定时器为 27 MHz。NPU 是可选 APB 外设，只有含 NPU 的位流才能访问 `TN_BASE=0x40005000`。普通 XIP 以及纯 SDRAM 档位不包含 NPU。

在仓库根目录执行以下 PowerShell 命令构建支持当前全部 P2 算子及 `full_pipe` 流水配置的档位。

```powershell
.\sdk\fpga-build.ps1 -P2 full_pipe
```

构建入口 [fpga-build.ps1](../sdk/fpga-build.ps1) 选择对应 `fpga/build_<variant>.tcl`，生成 Boot ROM、执行 Gowin 处理并核对输出文件。以下参数均由该脚本定义。

| PowerShell 参数 | 输出 variant | 选择范围 |
| --- | --- | --- |
| 无参数 / `-Sdram` | `xip` / `sdram` | XIP / XIP + SDRAM |
| `-Npu` / `-Npu32` | `npu` / `npu32` | 基础算子，16 / 32 乘法通道 |
| `-Yolo` / `-Yolo -Npu32` | `yolo` / `yolo32` | YOLO 扩展算子，16 / 32 乘法通道 |
| `-Silu` | `silu` | 启用融合 SiLU，自动选择 32 通道并启用 YOLO |
| `-EarlyWrite` | `early` | SiLU 档位加提前写回 |
| `-RouteReg` | `route_reg` | 提前写回档位加窗口模式寄存 |
| `-PostOverlap` | `post_overlap` | RouteReg 档位加写回/后处理重叠 |
| `-SameUpper` | `same_upper` | 构建入口沿用 PostOverlap 配置，使用当前源码的 SAME_UPPER 逻辑 |
| `-P1 pool/dw5/lut/mul/full` | `p1_<stage>` | 自动选 SameUpper 档位，逐级启用本地池化、DW5、LUT、MUL，full 加通道 LUT |
| `-P2 timing/dense/reuse/full/full_timed/full_pipe` | `p2_<stage>` | 自动选 P1 full 档位，再按 P2 配置启用宽通道 DENSE3、复用、Softmax 及流水/时序选项 |

源码入口 [build.tcl](../fpga/build.tcl) 按选择的宏文件及可选 RTL 模块构建电路。每个档位独立输出至 `fpga/<variant>/impl/pnr/tangnano20k_<variant>.fs`，并在 `fpga/<variant>/build.log` 保存构建日志，综合资源表位于 `impl/gwsynthesis/`。脚本检查位流是否为本次输出、Boot ROM 初始化、项目 21 个外部引脚、启用 SDRAM 时的 55 个内部信号、NPU 实例的 PADD9 与 MULT9X9 数量、相应时钟约束以及 setup/hold 报告。

如已有对应位流与报告，只检查输出时使用相同构建参数加 `-CheckOnly`。

```powershell
.\sdk\fpga-build.ps1 -CheckOnly -P2 full_pipe
```

`-CheckOnly` 校验磁盘上的构建产物，修改 RTL、约束、宏或 Boot ROM 后需要重新构建才能反映源码改动。

## 3. SDK 固件构建与基础板级自测

从根目录运行以下命令，构建基础 16 通道 NPU 并执行 SRAM 自测。

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\download.ps1 -LoadFpga -NpuTest -Port COM27
```

32 通道基础档位使用对应参数。

```powershell
.\sdk\fpga-build.ps1 -Npu32
.\sdk\download.ps1 -LoadFpga -Npu32 -NpuTest -Port COM27
```

[download.ps1](../sdk/download.ps1) 对 `-NpuTest` 强制要求 `-LoadFpga`，且会自动启用 `-Test`，其监听时间至少 180 秒。脚本构建 `sdk/out/nputest.frame`，核验对应 FPGA 输出，确认 JTAG 只发现一个符合 ID 的 GW2AR-18C 器件，再用 Programmer 操作 17 临时配置 FPGA，之后以 115200 波特率、8N1 经 UART 将测试固件下载到片上 SRAM。该测试会写入 SDRAM 的描述符、张量和参数区域。

`sdk/Makefile` 依据当前指令生成器构建 `out/npu_vectors.h`，再把测试代码和 SDK 驱动编入 `out/nputest.elf`，转换成 `.bin` 并通过 [boot_send.py](../sdk/tools/boot_send.py) 生成 `.frame`。

测试代码执行确定性 INT8 合成参数自测。下载脚本最终要求串口输出包含 `NPU PASS`、`QPARAM PASS 4x8`、`PW PASS bytes=110592`，核对两次 54 指令节点测试、一次 99 指令节点测试及三次 1000 输出字节测试。它还检查三次 `FULL54` 报告的 NPU 执行和 CPU 提交至完成耗时均低于 1000 ms、两者绝对差不超过 1 ms，并确认 FreeRTOS 启动、串口 Z 回显和至少两次心跳。日志写入 `sdk/out/nputest-uart.txt` 或 `sdk/out/npu32test-uart.txt`。这个时间阈值属于自测验收条件。

`download.ps1` 还支持 `-RouteReg`、`-PostOverlap`、`-SameUpper` 档位，此时 NPU 自测日志名为 `<variant>-mb224-uart.txt` 并记录位流 SHA-256。P1、P2 和其他 YOLO 扩展档位应使用第 7 节的 `yolo-board.ps1` 入口。

如只希望下载普通 FreeRTOS 应用，可执行 `.\sdk\download.ps1 -LoadFpga -Npu32 -Test -Port COM27`。若仅修改 C 应用且 FPGA 正运行目标档位，按住 S2、按下并松开 S1、再松开 S2 进入 BOOT，运行 `.\sdk\download.ps1 -Port COM27` 下载应用。`-LoadFpga` 以 JTAG 临时配置易失 FPGA，UART 下载至 SRAM，两者均无需写入 Flash。

## 4. 在自己的 C/FreeRTOS 应用调用 NPU

SDK 编译默认包含 `sdk/app/*.c`，应用的 SRAM 可用空间为 28 KiB。NPU 张量与参数使用外部 SDRAM，调用方通过内存地址填写描述符。SDK 提供以下接口。

| 接口 | 行为 |
| --- | --- |
| `tn_submit(list_addr, count)` | 检查列表基址、对齐和范围、硬件 ABI 标识及忙状态，将表基址和数量写入 CSR，再敲门铃 |
| `tn_poll(report)` | 查询状态。忙时返回 `TN_PENDING`，此时不更新 report。空闲时进行内存栅栏、读取状态和计数寄存器，并根据状态返回结果 |
| `tn_wait(timeout_clocks, report)` | 轮询直到完成、失败或 CPU 定时器达到指定刻度数。超时时仍读取当时的计数快照 |
| `tn_conv3_tiled(full,tile_h,tile_w,timeout_clocks,report)` | CPU 自动拆分 3×3 卷积输出空间、打包 halo、提交每块到 NPU、裁剪并拼接输出 |

`tn_rc` 返回值为 `TN_OK=0`、`TN_PENDING=1`、`TN_BUSY=-1`、`TN_INVALID=-2`、`TN_FAILED=-3`、`TN_TIMEOUT=-4`、`TN_VERSION=-5`。`report` 可以传 NULL。`TN_VERSION` 对应 ID 寄存器与 `0x544e0101` 不一致。该 ID 在多个档位之间相同，因此程序仍需自行选择支持目标算子的位流。

### 4.1 最小指令链示例

以下示例与 [tb_npu.cpp 的 check_mailbox()](../dv/tb_npu.cpp) 使用相同的两个 `TN_RELU6` 描述符、数据和预期输出，可放入应用中，在板级初始化且 SDRAM 已可访问后调用。两条指令在一次 `tn_submit` 中连续执行，适合所有含基础 NPU 的当前构建档位。函数假定调用方独占 NPU 和三个张量槽。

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

编译自己的应用后执行 `.\sdk\build.cmd out/sram.frame`。下载方法见第 3 节。应用自行控制输出，例如调用 `board.h` 中的 `uart_puts` 打印结果。

### 4.2 缓冲区管理和执行结果

- 通常使用 HWC 的 INT8 张量，按 4 字节对齐。RGB `TN_CONV3` 输入每像素占 4 字节（RGBx），卷积/FC 权重按 OC4 打包，每输出通道对应一条 12 字节 `tn_qparam` 记录。描述符每条 64 字节并以 64 字节边界放置。
- 先准备 SDRAM 中的输入、参数、描述符和所有依赖，然后提交指令表。跨指令张量的存活时间、量化参数相容性与分支槽复用由应用或模型生成器负责。
- 提交列表的硬件范围在基础档位为 `[TN_LIST, 0x30800000)`，YOLO 扩展档位为 `[TN_LIST, TN_YOLO_SCRATCH)`。驱动 `tn_submit` 按 SDRAM 末端检查软件参数，因此调用者还需遵守所用档位的硬件列表范围。
- 建议单一 FreeRTOS 任务管理 NPU。多任务共用时由外部调度或互斥保护整个缓冲准备、提交和完成过程，避免一个任务覆盖另一个任务的命令和张量。
- `tn_wait` 的超时按 CPU 定时器 27 MHz 计数，例如 `27000000u` 对应 1 秒。超时返回不会停止 DMA，须确认 NPU 空闲才能再使用或修改该任务占据的存储区域。
- `tn_report.status` 是原始状态，`index` 是当前或最后完成/出错的零基指令序号。正常完成时 `status=2`、`index=count-1` 且 `clocks=fetch_clocks+exec_clocks+count`。`read_words` 和 `write_words` 统计 NPU 数据 DMA 的 32 位字数，描述符取指另有 `fetch_clocks`。
- 报告 `clock_hz` 是 NPU 时钟频率寄存器读值，驱动对零值回退为 27000000。耗时计算为 `report.clocks / (double)report.clock_hz` 秒。外部预处理、模型上传、后处理、CPU 分块拷贝等均需要另行计时。

### 4.3 空间分块 API

`tn_conv3_tiled` 支持 `TN_CONV3`、`TN_DW` 与 `TN_DENSE3` 的 stride 1/2、对称填充及合法 SAME_UPPER。硬件必须具备相应算子，宽通道 DENSE3 需要 P2 扩展。该接口拒绝 residual ADD 及非零 `rhs`，检查输入/输出通道、形状、边界、内存区间重叠与单块容量。

`tile_h/tile_w` 表示单块输出尺寸。CPU 拷贝输入块与 halo 到 TN_A，以 `zx` 填充图像外区域，NPU 将局部结果写入 TN_B，再由 CPU 裁剪有效中心输出并拷贝至全图输出地址。权重及量化参数常驻 SDRAM。局部输入 `hin/win` 分别为 `stride * tile_h + 2` 和 `stride * tile_w + 2`（最后一块使用实际剩余尺寸），必须分别不超过 224，而且局部输入/输出分别不超过 A/B 的 0x140000 字节槽容量。完整输入、输出及参数区间须合法、互不重叠，且避开 A、B 使用区间与 TN_LIST 的首条描述符。

成功时 `report.index` 为最后的零基分块序号，周期与字数为各块 NPU 计数之和。`timeout_clocks` 用于每块的等待过程，整个 CPU 分块函数需要使用调用方计时器另外测量耗时。参考板级 `T` 命令处理与 [p2_layers.py](../evaluation/npu/u55/p2_layers.py) 的分块仿真、拼接实现。

## 5. 运行 RTL 仿真

在 WSL 仓库根目录执行以下命令。当前环境的仓库路径为 `/mnt/e/fpga/tangnano20k-ahb-apb-soc`。

```bash
cd /mnt/e/fpga/tangnano20k-ahb-apb-soc
bash dv/run_tn_mac.sh
bash evaluation/npu/operators/run.sh
bash dv/run_npu.sh
TN_MAC32=1 TN_STREAM=1 bash dv/run_npu.sh
```

| 脚本 | 验证内容 |
| --- | --- |
| [run_tn_mac.sh](../dv/run_tn_mac.sh) | 16/32 路 MAC 数值验证，若存在 Gowin GW2A 仿真库（`GOWIN_PRIM` 可指定），同时执行 `SYNTHESIS` 下的 DSP 原语测试 |
| [operators/run.sh](../evaluation/npu/operators/run.sh) | 生成五种模型尺寸/宽度/类别组合、显式/裁剪/融合三种指令表；通过 C 参考和 Icarus 调度器/SDRAM 仿真检查取指及故障处理 |
| [run_npu.sh](../dv/run_npu.sh) | 先运行 Icarus 邮箱桥测试，再用 Verilator 编译真实 NPU RTL 与软件参考对照 |

`run_npu.sh` 默认使用 16 路 MAC、带可变停顿的 DMA 模型，基础模式自动运行 96×96 α0.35 10 类 fused/explicit/clip 及 128×128 α0.50 1000 类 fused 指令表。`TN_STREAM=1` 采用 `tb_tn_stream` 和 `ahb_sdram.sv` 搭配 SDRAM 命令级模型，`TN_MAC32=1` 选择 32 路。编译日志位于 `work/npu-compile.log`，基础仿真用合成输入和参数，由 C 标量参考与 RTL 输出逐字节比较。

常用仿真变量如下。变量是 `run_npu.sh` 和 `tb_npu.cpp` 的环境参数，需要显式配置，以匹配目标 FPGA 档位。

| 变量 | 用法 |
| --- | --- |
| `TN_YOLO=1` | 启用 YOLO RTL 与扩展检查，必须提供一个或多个 `.cmd` 文件 |
| `TN_FUSE_SILU=1` | 启用融合 SiLU（需 YOLO） |
| `TN_EARLY_WRITE=1`、`TN_POST_OVERLAP=1` | 提前写回、后处理重叠。后者只在前者启用时设宏 |
| `TN_ROUTE_REG=1` | YOLO 窗口模式寄存 |
| `TN_P1=pool/dw5/lut/mul/full` | 选 P1 对应宏组合，需 YOLO |
| `TN_P2=timing/dense/reuse/full/full_timed/full_pipe` | 选 P2 宏组合，需 YOLO。完整 P2 仿真同时指定 `TN_P1=full` |
| `TN_SAME_CHECKS=1` | YOLO 仿真执行附加的非法非对称补边测试 |
| `TN_PACKED=1` | YOLO 测试台从同名 `.cmd.params`、`.cmd.rgbx`（以及适用时 `.cmd.params2`、`.cmd.rhs`）读取实际打包输入，检查文件长度和参数连续性 |
| `TN_DUMP_TENSORS=1` | YOLO 测试台额外生成 `.cmd.tensors`，按指令顺序保存每个 RTL 输出（包含通道尾补字节） |

YOLO 测试台以一次门铃运行整个图，与 C 标量参考逐指令逐字节对照。输出包括 `<文件名>.cmd.sdram`（完整 8 MiB SDRAM 结果）以及 `<文件名>.cmd.stats` 的五列十进制整数 `count total_bytes clocks reads writes`。`TN_DUMP_TENSORS=1` 时可获得中间张量序列。出现不一致时测试台打印 `FAIL`、指令序号、字节偏移与实际/期望值并终止。

## 6. 模型生成、转换和软件参考

用户自己的静态 PyTorch/ONNX FP32 CNN 可使用 [模型编译与量化工具链](npu_toolchain_zh.md)，完成代表数据校准、INT8 编译、C 整数参考、RTL 验证及 SDK 板测包生成。下文介绍工程原有的固定模型和检测图评估入口。

模型包含 NPU 不支持的已注册 CPU 算子时，`compile --hybrid` 生成 TNHY 混合计划，SDK 使用 `tn_hybrid_run` 按阶段执行，详见 [CPU/NPU 混合执行](npu_hybrid_zh.md)。

五个公开预训练量化 TFLite 模型的静态转换、真实参数打包、板上 KWS 混合执行及实际推理见 [公开 U55 模型移植与 FPGA 验证](npu_u55_models_zh.md) 和 [SDK 五模型应用操作步骤](../sdk/app/u55_models/README.md)。

### 6.1 合成 MobileNetV2 与自定义 YOLO 图

基础分类用 [operators/program.py](../evaluation/npu/operators/program.py) 构建解析式 MobileNetV2 的 15 份描述符列表。`.cmd` 和 `.hex` 位于 `work/npu_ops/vectors/`。各模式分别包含 explicit 99、clip 64、fused 54 条指令。测试参数为程序生成的合成值。

自定义检测图的基本仿真入口如下。

```bash
bash dv/run_yolo.sh
TN_MAC32=0 bash dv/run_yolo.sh
```

[run_yolo.sh](../dv/run_yolo.sh) 默认采用 32 路、stream 模型，测试自定义 v5/v8/v11 三种检测图，包括 96×96 α0.35 和 224×224 α0.75/1.0（默认 80 类）；由 [compile_yolo.py](../evaluation/npu/yolo/compile_yolo.py) 生成命令和元数据，通过 `dv/run_npu.sh` 验证，再由 [decode.py](../evaluation/npu/yolo/decode.py) 在主机解码与执行 NMS。输出在 `work/yolo/stream32/` 等对应档位目录。测试的默认参数为合成权重和输入。

下面演示生成一份自定义尺寸的检测图并验证。

```bash
python3 evaluation/npu/yolo/compile_yolo.py --versions 5 --size 96 \
    --alpha .35 --classes 80 --fused3 --fuse-silu --pin-input --out work/custom
TN_MAC32=1 TN_STREAM=1 TN_YOLO=1 TN_FUSE_SILU=1 \
    bash dv/run_npu.sh work/custom/v5_96_a0.35_c80_f3_pin_silu.cmd
python3 evaluation/npu/yolo/decode.py work/custom/v5_96_a0.35_c80_f3_pin_silu.cmd
```

生成器从预定义检测拓扑、尺寸、宽度系数和类别数产生 `.cmd`/`.json` 文件。其中版本为 5/8/11，尺寸 32..224 且为 32 的整数倍，α 为 0.35..1，类别数为 1..80。它还检查张量槽分配、参数区容量和指令区容量。`--fused3` 选 `DENSE3`，当前检测图生成器要求其 `K=9*Cin<=1280`，`--fuse-silu` 需要对应融合宏，`--pin-input` 保留 TN_A 输入槽。

如果已有与生成拓扑完全匹配的 INT8 权重，可使用 [pack_weights.py](../evaluation/npu/yolo/pack_weights.py)。输入目录中每个含权重节点提供 `<name>.i8`（OHWI 或 DW 等效顺序）与 `<name>.q`（小端 bias/mul/shift 附每通道记录），另提供与图尺寸一致的 RGBx INT8 文件。脚本分别进行命令及元数据匹配、大小和定点溢出检查、OC4 参数重排并生成 `.cmd.params`/`.cmd.rgbx`。仿真时再加 `TN_PACKED=1`。输入图、BatchNorm 折叠和训练后量化必须满足该拓扑与 ABI 约束。

### 6.2 行人模型和公开分类模型

仓库提供 [ped035](../evaluation/npu/yolo/ped035/) 的 INT8 行人模型。`run_ped.sh` 下载并校验 Penn-Fudan Pedestrians 数据集，准备输入、运行标量参考及 RTL，并执行主机解码。

```bash
bash evaluation/npu/yolo/run_ped.sh
```

该脚本默认使用已提供的 `ped.cmd`、`ped.cmd.params`、`ped.json`，写入 `work/ped/`。`run_ped.sh` 使用 `PYTHON` 环境变量指定的解释器（默认 `python3`），且会加入 `work/ped/py` 至 PYTHONPATH。行人准备代码依赖 NumPy、Pillow、PyTorch 和宿主 C 编译器。即使使用已打包权重，输入准备也会导入 PyTorch。

从 ImageNet 权重重新训练时，`--train` 还需要 h5py 读取 HDF5 文件。若解释器缺少该依赖，可在仓库根目录执行 `"${PYTHON:-python3}" -m pip install --target work/ped/py --no-deps h5py==3.16.0`。训练参数见 [train_ped.py](../evaluation/npu/yolo/train_ped.py)。

LiteRT/U55 对照流程使用 Python 3.12 虚拟环境。当前机器可激活 `$HOME/fpga-tools/tn-u55-5.3.0/bin/activate`，新环境应安装 [requirements.txt](../sdk/app/u55_models/tools/requirements.txt) 中列出的版本。训练模型和 P2 宽通道测试中的真实激活需要先准备上述行人照片的 RGBx 文件，公开 TFLite 模型由 [fetch.py](../sdk/app/u55_models/tools/fetch.py) 下载并校验固定提交文件，MobileNetV3-Small 与 EfficientNet-Lite0 获取规则见 [p1_models.py](../sdk/app/u55_models/tools/p1_models.py)。

```bash
source "$HOME/fpga-tools/tn-u55-5.3.0/bin/activate"
python evaluation/npu/u55/fetch.py
python evaluation/npu/u55/p1_models.py
```

下表脚本为当前评估入口，均在 WSL 中运行。评估脚本通过 Vela 编译公开模型用于 U55 对照，通过本工程 Python 降低器生成 TinyNPU 指令，再通过 LiteRT、C 或 NumPy 参考进行数值验证。每个实现只覆盖对应源码中支持与校验的模型、节点、形状和参数，使用新模型时需核对降级器中的算子、类型、形状、活跃张量槽、参数容量限制和定点误差。

| 命令（`bash` 后的脚本与参数） | 测试范围 |
| --- | --- |
| `evaluation/npu/u55/run.sh` | 下载公开模型、Vela 编译与审计、RTL 功能探针、VWW 和自定义检测图 |
| `evaluation/npu/u55/step05.sh` | SAME_UPPER 及 VWW 对照 |
| `evaluation/npu/u55/public_cnn.sh` | 公开 ResNet8、TF2 MobileNetV2 |
| `evaluation/npu/u55/p1.sh pool/dw5/lut/mul/full/unary` | 对应 P1 指令组合或单目运算，逐阶段生成、仿真并比较 |
| `evaluation/npu/u55/p1.sh mbv3` / `lite0` | MobileNetV3-Small / EfficientNet-Lite0 |
| `evaluation/npu/u55/p2.sh dense` / `reuse` | 合成宽通道 DENSE3、真实 ResNet50 层及 3×3 空间分块 |
| `evaluation/npu/u55/p2.sh full` / `full_timed` / `full_pipe` | Softmax、DW 空间分块及 EfficientNet-Lite0 带 Softmax 的测试 |

上表中的斜线表示可选的独立参数。例如使用完整 P2 流水版本，通过如下命令生成 `work/p1/p2_softmax/`、`work/p1/p2_tiles_dw/`、`work/p1/p2_lite0_softmax/` 的验证文件，仿真完成后生成板级 `plan.json`。

```bash
bash evaluation/npu/u55/p2.sh full_pipe
```

对比脚本输出的误差统计是当前测试数据和参考实现的量化差异。RTL 与其 C 标量参考的逐字节比对、LiteRT 的逐元素误差、主机分类或检测结果分别由相应脚本判断。实际验收依据本机新运行的日志和断言。

## 7. YOLO 扩展及 P1/P2 板级测试

[yolo-board.ps1](../sdk/yolo-board.ps1) 使用 [board_app.c](../sdk/app/u55_models/board_app.c) 中的 UART 推理服务。它先验证对应位流和准备好的模型清单，再通过 JTAG 临时配置并经 UART 下载 `out/yolotest.frame`，五模型应用可通过 `-Firmware u55_models` 选择独立的 `out/u55_models.frame` 目标。此方式包含对 SDRAM 内容的写入。所有模型输入、参数、指令地址及长度必须与已准备清单一致。

### 7.1 行人检测与公开分类测试

先完成第 6 节的相应准备脚本，确保 `work/ped/plan.json` 或分类清单存在。以下命令分别示例 YOLO 基础档位和融合 SiLU 档位。

```powershell
.\sdk\fpga-build.ps1 -Yolo -Npu32
.\sdk\yolo-board.ps1 -Port COM27

.\sdk\fpga-build.ps1 -SameUpper
.\sdk\yolo-board.ps1 -SameUpper -Port COM27
```

脚本默认选择 YOLO32，`-Mac16` 可对应 YOLO16。`-Silu`、`-EarlyWrite`、`-RouteReg`、`-PostOverlap`、`-SameUpper` 按构建脚本的依赖关系选择档位。无分类或套件参数时使用行人 `plan.json`。旧基础模式轮流运行 `base`/`ped`，融合 SiLU 档位轮流运行 `ped`/`silu`，每个输入的顺序按试验次数交替。`-Repeat` 范围为 1..100，`-RunTag` 可区分日志目录。

分类板测使用状态对应的 `work/step05/<classifier>.json`，例如可以执行以下命令。

```powershell
.\sdk\yolo-board.ps1 -SameUpper -Classifier native -Port COM27
.\sdk\yolo-board.ps1 -SameUpper -Classifier resnet8 -Port COM27
.\sdk\yolo-board.ps1 -SameUpper -Classifier mbv2 -Port COM27
```

`-Classifier offset` 要求 `-PostOverlap`，`native/resnet8/mbv2` 要求 `-SameUpper`。`-ProfileOps` 使用 SiLU 档位并要求 `-RunTag`，逐指令单独提交并返回计数，不能与 `-Classifier` 或 `-Suite` 同用。

### 7.2 P1/P2 测试套件

`-Suite <name>` 从 `work/p1/<name>/plan.json` 读取套件，要求选择 `-P1` 或 `-P2`。对应的 P1/P2 仿真生成和 `--compare` 步骤需已完成，以准备板级参考数据。以下命令演示两个档位的套件测试。

```powershell
.\sdk\fpga-build.ps1 -P1 full
.\sdk\yolo-board.ps1 -P1 full -Suite full -Port COM27

.\sdk\fpga-build.ps1 -P2 full_pipe
.\sdk\yolo-board.ps1 -P2 full_pipe -Suite p2_softmax -Port COM27
.\sdk\yolo-board.ps1 -P2 full_pipe -Suite p2_tiles_dw -Port COM27
.\sdk\yolo-board.ps1 -P2 full_pipe -Suite p2_lite0_softmax -Port COM27
```

`p2.sh dense` 对应 `p2_dense`、`p2_real`、`p2_tiles` 三个套件，`p2.sh reuse` 对应 `p2_reuse`、`p2_real_reuse`、`p2_tiles_reuse`。`p2.sh full/full_timed/full_pipe` 对应上述 Softmax、分块 DW 和 Lite0 Softmax 套件。若切换 P2 档位并希望板测与本次 RTL 仿真结果直接对应，应以相同档位重新执行相应仿真和比较。

### 7.3 UART 测试协议

测试固件在 SDK 初始化后输出 `YOLO1`，串口初始为 115200、8N1。主机发送 `F` 时，固件将 UART 分频寄存器置 53，等待后使用 500000 波特率通信；`-Slow` 时发送 `S` 并保持原波特率。收到 `Y` 后进入命令循环。`get32/put32` 使用小端 32 位整数，地址字段使用相对 `SDRAM_BASE` 的字节偏移。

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

`W/C/D` 的 offset、length 必须为 4 字节对齐、length 非零且 SDRAM 范围合法。固件将写入进一步限制在 [board_app.c](../sdk/app/u55_models/board_app.c) 的条件范围内。主机按清单记录的文件、offset、length、crc 逐项上传，遇到完整但 CRC 不符的 W 包可重试，最多三次。

板级脚本验证 `R/T` 返回 `rc=0`、`status=2`、`index+1=count`、`hz=54000000`、`cycles=fetch+exec+count`，再通过 `D` 每次最多读取 2048 字节，将所有输出拼合并逐字节比对 `<case>.gold`。日志、结果 JSON、原始输出分别为 `work/ped/board-<variant>/uart.log`、`<case>-<mode>.json`、`<case>-<mode>.raw`，分类和 `-RunTag` 会改变输出目录后缀，套件的输出则位于对应的 `work/p1/<suite>/board-<variant>/`。日志记录位流 SHA-256 和重复次数。脚本最后要求 `Q` 后 `FreeRTOS` 与 `tick` 输出。

`H` 命令按混合计划核对完成阶段、CPU/NPU 数量、NPU 累计计数与输出字节。CPU-only 计划的 `npu_status`、`hz` 和 NPU 周期、DMA 计数均为 0。实际板测数据见 [CPU/NPU 混合执行验证](npu_hybrid_zh.md)。

## 8. 结果验证和常见问题

| 表现 | 从当前实现定位 |
| --- | --- |
| 构建找不到 `gw_sh.exe` 或交叉编译器 | 检查脚本固定的 Gowin 路径、WSL 发行版和 `sdk/build.sh` 中的 PATH |
| FPGA 检查出现缺少 ROM、DSP 数量、引脚或时序错误 | 阅读对应档位的 `build.log`、综合资源 XML 与 `*_tr_content.html`，确认选择了正确的配置宏和当前源码 |
| 下载阶段收不到 BOOT 或 A/K | 确认串口正确且未被占用、JTAG 链正确、进入 BOOT 状态，检查串口加载帧与 CRC |
| 访问 NPU 报错或 `TN_VERSION` | 确认所加载位流启用了 NPU，并核对 ABI ID |
| `TN_FAILED` | 读取 status 的错误码与 index，核对当前描述符、几何形状、对齐、地址、宏选项及量化限制 |
| `TN_TIMEOUT` | 确认设备是否仍忙，保留当前指令表、输入、输出、参数缓冲，再查计数器和错误状态 |
| 仿真提示缺少 `.cmd.params`、`.cmd.rgbx` 或 `.cmd.rhs` | 核对 `TN_PACKED`、对应的生成/准备脚本和文件名称、大小；不同模式生成的文件需配套 |
| 板级 `CRC mismatch` 或输出字节不一致 | 检查对应 `plan.json`、上传文件、参考 `.gold` 和 FPGA 档位，参考实际 `uart.log` |

验证变更时应从当前 RTL 重新构建、重新生成输入或指令，再运行对应的 RTL 和板级用例。实际资源占用、时序裕量、DMA 流量、模型耗时和模型误差都以新生成的综合报告、仿真统计及实际 UART 日志为准。
