# Tang Nano 20K · Ibex SDK

## 固件和应用构建

在 `sdk/` 目录运行下列命令。Windows 使用 `.\build.cmd`，Linux 或 WSL 使用 `bash build.sh`，两者共用 [Makefile](Makefile)。如果已配置 RISC-V 工具链，也可从仓库根目录运行 `make -C sdk <目标>`。

| Windows 命令 | 生成文件 | 用途 |
| --- | --- | --- |
| `.\build.cmd` | `out/boot.hex`、`out/sram.frame`、`out/xip.img` | FreeRTOS 应用、UART 下载和 Flash XIP |
| `.\build.cmd boot` | `out/boot.hex` | XIP、SDRAM、NPU v1 工程的 Boot ROM，启用 `SDK_BOOT` |
| `.\build.cmd out/boot_uart.hex` | `out/boot_uart.hex` | NPU v2 专用 Boot ROM，启用 `SDK_UART_ONLY` |
| `.\build.cmd firmware` | `out/firmware.hex` | 默认 [FPGA 工程](../fpga/build.tcl) 的 Ibex 自测固件 |
| `.\build.cmd spi_demo` | `out/firmware_spi_demo.hex` | [FPGA SPI 主机测试](../fpga/build_spi_demo.tcl) |
| `.\build.cmd sim-images` | `out/firmware_*.hex`、`out/sram.hex`、`out/sram.bin` | [Ibex 仿真脚本](../dv/run_ibex_sim.sh) 自动构建，UART 启动测试加载 FreeRTOS 应用 |
| `.\build.cmd clean` | 清除 `out/` 中的固件和构建中间文件 | 重新构建前使用 |

[boot/](boot/) 存放 ROM 启动代码、固件和链接脚本。[include/soc_map.h](include/soc_map.h) 由 ROM 和 FreeRTOS 驱动共用。[tools/boot_send.py](tools/boot_send.py) 将 `out/sram.bin` 打包成串口下载帧，板端下载步骤见[在本机运行](#在本机运行)。

## 可选的 TinyNPU

**NPU v2** 在 `sdk/` 中运行 `.\fpga-build.ps1 -Npu -NpuVersion 2`，自动构建 UART ROM。该配置保留 8 MiB SDRAM，移除 Flash XIP。无论 S2 状态如何，上电后均需经 UART 将程序下载到 SRAM。旧 XIP 窗口的访问返回总线错误。参见 [A+B 实板验证](../docs/npu/v2/verification_zh.md)和 [v2 提交与计数](../docs/npu/v2/isa_zh.md#2-提交与计数)。

**NPU v1** 固定使用 **32 MAC、22 个操作码、54 MHz NPU/SDRAM、27 MHz Ibex**，同时启用 XIP 和 8 MiB SDRAM。硬件包含 P6 窗口、融合、逐元素广播和通道视图。编译器和 C 模型共用 TinyNPU v1 ISA，所有模型共用同一位流。以下 PowerShell 命令在 `sdk/` 中执行，用实际串口替换 `COM27`。

```powershell
.\fpga-build.ps1 -Npu
.\download.ps1 -LoadFpga -NpuTest -Port COM27
```

位流写入 `../fpga/npu/impl/pnr/tangnano20k_npu.fs`。可执行 `.\fpga-build.ps1 -Npu -CheckOnly` 检查现有报告。下载会临时配置 FPGA，并覆盖 SRAM 固件和 SDRAM 测试区。要运行自己的 `app/*.c`，使用 `.\download.ps1 -LoadFpga -Npu -Port COM27`。

| 输入 | 运行方式 |
| --- | --- |
| 自有 PyTorch / ONNX | 按 [模型工具链](../docs/npu/v1/npu_toolchain_zh.md) 在仓库根目录运行 `python -m tools.tinynpu compile` 和 `verify`，随后在 `sdk/` 运行 `.\yolo-board.ps1 -Npu -Suite my_model -Port COM27`。套件名对应 `../work/p1/my_model/plan.json` |
| 包含 CPU 算子的图 | 按 [混合执行](../docs/npu/v1/npu_hybrid_zh.md) 使用 `--hybrid` 生成 TNHY 计划，SDK 调用 [tn_hybrid_run](include/tiny_npu_hybrid.h) |
| 固定的五个公开 TFLite 模型 | [五模型应用](app/u55_models/README.md) 提供模型验证、参考计算、仿真和板测脚本，固件为 `out/u55_models.frame` |

用 [tiny_npu_ops.h](include/tiny_npu_ops.h) 定义的 64 字节描述符填充指令区，准备好 SDRAM 输入、权重和量化参数后，通过 [tiny_npu.h](include/tiny_npu.h) 的 `tn_submit` 提交，再用 `tn_poll` 或 `tn_wait` 等待。超时按 27 MHz CPU 计时，NPU 耗时为 `report.clocks / (double)report.clock_hz` 秒。超时不会取消 DMA，待空闲后才能复用缓冲区。

[文档总览](../docs/npu/v1/npu_index_zh.md) · [配置与 ABI](../docs/npu/v1/npu_config_zh.md) · [RTL 设计](../docs/npu/v1/npu_design_zh.md) · [使用指南](../docs/npu/v1/npu_usage_zh.md) · [验证指南](../docs/npu/v1/npu_verification_zh.md)

通用 SoC/XIP 架构见 [RTL 与软件架构手册](../docs/architecture_zh.md)，另有 [离线 HTML](../docs/architecture_zh.html) 和 [PDF](../docs/architecture_zh.pdf)。

## 可选的 8 MiB SDRAM

在本目录执行以下命令，保留 UART 下载、Flash XIP 和 32 KiB 片上 SRAM。新版本的 `SDRAM_BASE` 为 `0x30000000`，`SDRAM_SIZE` 为 `0x00800000`。应用仍链接到片上 SRAM。`-Sdram` 和 `-Npu` 均启用这段地址。

```powershell
.\fpga-build.ps1 -Sdram
.\download.ps1 -Sdram -LoadFpga -Port COM27 -Test
```

如需全容量检查，可单独执行 `.\download.ps1 -Sdram -LoadFpga -Port COM27 -MemoryTest`。该命令会覆盖全部 SDRAM，并让板子停在测试程序。再运行上面的第二条命令可恢复 FreeRTOS 示例。操作只加载易失存储。NPU 变体的 SDRAM 使用约定见 [配置说明](../docs/npu/v1/npu_config_zh.md)。

## 在本机运行

在 PowerShell 进入 `E:\fpga\tangnano20k-ahb-apb-soc\sdk`。关闭占用 COM27 或 JTAG 的软件，连接这块板。

```powershell
.\fpga-build.ps1
.\build.cmd
.\download.ps1 -LoadFpga -Port COM27 -Test
```

首次构建或清理位流后，先用 `.\fpga-build.ps1` 生成 XIP 位流。已有匹配的位流时可跳过这一步。`.\download.ps1` 会核对引脚、时序和 JTAG 链，再用 Gowin Programmer 操作 17 临时配置 FPGA，等到 BOOT 后用 UART 下载应用到片上 SRAM。重新上电后需再运行下载命令。下载前确认只有目标板的 JTAG 适配器连接。

只改 C 应用时，按住 S2，按下并松开 S1，再松开 S2。用以下命令增量编译并下载，无需重新综合或加载 FPGA。

```powershell
.\download.ps1 -Port COM27
```

如果没有 A 应答，先确认已经复位进入 BOOT，且端口为板载调试器的 B 通道。下载脚本会监听 3 秒再释放串口，可用 `-Seconds 10` 延长。仅在运行自带示例时加 `-Test`，它会自动发送 Z 并检查启动信息、回显和至少两次心跳。串口参数为 115200、8N1、无流控。

## 修改应用

- `app/main.c` 创建 2 个静态任务。LED 任务每 250 ms 切换一个灯。串口任务轮询接收、逐字节回显，每观察到 4 次 LED 更新就打印一次 tick，约每秒一次。串口没有 FIFO，示例用于手动输入，不保证持续满速收发。
- `bsp/board.c` 和 `include/board.h` 提供 UART、LED、MTIME 初始化和异常指示。LED 掩码中的 1 表示亮。
- `bsp/start.S` 安装 256 字节对齐的 Ibex 向量表并初始化数据段。XIP 只把可写的初始化数据复制到 RAM，代码和常量留在 U2。
- `include/FreeRTOSConfig.h` 配置 27 MHz、100 Hz 系统节拍、静态分配和栈溢出检查。MTIME 和 MTIMECMP 地址为 0x40003000 和 0x40003008。SDK 没有完整的 libc 或动态堆。
- Makefile 自动编译 `app/*.c`。删掉源文件或改变构建选项后，先执行 `.\build.cmd clean`，再执行 `.\build.cmd`。
- 五模型应用位于 `app/u55_models/`，独立目标 `.\build.cmd out/u55_models.frame` 编译其 `board_app.c` 且复用公共 SDK 启动和 FreeRTOS 入口。

## 构建与验证

Windows 通过 WSL 的 Ubuntu2204 调用 GCC 10.2.0 和 binutils 2.35.1。它们保存在 `~/fpga-tools/rv-gcc10/usr`，不需要更改全局 PATH。换机器时可安装 Ubuntu 22.04 的 gcc-riscv64-unknown-elf、binutils-riscv64-unknown-elf、make 和 python3。Gowin 教育版目录在本机工程的上一级。

| 文件 | 用途 |
|---|---|
| out/boot.hex | 片内 Boot ROM 初始化文件，源文件在 boot/，使用 SDK_BOOT |
| out/sram.elf、out/sram.bin | SRAM 应用及调试符号，入口 0x20000000 |
| out/sram.frame | 带 BOOT 头、长度、加载地址、入口和 CRC-32 的串口帧 |
| out/xip.elf、out/xip.bin | XIP 应用及调试符号，入口 0x10000100 |
| out/xip.img | 带 256 字节镜像头的 U2 数据，目标偏移 0x400000 |
| ../fpga/xip/impl/pnr/tangnano20k_xip.fs | FPGA 配置位流，包含 Boot ROM |

对于 XIP 工程，首次从源码构建或修改 RTL、约束、Boot ROM 后，先执行 `.\fpga-build.ps1`。它调用 `fpga/build_xip.tcl` 合并两份 CST，开启 MSPI 引脚复用，检查 21 个引脚和系统时钟的 Setup/Hold。可用 `.\fpga-build.ps1 -CheckOnly` 检查已有输出。不要用原仓库的默认工程替代这个 XIP 构建入口。Gowin 有 PR1014 普通布线时钟警告。系统时钟检查未覆盖 Flash 的外部 I/O 时序。

从 SoC 仓库根目录在 WSL 运行 `bash dv/run_xip.sh`。脚本用 Verilator 模拟真实 Ibex、SPI 引脚模型和串口。它验证损坏镜像回退到 BOOT、有效镜像的 XIP 取指、FreeRTOS 启动和 LED 任务被定时器唤醒。仿真默认匹配本例的版本字符串和灯序。

## 启用 XIP 的工程与 Flash 地址安排

Ibex RV32IMC 通过 OBI 转 AHB-Lite 访问片内 ROM、XIP 和 SRAM。UART 等低速外设通过 AHB-Lite 转 APB4 访问。UART 基址为 0x40000000。片上 SRAM 范围为 0x20000000 到 0x20007FFF，前 28 KiB 用于应用，最后 4 KiB 留给 Boot ROM。

复位先执行片内 ROM。S2 按下时直接进入串口加载。否则读取 U2 偏移 0x400000 的 XIP1 标识、有效载荷长度和 CRC-32，后两个字段为小端 32 位值。检查通过后跳到 0x10000100，未通过就等待 UART。串口下载沿用 [上游协议](../docs/boot_protocol.md)，只写 SRAM。CRC 用于检测传输错误。

U2 是 FPGA 配置和应用共用的 8 MiB Flash。这里约定把 Flash 的上半区映射到 CPU 的 0x10000000 到 0x103FFFFF，低 4 MiB 不在窗口内。这个划分是本工程选择，不能保证现有 Flash 的上半区为空。若部署 XIP，先备份并确认没有覆盖原数据，再用支持指定偏移的 SPI Flash 编程工具将 `out/xip.img` 写到 0x400000。不要把 .img 当成 FPGA 位流，也不要整片擦除。当前没有做这一步。XIP 控制器只会发 03h 读命令，SPI 模式 0、13.5 MHz、单线、每次读 32 位、无缓存。与 SRAM 相比运行较慢。

| 信号 | FPGA 引脚 | U2 引脚 |
|---|---:|---:|
| CLK | 59 | 6 |
| CS# | 60 | 1 |
| MOSI / DI | 61 | 5 |
| MISO / DO | 62 | 2 |
| WP# 固定高 | 57 | 3 |
| HOLD# 固定高 | 63 | 7 |

板载串口 TX 69、RX 70，时钟 4，S1/S2 为 88/87，LED 为 15 到 20。排针上的 SPI 用 71 到 74，和 Flash 独立。依据 [Sipeed 官方原理图](https://dl.sipeed.com/shareURL/TANG/Nano_20K/2_Schematic) 的 3921/3922 和 3923 版，PDF 保存在 `E:\fpga\schematics`。

## 源码

- [Tang Nano 20K Ibex SoC](https://github.com/Alphonsusadt/tangnano20k-ahb-apb-soc/tree/fd6b957a9511e79ffd7066b3b2262125d176b139)，Apache-2.0。本地添加 XIP、SDK 和仿真，保留原版默认构建。
- [FreeRTOS-Kernel V11.3.3](https://github.com/FreeRTOS/FreeRTOS-Kernel/tree/89592801dd8b73329a7583719b7e3567b50910e5)，MIT。选用 tasks、list、queue、头文件和 GCC RISC-V 移植层，授权文本见第三方目录。
