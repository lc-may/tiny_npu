# Tang Nano 20K｜RTL 与软件架构手册

**Ibex RV32IMC · AHB-Lite · APB4 · TinyNPU · FreeRTOS V11.3.3**

本地工程 `tangnano20k-ahb-apb-soc` · 2026-12-30 · 目标器件 GW2AR-LV18QN88C8/I7

## 01　系统总览

这套 SoC 有两次装载。**JTAG 配置 FPGA，UART 装载 CPU 应用**。开发时只要 SoC 还在运行，改动应用后可以复位 CPU，重新发串口帧。XIP 是另一条应用启动路径，处理器从外部 Flash 直接取指。

![图 1　主机、板载调试器、FPGA 与 U2 的连接](figures/system.svg)

### 存储层次

| 存储 | 谁访问 | 内容与生命周期 |
|---|---|---|
| FPGA 配置 SRAM | Gowin Programmer 经 JTAG | 位流决定电路以及 Boot ROM 初值。断电丢失，本次未写配置 Flash。 |
| CPU 片上 SRAM | Ibex 经 AHB-Lite | 32 KiB。应用可用前 28 KiB，Boot ROM 使用最后 4 KiB。按 S1 后重新运行 ROM，不能靠它保留上次应用的执行状态。 |
| 板载 U2 | FPGA 配置逻辑或 XIP 控制器 | 8 MiB SPI NOR。当前 RTL 只能读。XIP 应用规划在上半区，实际部署前需核实已有内容。 |
| 共享 SDRAM | CPU 经 AHB 访问，NPU 经 DMA 访问 | 8 MiB。保存权重、特征图和指令表，两个端口在 SDRAM 控制器前仲裁。 |
| NPU 内部缓冲 | NPU 执行器 | 激活、权重、查找表、卷积行缓存和 Softmax 表共 54.66 KiB，队列及部分和另计。CPU 无直接地址映射。 |

### 本手册的范围

基础启动路径采用 [XIP 构建](../fpga/build_xip.tcl)。[NPU 构建](../fpga/build_npu.tcl)同时开启 XIP、SDRAM 和 TinyNPU。下文给出两者的连接差异。离线 [PDF](architecture_zh.pdf) 和 [HTML](architecture_zh.html) 在第 17 节集中说明 NPU 构建。第 2–7 节讲 RTL 和寄存器，第 8–11 节讲启动和调度，第 12–14 节讲构建与调试，第 15–16 节讲工具链和位流。总线图的 S0/S1/S2 表示从端口，板卡上的 S1/S2 表示按键。

**已验证**　实板完成 JTAG 临时配置、UART 下载、CRC、回显与任务心跳。XIP 的取指、定时唤醒和坏镜像回退经过 RTL 仿真。Flash 未写入，尚未验证真实 U2 上的应用启动。

## 02　RTL 层次与数据路径

`fpga_top` 处理板级复位与引脚，`soc_top` 连接主设备、存储器和外设。Ibex 有独立取指与数据请求端口，转换器把两路请求合并为一个 32 位 AHB-Lite 主端口。紫色虚线表示外设到 CPU 的中断。

![图 2　XIP 构建的 RTL 实例层次与总线拓扑](figures/rtl.svg)

| 代码位置 | 设计选择和边界 |
|---|---|
| [fpga_top.sv](../rtl/fpga/fpga_top.sv) | 默认 `USE_IBEX=1`。设为 0 时选用硬件自测主机，需要配套的自测 ROM。 |
| [soc_top.sv](../rtl/soc_top.sv) | 主设备优先级为自测、Ibex、外部测试端口。单独实例化 `soc_top` 时两个选择参数默认均为 0，必须接入外部测试激励。 |
| [ibex_ahb_cpu.sv](../rtl/core/ibex_ahb_cpu.sv) | Hart 0，RV32I、慢速乘除法、Zca 压缩指令和触发器寄存器堆。未启用指令缓存、PMP 和 CPU 调试请求。JTAG 用于 FPGA 配置。 |
| [ahb_interconnect.sv](../rtl/interconnect/ahb_interconnect.sv) | S0 服务 ROM 与 XIP，S1 服务 SRAM，S2 连接 APB4，带 SDRAM 的构建还使用 S3。默认从设备处理未映射访问。 |
| [prim_clock_gating.sv](../rtl/core/prim_clock_gating.sv) | FPGA 中把输入时钟直通至输出。处理器休眠指示不控制物理时钟门。 |

### NPU 构建的数据路径

`.\sdk\fpga-build.ps1 -Npu` 对应一套 32 路 INT8 MAC 硬件。PLL 提供 27 MHz 给 Ibex 和外设，54 MHz 给 TinyNPU 和 SDRAM 控制器。CPU 通过 [tn_bridge](../rtl/npu/v1/tn_bridge.sv) 访问寄存器及 SDRAM。NPU 从共享内存自主取指和读写张量。

```mermaid
flowchart LR
    subgraph cpu["27 MHz"]
        Ibex --> OBI --> AHB["AHB-Lite"]
        AHB --> APB["S2 · APB4"]
        AHB --> S3["S3 · SDRAM 窗口"]
    end
    APB -->|控制和状态| CDC["tn_bridge"]
    S3 -->|CPU 读写| CDC
    subgraph fast["54 MHz"]
        NPU["TinyNPU · 22 个操作码"] --> DMA["读队列和写 FIFO"]
        DMA --> MEM["AHB / DMA 仲裁"]
        MEM --> BL4["BL4 SDRAM 控制器"]
    end
    CDC -->|寄存器| NPU
    CDC -->|数据| MEM
    BL4 <--> RAM["8 MiB 共享 SDRAM"]
```

一次推理的控制流程如下。

1. [编译器](npu/v1/npu_toolchain_zh.md)把受支持的 ONNX 静态图转换为 64 B 描述符、量化记录和权重。固件按包内指定的布局准备输入。
2. Ibex 写入输入和指令，在 `0x40005000` 下设置列表地址与条数并启动。指令表位于 `[0x30750000, 0x30760000)`，首地址须按 64 B 对齐，一次最多 1,024 条。
3. 前端每次用一个 16 字 DMA 请求取一条指令。执行器检查形状和地址后调度卷积、窗口、路由、逐元素或归约通路。卷积部分和采用 30 位，偏置和逐通道量化在阵列外完成。
4. 写队列排空后才可上报完成。CPU 轮询状态并读取计数，软件超时后仍需确认 DMA 已停止，才能复用缓冲。

设计细节见[数据通路](npu/v1/npu_design_zh.md)、[指令集](npu/v1/npu_isa_zh.md)和[上板步骤](npu/v1/npu_usage_zh.md)。

## 03　从 OBI 请求到 APB 写入

以 `uart_putc('Z')` 为例。BSP 先轮询 `UART_STATUS[1]`。发送器空闲后，CPU 向 `0x40000000` 写入 `0x0000005A`。下图假设前一笔传输已经完成，且外设始终就绪。

![图 3　写 UART_DATA 时的地址相位、数据相位和等待周期](figures/apb-write.svg)

### 谁在什么时刻接收请求

1. **仲裁与授予。** [obi_to_ahb_adapter.sv](../rtl/interconnect/obi_to_ahb_adapter.sv) 在同时请求时选数据端口。地址被阻塞时锁定当前请求方。正常授权 `gnt` 对应地址被接受，`rvalid` 对应数据相位完成。读数据和错误按保存的端口归属返回。
2. **地址与数据分离。** AHB 采用单次 NONSEQ 和 IDLE，`HBURST=000`、`HPROT=0011`。从设备仅在 `HSEL && HTRANS[1] && HREADY` 时接受地址。互连在 `HREADY` 有效时保存选中端口，数据相位按 `sel_q` 选择响应。
3. **桥接。** [ahb_to_apb_bridge.sv](../rtl/interconnect/ahb_to_apb_bridge.sv) 在 SETUP 直接使用 HWDATA，随后锁存。ACCESS 保持地址、片选和写数据。若 PREADY 为 0 就继续等待。基础 XIP 构建中四个外设的 PREADY 均为 1，正常访问包含两个 AHB 等待周期。NPU 寄存器读写需要等待跨时钟域应答。
4. **完成或报错。** 正常进入 RESPONSE。PSLVERR、无效外设块、非法宽度或对齐错误触发两周期 ERROR，第一拍 HRESP=1、HREADY=0，第二拍二者均为 1。未映射的 AHB 地址由默认从设备同样处理。

读请求对齐到 32 位，由 CPU 选择字节。写请求通过字节使能推导 HSIZE 和地址低位。无法表示为单个对齐字节、半字或字的写掩码会在适配器内报错，不发起总线写入。

## 04　地址空间与片内存储

以下均为 CPU 可见的字节地址，区间含首尾。设备按小端 32 位访问。硬件地址定义在 [soc_pkg.sv](../rtl/soc_pkg.sv)，固件共享基址在 [soc_map.h](../sdk/include/soc_map.h)。XIP 窗口另由硬件宏和链接脚本共同定义。

| 起始地址 | 结束地址 | 容量 | 端口和语义 |
|---|---|---|---|
| `0x00000000` | `0x00007FFF` | 32 KiB | S0，Boot ROM，只读，复位取指在 +0x80 |
| `0x10000000` | `0x103FFFFF` | 4 MiB | S0，定义 `TANG_XIP` 时映射 U2 上半区，只读 |
| `0x20000000` | `0x20006FFF` | 28 KiB | S1，可执行 SRAM，串口应用、数据和任务栈 |
| `0x20007000` | `0x20007FFF` | 4 KiB | S1，由链接和下载协议留给 ROM 的数据与栈 |
| `0x30000000` | `0x307FFFFF` | 8 MiB | S3，SDRAM 和 NPU 构建，CPU 与 DMA 共享 |
| `0x40000000` | `0x40000FFF` | 4 KiB | S2，UART |
| `0x40001000` | `0x40001FFF` | 4 KiB | S2，排针 SPI 主机 |
| `0x40002000` | `0x40002FFF` | 4 KiB | S2，GPIO |
| `0x40003000` | `0x40003FFF` | 4 KiB | S2，机器定时器 |
| `0x40004000` | `0x40004FFF` | 预留 | `SYSCTRL_BASE` 仅有常量，未实例化，访问会报错 |
| `0x40005000` | `0x40005FFF` | 4 KiB | S2，NPU 构建的 TinyNPU 控制、计数与当前描述符 |

`0x4xxxxxxx` 进入 APB 桥，基础配置选择四个 4 KiB 块。NPU 构建增加第五个块。普通外设会对非法寄存器访问报告 PSLVERR。TinyNPU 对保留地址返回零，忽略不支持的写入，详见[寄存器定义](npu/v1/npu_config_zh.md)。SRAM 的 28+4 KiB 分界是软件约定，没有硬件隔离。

### ROM、SRAM 与 XIP 的不同等待行为

- [ahb_rom.sv](../rtl/memory/ahb_rom.sv) 使用 `$readmemh` 载入每行一字的镜像。同步读在下一数据相位返回，零附加等待。写操作返回 ERROR。32 KiB 是地址容量，本次只有 243 个初始化字。
- [ahb_sram.sv](../rtl/memory/ahb_sram.sv) 将存储拆成四条 8 位通道。写地址和选通先锁存，在数据相位提交。同一字的紧邻读可转发刚写入的字节，未更新的通道沿用存储读值。复位清控制状态，不逐字清 SRAM。
- XIP 与 Boot ROM 共用 S0。命中 S0 后使用地址位 28 区分目标，`xip_q` 只在总线就绪时更新。读 Flash 时保持响应归属，防止下一个地址提前改变返回数据。

### 中断接线

| 来源 | Ibex 接口 | mcause | 向量槽与处理方式 |
|---|---|---|---|
| 机器定时器 | `irq_timer_i` | `0x80000007` | 基址 +0x1C，FreeRTOS 节拍 |
| UART | `irq_fast_i[0]` | `0x80000010` | 基址 +0x40，硬件已接，SDK 示例轮询 |
| 机器模式 ECALL | 同步异常 | `0x0000000B` | 基址 +0，内核主动让出 CPU |

软件中断、外部中断和 NMI 输入固定为低。工程没有 PLIC，UART 和定时器的电平中断由各自外设条件消除。

## 05　UART 与 SPI 寄存器

本节与下一节的偏移均为十六进制，例如 +10 表示基址加 0x10。推荐使用对齐的 `volatile uint32_t` 访问。桥为写传输生成 `PSTRB`，读时为零。复位值是 BSP 写入前的硬件值。

### UART　0x40000000

| 偏移 / 名称 | 访问 / 复位 | 位域与副作用 |
|---|---|---|
| `+00 DATA` | R/W · 0 | [7:0] 写入 TX，读取 RX。读清 RX_VALID 和 RX_OVERFLOW。同拍收到的新字节保留有效。 |
| `+04 STATUS` | R · 0x02 | [0] RX_VALID，[1] TX_EMPTY，[2] TX_FULL，[3] RX_OVERFLOW。写忽略。 |
| `+08 CTRL` | R/W · 0x03 | [0] TX_EN，[1] RX_EN，[2] TX_IRQ_EN，[3] RX_IRQ_EN。SDK 默认仅开收发。 |
| `+0C BAUD` | R/W · 234 | [15:0] 分频计数装载值。主机使用 115200、8N1、无流控。 |

[apb_uart.sv](../rtl/peripherals/apb_uart.sv) 通过两级触发器同步 RX，半位处复核起始位，停止位为低时丢弃该帧。计数器从 234 减到 0 后重载，相邻 TX 数据位相隔 **235 个系统周期**，计算波特率约 114894，较主机标称值低约 0.27%。

接收侧只有一个数据寄存器。新字节覆盖未读字节时置溢出标志。TX 忙或启动请求尚未消化时再写有效数据字节，会返回 PSLVERR。中断条件是 `TX_IRQ_EN && TX_EMPTY` 或 `RX_IRQ_EN && RX_VALID`。开启 TX 空中断后要及时填数据或关中断。

### 排针 SPI　0x40001000

| 偏移 / 名称 | 访问 / 复位 | 位域与副作用 |
|---|---|---|
| `+00 CR` | R/W · 0 | [0] EN，[1] CPHA，[2] CPOL，[3] LSB_FIRST，[11:4] DIV，[12] AUTO_CS |
| `+04 SR` | R · 0x02 | [0] BUSY，[1] TX_EMPTY，[2] TX_FULL，其他位读零 |
| `+08 TXDATA` | R/W · 0 | [7:0]。开启 EN 后写低字节发起一次传输，忙时写入报错。 |
| `+0C RXDATA` | R · 0 | [7:0]，BUSY 返回 0 后读取最近完成的字节 |
| `+10 CS` | R/W · 0xFF | [7:0] 低有效。板级只引出 CS0。自动片选在忙时输出 0xFE，空闲时恢复 CS。 |

[apb_spi.sv](../rtl/peripherals/apb_spi.sv) 每字节锁存配置，传输中改 CR 在下一字节生效。时钟为 `27 MHz / [2 × (DIV + 1)]`，例如 DIV=26 得 500 kHz。**此 SPI 连接排针，不能通过这些寄存器读写 U2。**

## 06　GPIO、定时器与板级连接

### GPIO　0x40002000

| 偏移 / 名称 | 访问 / 复位 | 位域与行为 |
|---|---|---|
| `+00 OUT` | R/W · 0x3F | [5:0] 输出锁存值，低电平点亮。`led_write(1)` 写入 0x3E，只点亮 LED0。 |
| `+04 IN` | R · 实时 | [1] 是同步后的 S2，[0] 是系统 `rst_n`。S1 用于复位，不能当作普通输入读取。 |
| `+08 DIR` | R/W · 0x3F | [5:0] 为输出使能。0 将对应 LED 驱到熄灭电平，1 允许 OUT 控制。 |

[apb_gpio.sv](../rtl/peripherals/apb_gpio.sv) 使用 `OUT | ~DIR` 驱动 LED。OUT 与 DIR 只接受第 0 个字节通道。BSP 的 `led_write(mask)` 把位值 1 解释为点亮，为硬件做了一次取反。

### 机器定时器　0x40003000

| 偏移 / 名称 | 访问 / 复位 | 位域与行为 |
|---|---|---|
| `+00 / +04 MTIME` | R/W · 0 | 低 32 位在前，高 32 位在后。EN=1 时每个 27 MHz 时钟递增 1。 |
| `+08 / +0C MTIMECMP` | R/W · 全 1 | 64 位截止值。计数达到或超过该值后请求中断。 |
| `+10 CTRL` | R/W · 0 | [0] EN 可写，[1] IRQ 只读。`IRQ = EN && MTIME >= MTIMECMP`。 |

[apb_timer.sv](../rtl/peripherals/apb_timer.sv) 允许按字节写。RV32 读取计数器时先读高、再读低、再读高，若两次高位不同则重试。更新比较值时可先将低字写全 1，再写高字和最终低字。FreeRTOS 运行后由移植层管理比较值，应用不得同时重编程它。

### 引脚与复位

| 用途 | FPGA 管脚 | 从 FPGA 看 |
|---|---|---|
| 27 MHz、S1、S2 | 4、88、87 | 输入。两键高有效。S1 异步触发复位，两级同步释放。S2 两级同步，无专门消抖。 |
| LED[0..5] | 15、16、17、18、19、20 | 输出，低有效 |
| UART TX / RX | 69 / 70 | TX 接 BL616 RX，RX 接 BL616 TX |
| 排针 SPI | SCK 73、MOSI 74、MISO 71、CS0# 72 | MISO 为输入，其余为输出 |
| U2 Flash | CLK 59、CS# 60、DI 61、DO 62、WP# 57、HOLD# 63 | DO 为输入，WP# 与 HOLD# 置高，见第 7 节 |

上电计数器等待 65536 拍，约 2.43 ms，随后由两级寄存器释放复位。S1 不重装 FPGA 位流。21 个用户 I/O 来自 [板卡约束](../fpga/tangnano20k.cst) 和 [Flash 约束](../fpga/flash.cst)，[时钟约束](../fpga/tangnano20k.sdc) 为 37.037 ns。

## 07　XIP 取指与 Flash 物理地址

**应用的 CPU 入口是 0x10000100，对应 U2 偏移 0x400100。** 部署带头的 `xip.img` 时目标偏移是 `0x400000`。地址窗口是工程的分区约定，不能据此推断板上已有数据可以覆盖。

![图 4　8 MiB Flash 的物理分区和 CPU 映射](figures/xip-map.svg)

### 一次 32 位读取

1. [ahb_flash_xip.sv](../rtl/memory/ahb_flash_xip.sv) 接受读请求后拉低 CS#，使 HREADYOUT 无效。物理地址等于 `0x400000 + (CPU 地址 - 0x10000000)`，读时清零最低两位。
2. SPI 模式 0，SCK 为系统时钟的二分频。依次发出 `03h`、24 位物理地址，不加 dummy 位。下降沿改变发送位，上升沿采样返回位。
3. 连续接收四个字节，最低地址的字节放在 `HRDATA[7:0]`，完成后释放片选。写请求只产生两周期 ERROR，控制器不发送写使能、擦除或编程指令。
4. 一字共 64 个 SCK 周期，线上约 4.74 μs，尚未计入总线交接。没有缓存和连续读取优化。取指、读常量和外设请求共享主端口，因此不要用 SRAM 下的实测吞吐估算 XIP 性能。

### 板卡依据

[Sipeed 原理图](https://dl.sipeed.com/shareURL/TANG/Nano_20K/2_Schematic) 的 3921/3922 与 3923 版均将六条线接到上述引脚。3923 的 U2 标注 XT25F64FWOIGT。U2 端 CLK、CS#、DI、DO、WP#、HOLD# 分别是 6、1、5、2、3、7 脚。Gowin 通过 `-use_mspi_as_gpio 1` 在配置后释放 MSPI 管脚。本机参考 PDF 存在 `E:\fpga\schematics`。

## 08　从复位到应用入口

Ibex 的 `boot_addr_i` 固定为零，复位 PC 为 `0x80`。[crt0.S](../sdk/boot/crt0.S) 的 `reset_entry` 跳到 ROM 的 `_start`，初始化 gp、sp，将 .data 复制到 SRAM 高端并清 .bss，然后进入 [sdk/boot/main.c](../sdk/boot/main.c)。

![图 5　S2 选择、镜像校验、UART 回退与应用交接](figures/boot.svg)

### 两个构建开关必须配套

- **硬件 `TANG_XIP`** 由 [xip_config.sv](../rtl/fpga/xip_config.sv) 定义。它启用存储窗口和 U2 引脚，并选择 `sdk/out/boot.hex` 初始化片内 ROM。
- **ROM 软件 `SDK_BOOT`** 在 `make boot` 时定义。S2 未按下时，ROM 检查 XIP 镜像。S2 按下、镜像无效或 CRC 失败时进入串口等待。失败重试回到帧扫描，未必再次打印 BOOT。
- 默认 `fpga/build.tcl` 构建使用 `sdk/out/firmware.hex`，运行上游自测程序。看到 `IBEX PASS` 时要检查是否用了这条构建路径。无 CPU 的硬件自测主机则输出 `SOC PASS`。

### XIP1 头格式

`0x00` 是四个 ASCII 字节 `XIP1`，小端值 `0x31504958`。`0x04` 为 32 位载荷长度，`0x08` 为 32 位载荷 CRC。`0x0C–0xFF` 填 0xFF。长度必须在 1 到 `0x3FFF00` 之间。ROM 校验的范围仅为载荷，入口固定在头部之后。生成逻辑见 [pack.py](../sdk/pack.py)。

## 09　UART 下载协议

下载脚本使用 Windows 串口。WSL 负责编译和组帧，无需将 USB 转交给 WSL。图中蓝色由主机发出，绿色由 ROM 发出，紫色代表应用已经运行。

![图 6　ROM、主机和应用的串口交互](figures/uart-frame.svg)

### 帧布局与确认

| 位置 | 长度 | 规则 |
|---|---|---|
| 0x00 | 4 B | `BOOT`，按小端读取为 `0x544F4F42`。主机请求不含回车换行。 |
| 0x04 | 4 B | 加载地址，4 字节对齐，默认 `0x20000000` |
| 0x08 | 4 B | 非零补齐长度，4 的倍数。整个区间须落在低 28 KiB SRAM 内。 |
| 0x0C | 4 B | 入口地址，2 字节对齐且落在载荷内。SDK 默认等于加载地址。 |
| 0x10 | N B | 收到 A 后发送，末尾用零补齐。示例 N=3968。 |
| 0x10 + N | 4 B | 对补齐后载荷计算 CRC-32，按小端发送。示例为 `0x1AEF1972`。 |

[boot_send.py](../sdk/tools/boot_send.py) 生成 `sram.frame`，共 N+20 字节。[download.ps1](../sdk/download.ps1) 分两次发送。ROM 等待魔数时无超时，帧内相邻字节默认超时约 100 ms。`E2` 表示加载范围或长度非法，`E3` 表示入口非法，`T` 表示帧内超时或帧头读取失败，`C` 表示载荷接收溢出或 CRC 不符。

**K 只确认载荷完整。** ROM 随后关闭中断和定时器，保留 UART 收发，执行 `fence.i` 后跳转。要判断应用是否正常，还要检查启动行、回显和周期心跳。CRC 不提供固件身份认证。

## 10　应用链接、向量与栈

串口版和 XIP 版共用 [start.S](../sdk/bsp/start.S)、[app.ld.S](../sdk/bsp/app.ld.S) 与 C 源码。链接脚本经预处理选择代码区域。下表来自当前三个 ELF 的符号表，范围以末端不包含的方式表示。函数和段位置可能随编译改变。

| 符号 | Boot ROM | SRAM 应用 | XIP 应用 |
|---|---|---|---|
| `_start` | `0x00000084` | `0x20000000` | `0x10000100` |
| 向量表基址 | `0x00000000` | `0x20000100` | `0x10000200` |
| `main` | `0x0000033E` | `0x2000031C` | `0x1000041C` |
| `_sidata` 初值来源 | `0x000003C8` | `0x20000F70` | `0x10001070` |
| `_sdata` | `0x20007000` | `0x20000F70` | `0x20000000` |
| `_edata` / `_sbss` | `0x20007004` | `0x20000F80` | `0x20000010` |
| `_ebss` | `0x20007034` | `0x20001FC4` | `0x20001054` |
| `_stack_top` | `0x20007838` | `0x20007000` | `0x20007000` |

### CPU 交接后执行的动作

1. 应用关闭全局中断并清 mie，设置 gp 和向低地址增长的主栈 sp。将 256 字节对齐的向量表基址与 1 按位或后写入 mtvec，启用向量模式。
2. 32 个向量槽都用 4 字节跳转指向 `freertos_risc_v_trap_handler`。槽 0 处理同步异常，槽 7 接机器定时器，槽 16 保留 UART 快速中断入口。
3. SRAM 版的 .data 已在最终位置。XIP 版从 Flash 复制 .data 到 SRAM。两者都清除 .bss 后调用 `main`。链接器检查主栈至少还剩 1 KiB。任务栈和 ISR 栈以静态数组单独分配。
4. `board_init()` 打开串口收发、使能六个 LED 并启动 MTIME。创建任务后进入调度器。创建失败、调度器返回或栈溢出钩子会进入 `board_panic()`。

### 当前构建的内存预算

| 目标 | text | data | bss | 解释 |
|---|---:|---:|---:|---|
| boot.elf | 968 B | 4 B | 2100 B | boot.bin 为 972 B，bss 统计含 ROM 栈预留 |
| sram.elf | 3952 B | 16 B | 4164 B | 静态占用 8132 B，低 28 KiB 中余 20540 B，含主栈可用空间 |
| xip.elf | 3952 B | 16 B | 4164 B | SRAM 静态占用 4180 B。Flash 镜像含头共 4224 B。 |

以上是链接布局，不代表运行时栈峰值。统一使用 `rv32imc`、`ilp32`、`-mstrict-align` 和 `-Os`，链接时移除未引用段。

## 11　FreeRTOS 软件分层与调度

[FreeRTOSConfig.h](../sdk/include/FreeRTOSConfig.h) 选择抢占式调度、4 个优先级、静态内存和 32 位节拍。硬件 MTIME 产生系统节拍，软件定时器服务和动态堆未启用。

![图 7　任务、FreeRTOS 内核、移植层与硬件的调用关系](figures/freertos.svg)

### 从一次定时中断追到 LED

1. [port.c](../third_party/FreeRTOS-Kernel/portable/GCC/RISC-V/port.c) 按 `27000000 / 100 = 270000` 个时钟设置下一次 MTIMECMP。计数到达时 Ibex 收到机器定时器中断。
2. [portASM.S](../third_party/FreeRTOS-Kernel/portable/GCC/RISC-V/portASM.S) 保存当前任务上下文，切换到 ISR 栈，更新比较值并调用 `xTaskIncrementTick`。需要抢占时调用 `vTaskSwitchContext`。主动让出处理器走 ECALL 路径。
3. 每到 25 个节拍，优先级 2 的 `heartbeat` 从延时中恢复，更新 LED、增加 `steps` 并再次 `vTaskDelay`。优先级 1 的 `console` 轮询 UART，在 steps 增加至少 4 后打印一次 `tick`。这是约一秒一次的应用心跳，内核节拍为 10 ms。

### 任务和驱动的边界

[main.c](../sdk/app/main.c) 为两个应用任务各留 256 个 32 位栈字，即各 1024 B。ISR 栈 1024 B，Idle 栈 640 B。console 不阻塞，空闲任务通常没有运行机会。共享计数器为单写者，应用扩展到多写者时应引入同步机制。

[board.c](../sdk/bsp/board.c) 提供 `uart_putc`、`uart_puts`、`uart_getc` 和 `led_write`。发送为忙等，接收为空返回 -1。当前 UART 未启用中断。若改为中断接收，需先实现移植层的应用中断处理和缓冲策略，避免进入默认弱处理函数的停机循环。

## 12　构建依赖与下载入口

硬件、串口应用、XIP 应用各有一个交付文件。`boot.hex` 在综合时装入 FPGA 内部 ROM，后续串口下载只替换片上 SRAM 中的应用。

![图 8　构建输入、输出和目标位置](figures/build.svg)

### 日常开发

在 Windows PowerShell 中执行。脚本默认使用 COM27，替换 USB 插口后先确认串口号，并关闭占用串口或 JTAG 的工具。

```powershell
cd E:\fpga\tangnano20k-ahb-apb-soc\sdk
.\build.cmd
.\download.ps1 -Port COM27 -LoadFpga -Test
```

- **第一次从源码构建或修改 RTL、约束、Boot ROM**　先执行 `.\fpga-build.ps1` 生成位流，再执行上面的下载命令。`-LoadFpga` 使用已有位流，不会自动综合。脚本依赖 `Ubuntu2204`、WSL 下的 `~/fpga-tools/rv-gcc10/usr` 以及工程旁的 Gowin 教育版。
- **只改应用**　按住 S2，按下并释放 S1，随后松开 S2。执行 `.\download.ps1 -Port COM27` 自动构建并发送。`-Test` 会发送 Z，适用于本例。若删掉了源文件或修改编译参数，先执行 `.\build.cmd clean`。
- **更改 XIP 应用**　`.\build.cmd` 会重建 `out/xip.img`。串口脚本只发送 `sram.frame`。当前工程没有 UART 写 Flash 命令。不要把 .img 当作 .fs 文件使用。

### 工具链入口

[Makefile](../sdk/Makefile) 编译 `app/*.c`、BSP、FreeRTOS 的 tasks、list、queue 及 GCC RISC-V 移植层。`bsp/runtime.c` 只提供基本内存和字符串函数。完整构建说明见 [SDK README](../sdk/README.md)。

## 13　验证结果与故障定位

### NPU 整机实现

Gowin Education V1.9.11.03 的 [NPU 实现](../evaluation/npu/reports/npu_p6_resources.csv)包含 CPU、32 KiB CPU SRAM、XIP、BL4 和加速器。整机占用 19,064 Logic、6,817 个寄存器、46/46 BSRAM 和 18.75 DSP。54/27 MHz 约束下最小建立、保持裕量分别为 +0.105 和 +0.256 ns。`clk_27m_d` 仍有 PR1014 通用布线警告。

### 基础 XIP 构建的历史快照

| 检查 | 结果 | 证据与边界 |
|---|---|---|
| Gowin 实现 | V1.9.11.03 Education，GW2AR-18C | 实现报告使用合并后的 `tangnano20k_xip.cst` |
| 逻辑与寄存器 | Logic 5941 / 20736，寄存器 2476 / 15750 | 5776 LUT、165 ALU。寄存器含 4 个 I/O FF |
| 块 RAM 与引脚 | BSRAM 17 / 46，I/O 21 / 66 | 21 个引脚全部核对，含 6 个 U2 管脚 |
| 时序 | 约束 27 MHz，估算 Fmax 37.371 MHz | Setup / Hold 最差裕量 +10.279 / +0.227 ns，TNS 均为 0 |
| 原版路径回归 | 21 组通过，0 失败，0 跳过 | 总线、外设、断言、Ibex 固件与故障测试。XIP 扩展另测。 |
| UART 实板 | 3968 B，CRC 通过，回显 Z 和连续 tick | JTAG ID `0x0000081B`，操作 17，COM27，未写 U2 |
| XIP 有效镜像仿真 | 91013 次 SPI 读，86948 次 XIP 取指 | 看到 `FreeRTOS V11.3.3 xip`，定时器唤醒 LED 任务 |
| XIP 坏镜像仿真 | 3971 次 SPI 读，0 次 XIP 取指 | 改坏载荷首字节后返回 BOOT，镜像未执行 |

**时序边界**　Gowin 报 PR1014，4 脚的时钟使用普通布线。当前 SDC 只约束系统时钟。报告中的 Fmax 是本次工具估计，未覆盖 U2 的板外建立保持时间。实板 UART 成功不能替代真实 Flash 的启动测试。

### 怎样复核

```powershell
# 从 SoC 根目录运行
.\sdk\fpga-build.ps1 -CheckOnly
wsl -d Ubuntu2204 -- bash dv/run_xip.sh
```

```bash
# 在 WSL 中，从 SoC 根目录运行原版路径回归
source ~/fpga-tools/oss-cad-suite/environment
export PATH="$HOME/fpga-tools/rv-gcc10/usr/bin:$PATH"
bash dv/run_regression.sh
```

[引脚和时序检查](../sdk/fpga-build.ps1) 读取 `fpga/xip/impl/pnr/tangnano20k_xip.rpt.txt` 和 `tangnano20k_xip_tr_content.html`。[XIP 测试台](../dv/tb_xip.sv) 在引脚级模拟 SPI Flash，监视实际取指和 UART。测试条件绑定示例启动串、版本和灯序，改动示例时要同步修改测试断言。

当前资料快照以本机文件为准。默认构建工程的报告在 `fpga/build`，与 `fpga/xip` 下的结果不能混用。

## 14　调试与二次开发索引

### 遇到问题时从哪里查

| 现象 | 最先检查 | 下一步 |
|---|---|---|
| 没有 BOOT | 端口、115200 8N1、位流是否为 XIP 版 | 有效 XIP 会直接启动。按住 S2 跨过一次 S1 复位，重新进入下载。检查综合日志有无 ROM 缺失警告 EX3988。 |
| 有 BOOT 无 A | 16 字节帧头是否完整、区间是否越界 | 主机应先发头，等 A 后再发数据。查 E2、E3、T 及串口占用。 |
| 有 A 无 K | 字节超时、溢出和补齐后 CRC | 主机与 ROM 都要覆盖末尾补齐的零字节。重新进入 BOOT 后再发。 |
| 有 K 无启动行 | SRAM 入口和镜像类型 | 检查 `sram.elf` 的 _start、向量、gp/sp 与 .bss。XIP 二进制不能当 SRAM 镜像。 |
| 启动后没有 tick | 先确认 console 仍能回显 | 查 `TIMER_CTRL`、MTIME、MTIMECMP、mie 和 mtvec 槽 7，再查 steps 是否递增。 |
| 访问外设后停机 | 对齐、寄存器范围、发送器忙 | 波形中先查 PSLVERR、HRESP，再查 mcause 和 mepc。非 ECALL 的同步异常可进入默认处理循环。 |
| XIP 总回退 | U2 片选、SCK、MOSI、MISO | 首次应读物理偏移 0x400000，返回 `58 49 50 31`。先核对头、长度、CRC 与 S2，再查取指。 |

### 修改时需要一起检查的文件

- **增加 APB 外设**　先在 `rtl/soc_pkg.sv` 与 `sdk/include/soc_map.h` 定义基址，再改桥的合法块、PSEL 和返回多路选择，接入 `soc_top.sv`。更新 Tcl 与仿真文件表，补充 PSTRB、地址越界、等待和错误响应测试。
- **改系统频率**　同时检查 SDC、UART 复位分频、BSP、Boot ROM 超时、FreeRTOS 时钟宏、SPI 分频与仿真位周期。评估外部 Flash 的时序余量。
- **改镜像布局**　同步核对 `sdk/boot/link.ld`、`sdk/boot/main.c`、`sdk/bsp/app.ld.S`、`sdk/pack.py`、`sdk/tools/boot_send.py`、XIP 地址译码与测试台。改 Boot ROM 后要重新生成位流。
- **跟踪波形**　从 `u_soc.cpu_haddr / cpu_htrans / cpu_hready / cpu_hresp` 定位传输，再看 `u_ahb_interconnect.sel_q`、`xip_q`、`u_bridge.state`、`psel_uart`、`irq_timer`。这些是 RTL 仿真路径，综合后名称可能改变。

### 版本和依据

[上游 SoC](https://github.com/Alphonsusadt/tangnano20k-ahb-apb-soc/tree/fd6b957a9511e79ffd7066b3b2262125d176b139) 基线 fd6b957，Apache-2.0。本地扩展包含 Flash XIP、ROM 回退、FreeRTOS SDK 和验证脚本。[FreeRTOS Kernel](https://github.com/FreeRTOS/FreeRTOS-Kernel/tree/89592801dd8b73329a7583719b7e3567b50910e5) 版本 V11.3.3，MIT。板卡资料见 [Sipeed Tang Nano 20K](https://wiki.sipeed.com/hardware/en/tang/tang-nano-20k/nano-20k.html) 和 [官方原理图目录](https://dl.sipeed.com/shareURL/TANG/Nano_20K/2_Schematic)。

## 15　从 RTL 到 FPGA 位流

**当前 Ibex SoC 由 Windows 上的 Gowin EDA V1.9.11.03 Education 生成位流。** WSL 提供 Boot ROM 镜像和仿真环境。编辑器可用 VS Code 或 Gowin FPGA Designer，命令行构建无需先打开 IDE。

![图 9　RTL、Boot ROM 和约束如何生成 FPGA 配置位流](figures/toolchain.svg)

### 构建 NPU 位流

从仓库根目录执行 `.\sdk\fpga-build.ps1 -Npu`，生成 `fpga/npu/impl/pnr/tangnano20k_npu.fs`。用 `.\sdk\fpga-build.ps1 -Npu -CheckOnly` 可重复检查资源、时序和引脚。编译器统一生成 TinyNPU v1 模型包，按 `manifest.json` 的 `format` 选择纯 NPU 指令表或 CPU/NPU 混合计划。

### 从 PowerShell 构建基础 XIP 版本

```powershell
cd E:\fpga\tangnano20k-ahb-apb-soc\sdk
.\fpga-build.ps1
```

1. [fpga-build.ps1](../sdk/fpga-build.ps1) 先运行 `build.cmd boot`。WSL 中的 RISC-V GCC 将 `sdk/boot/crt0.S` 和 `sdk/boot/main.c` 按 `sdk/boot/link.ld` 链接。objcopy 提取 Boot ROM 二进制，随后按每行一个小端 32 位字生成 `sdk/out/boot.hex`。
2. 脚本进入 `fpga/xip`，调用 `gw_sh.exe ../build_xip.tcl`，日志写入 `build.log`。本机工具根目录为 `E:\fpga\Gowin_V1.9.11.03_Education_x64`，Tcl 解释器位于其 `IDE\bin` 子目录。
3. [build_xip.tcl](../fpga/build_xip.tcl) 设 `xip=1`，再加载 [build.tcl](../fpga/build.tcl)。后者选择 `fpga_top`、SystemVerilog 2017 和 GW2AR-LV18QN88C8/I7 版本 C，启用 MSPI 管脚复用，合并 CST、载入 SDC 并执行 `run all`。
4. GowinSynthesis 把 RTL 映射到 FPGA 资源。布局布线工具读取网表和约束，生成时序、引脚及资源报告和位流。脚本检查新位流的时间戳、ROM 加载日志、21 个管脚和时钟裕量。

**构建与下载分开执行。** 只检查已有结果用 `.\fpga-build.ps1 -CheckOnly`。要在已连接的板上临时配置 FPGA 并加载示例应用，使用第 12 节的 `download.ps1 -LoadFpga -Test`。该命令会替换当前运行的电路。

## 16　产物识别与工具链选择

### 选对文件

Gowin 的 XIP 构建目录是 `fpga/xip/impl/`。下表前五行的路径相对此目录。名字中的 `xip` 表示该电路包含 XIP 控制器，应用镜像仍需单独部署。

| 文件 | 内容 | 使用方式 |
|---|---|---|
| `gwsynthesis/tangnano20k_xip.vg` | 综合网表 | 布局布线的输入，排查综合结果时查看 |
| `pnr/tangnano20k_xip.fs` | 文本形式的 FPGA 配置位流 | 当前脚本传给 Gowin Programmer 的文件 |
| `pnr/tangnano20k_xip.bin` | 二进制 FPGA 配置位流 | 本次构建为 907,418 B，无需手工转换 |
| `pnr/tangnano20k_xip.rpt.txt` 和 `.pin.html` | 资源、布局与管脚 | 检查逻辑用量、实际管脚和约束是否生效 |
| `pnr/tangnano20k_xip.tr.html` | 时序报告入口 | 连同对应的 `_tr_content.html` 查看 |
| `sdk/out/sram.bin` | RISC-V 可执行载荷 | 由下载工具加帧头和 CRC，发送到 CPU SRAM |
| `sdk/out/xip.bin` 与 `xip.img` | 链接到 Flash 窗口的应用和带头镜像 | 带头镜像规划在 U2 偏移 0x400000 |

本次构建的 `.fs` 去掉注释与换行后有 7,259,344 个数据位。按每 8 位高位在前打包，结果与同名 `.bin` 逐字节相同。该结论针对本次构建。**FPGA 的 .bin 和 SDK 的 .bin 目标不同，不可互换。**

### 已验证的路径与可选工具

| 阶段 | 当前 SoC | 本机开源 FPGA 工具 |
|---|---|---|
| 逻辑综合 | GowinSynthesis | Yosys，`synth_gowin -family gw2a` |
| 布局布线与时序 | Gowin Place & Route、STA | nextpnr-himbaechel |
| 配置位流 | Gowin 位流生成 | Apicula 的 `gowin_pack` |
| JTAG 下载 | `Programmer\bin\programmer_cli.exe`，操作 17 | openFPGALoader，已安装，WSL 直通未实测 |

工程用 WSL 的 Icarus Verilog 做总线和外设测试，用 Verilator 5.055 做 Ibex 联合仿真。固件编译使用 `riscv64-unknown-elf-gcc` 10.2.0 与 binutils 2.35.1。这些工具与 Windows 上的 Gowin 综合流程配合使用。

**本机验证范围**　`E:\fpga\build.sh` 使用开源工具编译过 LED 工程。当前 Ibex SoC 的 FPGA 实现和 SRAM 下载已用 Gowin 完成。若要切换到全开源实现，还需验证 SystemVerilog 支持、ROM 初始化、MSPI 复用、引脚约束和时序。
