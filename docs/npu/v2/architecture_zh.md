# TinyNPU v2 A+B 硬件架构

[指令与寄存器](isa_zh.md) · [C 模型](c_model_zh.md) · [MobileNetV2 单图跟踪](mobilenetv2_zh.md) · [布局布线报告](../../../evaluation/npu/v2/reports/v2_ab_resources.csv)

以 [Gowin v2 构建](../../../fpga/build_npu_v2.tcl)和 [DV 编译清单](../../../dv/npu/v2/run.sh)为准。A+B 表示当前包含二维搬运和双路 INT16 点积的版本。旧版也会报告 ABI `0x544e0200`，复现实验需同时核对 RTL、固件、位流和模型包。

## 从一次提交看数据流

```mermaid
flowchart LR
    CPU["Ibex 27 MHz"] --> CDC["tn_bridge"]
    CDC --> D["op_dispatch 54 MHz"]
    D -->|"512 位描述符"| E["tn_engine"]
    E --> X["tn_operand_cache"]
    X --> M["tn_mac"]
    M --> P["tn_post / tn_quant"]
    P --> E
    E <--> R["tn_route / tn_softmax"]
    E <--> G["tn_gap"]
    E <-->|"EXEC"| Q["tn_mem_dma"]
    D <-->|"取指"| Q
    Q <--> A["ahb_sdram"]
    CDC <-->|"CPU 访存"| A
    A <--> B["tn_sdram_bl4"]
    B <--> S["8 MiB SDRAM"]
```

1. [SoC](../../../rtl/soc_top.sv) 从 UART 加载固件到 CPU SRAM，v2 构建关闭 Flash XIP。CPU 将参数、输入和命令放入共享 SDRAM，调用 [`tn2_submit`](../../../sdk/npu/v2/tn2_submit.c)。[`tn_bridge`](../../../rtl/npu/v1/tn_bridge.sv) 完成跨时钟域访问。
2. [`op_dispatch`](../../../rtl/npu/v2/frontend/op_dispatch.sv) 从 64 B 对齐的命令首地址开始，每块最多取 16 字。`FETCH/DATA` 收完整块，`NEXT_WORD/ISSUE` 消费命令字。SET 更新 D1～D15，LAUNCH 写 D0，`CHECK` 判定头部和地址，`EXEC` 保持描述符稳定。
3. [`tn_engine`](../../../rtl/npu/v2/compute/tn_engine.sv) 调用共享 [`tn_geometry`](../../../rtl/npu/v1/tn_geometry.sv) 计算步距、点积长度、范围和形状。Q16 加法、动态 PW 和行扩展使用适配后的验参字段，实际运算仍读原描述符。通过检查后按算子选择下表路径。
4. [`apb_tiny_npu`](../../../rtl/npu/v2/top/apb_tiny_npu.sv) 在取指与执行之间切换同一条 DMA。执行器等队列排空后返回完成，前端才处理下一条指令。不同 LAUNCH 串行，同一次 LAUNCH 内允许取数、点积、后处理和写回重叠。

## 执行路径

| 运算 | RTL 实际工作方式 | 性能约束 |
|---|---|---|
| PW、FC | 四个像素分配到四个 X bank，按每组 4 个输出通道（OC4）扫描。每块重新装载各组参数 | 普通 PW 每块最多 `4×floor(1024/(Cin/4))` 个像素。小块和末组会有空闲通道 |
| CONV3、DW、DW5 | 空间行按窗口复用，边界填 `zx`。RGB 每个核位置分别处理两个通道和剩下的一个，DW 逐通道计算 | DW 将第二乘积置零。大窗口占用两对 bank 时分两次读像素 |
| DENSE3 | 生成窗口直接送入缓存。固定 3×3 且输入行距 ≤128 字时可用 [`tn_dense_rows`](../../../rtl/npu/v2/compute/tn_dense_rows.sv) | 固定核在 140 < Cin ≤ 224 时仍可复用展开块。超过 224 走宽通道路径。显式窗口另受 K 上限约束 |
| ADD、MUL、EW | 向量 DMA 按广播维组织两路数据，双缓冲供数 | 广播可复用一个物理读字，逻辑操作数个数与读计数不同 |
| GAP | [`tn_gap`](../../../rtl/npu/v2/compute/tn_gap.sv) 按通道归约，支持 D15 选择的倍率和除数 | 整数除法与舍入占用执行周期 |
| 池化、变形、查表 | [`tn_route`](../../../rtl/npu/v2/compute/tn_route.sv) 负责路由，[局部平均池化](../../../rtl/npu/v1/tn_pool_mean.sv) 仅统计有效采样，补边不计入除数 | UP2 对每个输出重新读输入，VALID MAXPOOL 的重叠采样也会重复读 |
| BILINEAR2 | A+B 仅将双线性插值交给 [`tn_window`](../../../rtl/npu/v1/tn_window.sv)，复用激活缓存保存两行 | 每行至多 2,047 个 NHWC4 字 |
| SOFTMAX 及扩展 | `tn_route` 中的 [`tn_softmax`](../../../rtl/npu/v2/compute/tn_softmax.sv) 处理向量或逐行归一化、MOVE_2D 和 DOT_S16 | 两路有符号 16 位乘积分别累加到 48 位，按行写出一个 32 位字。该路径与 INT8 阵列分开调度 |

### INT8 点积与写回

[`tn_mac`](../../../rtl/npu/v2/compute/tn_mac.sv) 有 4 个像素行、4 个输出通道列，每个交点最多接收两项乘积。输入减零点后为有符号 9 位，权重由 INT8 符号扩展。32 个乘法器向 16 个 30 位累加器供数。满载为每拍 32 次乘加，这个数不能直接用于估计整网时间。

- `CAPTURE` 锁存结果。`!wide_dense && !half_rows && chunk>4` 时允许提前计算下一组。无残差的 PW 或 DENSE3 在非宽路径且 `K≤1024` 时还可交替使用权重区预取下一组。
- [`tn_post`](../../../rtl/npu/v2/compute/tn_post.sv) 按像素和通道标签处理快照。[`tn_quant`](../../../rtl/npu/v2/compute/tn_quant.sv) 处理偏置、缩放和舍入。普通路径加 `zm`，融合残差先生成中间 INT8，再对两支缩放求和并加 `zy`。裁剪、激活和填充通道规则见[量化说明](quant_exact_zh.md)。
- [`tn_mem_dma`](../../../rtl/npu/v2/compute/tn_mem_dma.sv) 有 4 项读请求队列、8 项写队列和两组各 16 字的向量缓存。局部写应答允许调度器前进。只有在读写队列均空且没有正在进行的传输时，`drained` 才成立。

## 存储边界

[`tn_operand_cache`](../../../rtl/npu/v2/compute/tn_operand_cache.sv) 中激活为 4×1,024×4 B，权重为 2×1,024×4 B。另有 2 KiB 行缓存。独立 LUT、Softmax 复用权重存储，融合 LUT 复用行缓存。三块主要逻辑容量相加为 **26 KiB**。

| A+B 布局布线后 NPU 范围 | 保守计费 | 字节 |
|---|---|---:|
| BSRAM | 13 块 × 2,304 B | 29,952 |
| 分布式存储 | 102 个原语 × 8 B | 816 |
| 全部寄存器，含控制和流水 | 4,704 位 / 8 | 588 |
| **总上限** | 距 32,000 B 限值 644 B | **31,356** |

表中已包含三块主缓存。CPU SRAM 和外部 SDRAM 单独计算。权重、张量、命令和临时槽共享 8 MiB SDRAM，槽 C 的高地址会与第二常量区重叠，详细范围见 [ISA](isa_zh.md)。当前整机在 54 MHz 约束下的 setup 余量为 0.004 ns，hold 余量为 0.227 ns。320 MHz 数据仅按原周期换算。

## 怎样读计数器

成功提交时 `总周期 = 取指及译码周期 + 执行周期 + LAUNCH 数`。每个 `CHECK` 占 1 拍。`EXEC` 包括几何检查、访存等待、运算及排空。数据计数器在 `go && dma_valid && dma_ready` 时按读请求字数或单次写 1 字累加，排除命令和 CPU 访问。因而同一模型可以有相同的 DMA 字数和不同的周期。

[`ahb_sdram`](../../../rtl/memory/ahb_sdram.sv) 仲裁 CPU 和 DMA，[BL4 控制器](../../../rtl/memory/tn_sdram_bl4.sv) 驱动 SDRAM。DV 的逐步周期来自仿真探针，FPGA 给出整次提交计数，C 模型只计算数值和字数。三者如何对照见 [MobileNetV2 第 7 节](mobilenetv2_zh.md)。
