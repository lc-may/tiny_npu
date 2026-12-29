# TinyNPU P1.1～P1.4 访存优化

[文档总览](npu_index_zh.md) · [P0 板测](npu_p0_zh.md) · [配置手册](npu_config_zh.md) · [与 U55-32 对比](npu_vs_u55_32_zh.md) · [逐项 RTL 结果](../evaluation/npu/reports/npu_p1_memory_rtl.csv)

Tang Nano 20K 使用 **`-P2 p1`** 构建。这个配置保留 Ibex、Flash XIP、20 个操作码和 32 路 INT8 MAC。CPU 为 27 MHz，NPU 和 SDRAM 为 54 MHz。原有 `-P1 full` 等参数仍然用于选择算子集合。

**实板验收**　Tang Nano 20K 经 COM27 和 JTAG 临时加载 P1 位流，Flash 保持不变。[47 组指令](../evaluation/npu/reports/npu_p1_memory_board.csv)全部通过，回读的 128,052 字节、指令索引和 DMA 读写字数与 C 模型一致。实板周期与流式 RTL 的最大绝对差为 35 拍。位流和固件 SHA-256、上传 CRC、输出回读及 FreeRTOS 心跳见[串口记录](../evaluation/npu/reports/npu_p1_memory_uart.txt)。

## 性能与适用范围

四个公开网络使用同一个固定样本 `FudanPed00001`，对比[此前的 P0 板测](../evaluation/npu/reports/npu_p0_public_board.csv)与[本次 P1 板测](../evaluation/npu/reports/npu_p1_memory_public_board.csv)。两版各运行两轮，表中为平均实板周期和按 54 MHz 折算的耗时。统计区间从取首条指令到末条指令结束，排除模型上传、预处理和 CPU 开销。降幅为 `1 − P1 周期 / P0 周期`。

| 模型 | P0 实板周期 | P1 实板周期 | P0 耗时 | P1 耗时 | 降幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visual Wake Words | 1,113,736.5 | 952,643 | 20.625 ms | 17.642 ms | 14.46% |
| ResNet8 | 1,420,810 | 1,122,482 | 26.311 ms | 20.787 ms | 21.00% |
| MobileNetV2 | 33,615,994.5 | 30,946,916 | 622.518 ms | 573.091 ms | 7.94% |
| EfficientNet-Lite0 | 38,884,215.5 | 34,018,192.5 | 720.078 ms | 629.967 ms | 12.51% |

P1 的 8 次推理共回读 4,040 字节，均与整数参考逐字节一致。每次实板周期与对应的流式 RTL 相差不超过 26 拍。已核对 P0、P1 的指令、输入和权重 CRC，详见[公开模型串口日志](../evaluation/npu/reports/npu_p1_memory_public_uart.txt)。单个样本用于性能回归，无法据此推断数据集精度。

对比 [P0 实板记录](../evaluation/npu/reports/npu_p0_board.csv)和 [P1 实板记录](../evaluation/npu/reports/npu_p1_memory_board.csv)，42 组共用回归中 31 组更快，11 组更慢。16×16、Cin=Cout=256 的 DENSE3 从 12,177,459 拍降至 8,972,274 拍，减少 26.32%。独立 ADD 和逐元素 MUL 分别减少 43.85% 和 40.74%。有效 DMA 字数保持一致，宽卷积跨分块的权重重读仍然存在。

短读、零散写和大跨距访问经常用不满 4 拍。控制器还需处理突发尾部、写恢复及预充电。实板 UP2、CONCAT 及 320 通道 GAP 的周期分别增加 5.94%、5.22% 和 2.78%。小用例的周期会受刷新相位影响。例如 MAX5 实板多用 4 拍，仿真少用 3 拍。[流式 RTL 对照](../evaluation/npu/reports/npu_p1_memory_rtl.csv)中 32 组更快，10 组更慢，另有 5 组 P1 专项用例。

## 实现

[构建入口](../fpga/build_p2_p1.tcl)依次启用 `full_pipe`、`p0` 和 [p1 配置](../rtl/fpga/p2_p1_config.sv)。`TN_MEM_BL4` 选择物理控制器，`TN_MEM_DMA` 选择请求合并、预取和队列。回退到 `-P2 p0` 可恢复原有 BL=1 控制器。

### P1.1 原生 BL4

[GW2AR 数据手册 §2.2.1](https://cdn.gowinsemi.com.cn/DS226E.pdf#page=14)列出了封装内 SDR SDRAM 的突发模式。新 [SDRAM 控制器](../rtl/memory/tn_sdram_bl4.sv)设置模式寄存器为 `0x022`，使用顺序 BL4、CAS=2 和突发写。连续且对齐的 4 字仅发一个 READ 或 WRITE 命令。列命令间至少隔一拍，数据可以逐拍传输。

- 非对齐首字按实际列发命令，遇到四字边界切换到下一个地址，避免把块内回卷当成连续数据。跨距访问会中断旧突发。DQM 屏蔽多余拍，AHB 仍支持字节和半字写。
- [AHB 仲裁器](../rtl/memory/ahb_sdram.sv)把逻辑读拆为同 bank 同行的片段，每段最多 32 个有效字。跨行后重新激活，CPU 和刷新可在片段之间得到端口。最后一拍后显式预充电，写入预留完整尾部和恢复时间。
- 独立引脚仿真中，连续写 2,048 字从 4,436 拍降至 2,567 拍，约 **172.3 MB/s**。从列 251 开始连续读 1,280 字从 2,751 拍降至 1,541 拍，约 **179.4 MB/s**。两项为单向测试，接口理论上限仍为 216 MB/s。混合 CPU/DMA 测试的最大刷新间隔为 418 拍。

#### 实板读数据采样

首次上板时，CPU 逐字读回和上传 CRC 均通过，首条描述符取指却报 `0x204`。用递增字、交替全零全一和伪随机数据对比 CPU 读回值与 `0x40～0x7C` 中的 16 个描述符字，发现连续读时同一个字混入了下一拍的部分位。

修订版在 54 MHz 逻辑时钟**下降沿**锁存 32 位 DQ，随后在上升沿与读有效信号一起交给仲裁器。Icarus 和 Verilator 引脚模型也在采样沿前提供相应的数据。改动后在同一块板上向指令区轮流写入 4,096 条故意使用非法头的描述符，逐字比对 65,536 个字，并检查预期错误状态及零张量访问。[取指测试记录](../evaluation/npu/reports/npu_p1_memory_fetch.txt)显示 CPU 和 DMA 读回差异、状态异常均为 0。该测试覆盖单板当前工作条件。

### P1.2 短请求合并

[执行器](../rtl/npu/tn_engine.sv)将 PW 的四个连续像素合并为一次读，最长 1,280 字。四个激活库沿用原有轮转次序。末尾不足四像素时逐像素请求。独立 ADD 和 MUL 按左右输入分别合并，每路最多 8 字。按通道广播的 MUL 在通道尾拆段并回卷，标量模式用零跨距取同一字。

### P1.3 预取与双缓冲

- ADD/MUL 共享 32 字输入缓冲，两个分区各装左右输入各 8 字。预取器在几何检查通过后才启动，消费当前区时可以填充另一区。读完一对输入的末字后才能复用该区。
- 无融合残差的 PW 和采用完整窗口分块、每组权重长度 K 小于 2,048 字的 DENSE3，复用[权重缓存](../rtl/npu/tn_operand_cache.sv)的两个 2,048 字分区。当前 OC4 剩余不超过八个像素时，MAC 读当前区，DMA 向另一区装入下一组权重。切换前等待填充结束。当前组量化记录非法时不启动下一组预取。
- 带残差的 PW、超长 K 和按 tap 分段的宽卷积继续使用原有权重装载顺序。P1.5 和独立高频 SDRAM 时钟域不在本配置内。

### P1.4 DMA 队列和调度

[DMA 模块](../rtl/npu/tn_mem_dma.sv)提供 4 项读描述符队列和 8 项写 FIFO。两区的四个向量输入请求可提前排队，物理 SDRAM 端口一次执行一个数据流。写队列少于 4 字时，独立向量预取可优先于待发写。达到阈值后优先排写，同页连续写可共用一次行激活。普通读等待前序写完成，命令完成和错误返回均等待物理队列排空。执行器的写入队确认与实际读响应独立。

64 字节描述符、地址、寄存器、量化及分块规则保持兼容。C 端继续选用 `TN_MODEL_P0_TILE`。寄存器记录有效字数，不含指令抓取和物理突发的无效拍。[流式测试台](../dv/tb_tn_stream.sv)独立累计 DMA 接口握手字数并检查其与寄存器一致。

## FPGA 结果

Gowin V1.9.11.03 Education，GW2AR-LV18QN88C8/I7，完整 SoC。

| 项目 | P1 布局布线结果 | 容量或目标 |
| --- | ---: | ---: |
| Logic | 17,852 | 20,736 |
| Register | 6,801 | 15,915 |
| CLS | 9,808 | 10,368 |
| BSRAM | 45 | 46 |
| DSP | 20 | 24 |
| NPU 域估算 Fmax | 54.129 MHz | 54 MHz |
| CPU 域估算 Fmax | 35.817 MHz | 27 MHz |
| 最小 setup 裕量 | +0.044 ns | ≥ 0 ns |
| 最小 hold 裕量 | +0.256 ns | ≥ 0 ns |

仅剩一个 BSRAM。工具报告 `PR1014`，`clk_27m_d` 使用通用布线。建立时间裕量仅 0.044 ns，关键路径从执行器状态寄存器到 DMA 写队列尾指针。重新布局后要复查时序和板上连续读写。

位流保存在 `fpga/p2_p1/impl/pnr/tangnano20k_p2_p1.fs`，本次 SHA-256 为 `59a563291a67fbd9c07454b51327f4818db58d11d2f88af489b632dd82f7cce6`。位流和 `work/` 均由 Git 忽略。

## 复现与验收

在仓库根目录使用 WSL，先按[使用指南](npu_usage_zh.md)准备 Icarus Verilog、Verilator、GCC 和 Python。若安装了 OSS CAD Suite，先加载对应的环境脚本。

```bash
bash dv/run_sdram.sh
TN_P2=p0 TN_STREAM=1 bash dv/run_tn_model.sh --rtl
TN_P2=p1 TN_STREAM=1 bash dv/run_tn_model.sh --rtl
python3 -B -m dv.p1_compare > work/p1_operators.csv
```

[引脚测试](../dv/tb_sdram.sv)覆盖起始列、短尾、跨行、跨距、AHB 掩码和刷新。[队列测试](../dv/tb_tn_mem_dma.sv)注入伪随机等待，检查读写 FIFO 满、命令稳定、读写顺序及跨区预取。P1 的 47 组指令覆盖全部 20 个操作码，177 个张量共 3,282,476 字节与独立 C 模型逐字节一致。另测 PW 第二组量化错误时只提交第一组的 10 个输出字。可用 `TN_STREAM=0` 运行带可变等待的抽象 DMA 目标。该模式复用输出目录，生成周期报告前需重新运行流式测试。

公开模型先按 [P0 复现步骤](npu_p0_zh.md#复现四个公开模型)准备 `work/p1/p0_public` 并完成 P0 回放。继续使用该节的环境变量与 Python 虚拟环境，执行下列命令。两次准备使用同一组固定模型和图片，[比较程序](../dv/p1_compare.py)逐项核对输入文件、参考张量、输出和 DMA 字数。

```bash
"$PYTHON" -B sdk/app/u55_models/tools/public_board.py --prepare --out work/p1/p1_public
export TN_P2=p1
bash dv/run_npu.sh work/p1/p1_public/{vww,resnet8,mbv2,lite0}__FudanPed00001.cmd
python3 -B -m dv.p1_compare --public > work/p1_report.csv
python3 -B -m dv.p1_compare --prepare-public
```

PowerShell 下构建并检查位流。板测时连接开发板并使用实际串口。板测会临时替换 FPGA SRAM 配置、覆盖 SDRAM 测试区，Flash 内容保持不变。

```powershell
.\sdk\fpga-build.ps1 -P2 p1
.\sdk\fpga-build.ps1 -P2 p1 -CheckOnly
.\sdk\yolo-board.ps1 -P2 p1 -Suite tn_model_p1 -Port COM27
wsl.exe -d Ubuntu2204 -- env TN_P2=p1 python3 -B -m dv.tn_model_vectors --board
```

已准备四个公开模型时，可在 PowerShell 用同一位流各跑两轮，并将结果与 P0 同样本实板记录核对。

```powershell
.\sdk\yolo-board.ps1 -P2 p1 -Suite p1_first -Port COM27 -Repeat 2
wsl.exe -d Ubuntu2204 -- python3 -B -m dv.p1_compare --public-board
```
