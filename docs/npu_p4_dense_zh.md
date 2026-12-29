# P4 普通 3×3 卷积优化

[文档总览](npu_index_zh.md) · [ResNet8 逐层周期](../evaluation/npu/reports/npu_p4_dense_resnet8.csv) · [视觉模型板测](../evaluation/npu/reports/npu_p4_dense_public_board.csv) · [算子板测](../evaluation/npu/reports/npu_p4_dense_compare.csv) · [103 组回归](../evaluation/npu/reports/npu_p4_dense_board.csv)

**在 Tang Nano 20K 上，ResNet8 的 NPU 推理从 20.727 ms 降至 16.859 ms，耗时减少 18.66%。** P4 针对普通 3×3 卷积（`DENSE3`，操作码 14）重新分配了最后一块 2 KiB BSRAM。P3 和 P4 都保留 Ibex、Flash XIP、32 路 INT8 MAC、BL4 SDRAM、21 个操作码和原有 64 B 描述符。RGB 首层和深度卷积各有自己的执行路径。

## 选择配置

| 用途 | FPGA 参数 | ONNX 目标 | C 模型 |
| --- | --- | --- | --- |
| 普通 3×3 卷积较多，尤其是 ResNet8 这一类网络 | `-P2 p4` | `--target p2_p4` | `TN_MODEL_P4_DENSE` |
| 频繁独立执行查表、裁剪或拼接 | `-P2 p3` | `--target p2_p3` | `TN_MODEL_P3_STREAM` |

[P4 配置](../rtl/fpga/p2_p4_config.sv)保留 P3 的交错 GAP 和最近邻放大行复用，以及 P2 的窗口池化和双线性放大。P3 的 `TN_STREAM_ROUTE` 为 LUT、CLIP 和 CONCAT 共用输入缓存。P4 关闭该选项，启用 `TN_DENSE_ROWS`，这三个算子继续在 NPU 上按通用路径执行。两种配置均保留权重 RAM 和查表常量 RAM。取数方式改变会影响 DMA 计数，建议按目标配置生成并验证部署包。

## 实板结果

所有结果来自同一块板，NPU 与 SDRAM 控制器均为 54 MHz。取指、检查、计算、访存和写队列排空计入 NPU 周期。UART 和 CPU 前后处理不计入。视觉分类和单算子各跑两次取均值，行人检测取一次回归值。P4 的图像、模型包及输出分块 CRC 已与 P3 核对。

| 负载 | P3 周期 | P4 周期 | P4 耗时 | 耗时变化 |
| --- | ---: | ---: | ---: | ---: |
| ResNet8 | 1,119,260 | 910,410 | 16.859 ms | **−18.66%** |
| 16×16，3×3，64→64 | 396,078 | 387,462 | 7.175 ms | −2.18% |
| 16×16，3×3，256→256 | 8,972,276.5 | 7,345,882 | 136.035 ms | **−18.13%** |
| VWW | 945,732 | 945,730 | 17.514 ms | <0.01% |
| MobileNetV2 | 30,914,132.5 | 30,914,139.5 | 572.484 ms | <0.01% |
| EfficientNet-Lite0 | 33,984,689 | 33,984,691.5 | 629.346 ms | <0.01% |
| ped035 行人检测，合成输入 | 11,550,384 | 11,704,058 | 216.742 ms | +1.33% |

ResNet8 两次为 910,413 和 910,407 拍，读字从 176,961 降到 85,941，减少 **51.44%**，写字仍为 30,230。按原图 12,501,632 个 MAC 计算，有效吞吐为 **13.73 MAC/周期**，占 32 MAC/周期峰值的 42.9%。与 [Vela 5.3.0 的 U55-32 High End 估算](npu_vs_u55_32_zh.md#33-resnet8-的时间花在哪里) 705,230 拍相比，周期比从 1.59 降至 **1.29**。U55-32 一侧未做芯片实测，两侧频率与内存配置不同。

### 复用输入缓存的代价

下表为同一套 1×16×16×16 INT8 单算子输入。拼接使用两路输入。查表与裁剪仅统计独立指令，卷积内部融合的裁剪不走该路径。

| 算子 | P3 板测周期 | P4 板测周期 | P4 / P3 |
| --- | ---: | ---: | ---: |
| ReLU6（CLIP） | 3,364.5 | 16,578 | 4.93× |
| Hard Swish（LUT） | 7,530.5 | 25,403.5 | 3.37× |
| 通道拼接 | 8,699 | 33,125 | 3.81× |
| GAP | 1,452 | 1,452 | 1.00× |
| 最近邻 2 倍放大 | 17,862 | 17,851 | 1.00× |

四个视觉分类网络均未使用前三项。ped035 有 11 次拼接，P4 的三路检测头仍与 C 模型一致，但整网耗时上升。Hard Swish 板测均值比流式 RTL 的 25,129 拍多 274.5 拍，表中采用实板结果。各项证据见 [P3 对照记录](../evaluation/npu/reports/npu_p3_stream_compare.csv)、[P4 板测原始记录](../evaluation/npu/reports/npu_p4_dense_uart.txt)和 [P4 视觉串口记录](../evaluation/npu/reports/npu_p4_dense_public_uart.txt)。

## 三处硬件改动

### 1. 短行按行读取

[行缓存](../rtl/npu/tn_dense_rows.sv)对按空间分块的 DENSE3 生效。输入行距 `W × (Cin / 4) ≤ 128` 个 32 位字时，一块 512×32 位 RAM 分成四个环形槽，每次使用窗口覆盖的最多三行。行号低两位选择槽，在相邻列和相邻行之间复用数据。跨分块计算 OC4 时保留行缓存和当前坐标。每行发一次逻辑 DMA 请求，底层控制器仍按行边界、BL4 和刷新要求拆分。支持步长 1、2、SAME_UPPER 和原有对称补边。边界在本地填入输入零点。

每个窗口仍按 `[ky,kx,C/4]` 顺序写入原激活分块缓存，点积和量化顺序不变。下表取同一张 `FudanPed00001` 的流式 RTL 计数，指令号从 0 开始。逐层统计由仿真探针提供，板上直接测量整网。

| ResNet8 指令 | P3 周期 | P4 周期 | P4 窗口准备周期 | P4 输入读请求 / 字 |
| --- | ---: | ---: | ---: | ---: |
| 1、2，32×32，16→16 | 466,083 | 299,751 | 87,860 | 64 / 8,192 |
| 4、5，16×16，16→32、32→32 | 216,635 | 180,755 | 36,178 | 48 / 6,144 |
| 9、10，8×8，32→64、64→64 | 156,399 | 149,806 | 17,792 | 24 / 3,072 |
| **六层合计** | **839,117** | **630,312** | **141,830** | **136 / 17,408** |

六层共减少 24.88% 的周期。第一组每层的输入从 8,836 次请求、35,344 字降到 32 次请求、4,096 字。两层的点积仍各用 73,728 拍。P4 整网 RTL 为 910,423 拍，比实板均值多 13 拍。

### 2. 长行合并相邻输入点

行距超过 128 字时，[路由单元](../rtl/npu/tn_route.sv)把窗口中同一行的三个连续有效输入点合并为一个请求。需要左右补边的窗口仍按点读取并本地填零。此路径减少请求开销，读字数不变。16×16、64→64 的测试每行 256 字，主要获得这部分收益。超过分块路径容量的逐 tap 卷积继续使用原有通道分段实现。

### 3. 宽卷积提前读下一组权重

[执行器](../rtl/npu/tn_engine.sv)保留 `K < 2048` 的双缓冲。按空间分块且 `K = 9 × Cin ≥ 2048` 时，一组 OC4 权重装不进一个半区。在当前 OC4 最后至多四个空间位置的点积进行到 `k=4` 后，尝试把下一组权重的前 2,044 字读入已经用完的位置。点积每拍连续消耗两字，DMA 每拍最多返回一字。请求未获接受则按原流程装载整组。最后一组不预取，后续分段在前缀到齐后装载。

[仿真断言](../dv/tb_tn_stream.sv)检查启动条件、覆盖地址与点积读指针的距离，并核对各次物理 DMA 与引擎计数。16×16、256→256 的测试仍需读取 3,396,352 字，收益来自权重加载和计算重叠。跨空间块重复加载权重的开销仍然存在。

## 验证与 FPGA 资源

- [103 组指令](../evaluation/npu/reports/npu_p4_dense_board.csv)覆盖 21 个操作码，235 个 RTL 张量共 3,616,844 B 与 C11 模型逐字节相同。原 P3 的 83 组输入和中间结果均一致。另用带请求停顿和可变应答延迟的存储器复测 103 组，全部通过。
- [FPGA 回归](../evaluation/npu/reports/npu_p4_dense_board_uart.txt)回读 462,420 B。四个视觉网络各两次、20 组算子及五个 KWS 输入各两次，加上 103 组回归，共 161 次实板执行。回读结果和 DMA 计数均匹配。KWS 的周期列只计 NPU 段。单算子与 LiteRT 的误差见 [RTL 明细](../evaluation/npu/reports/npu_p4_dense_rtl.csv)。
- 三套板测共用位流 SHA-256 `70887a393b3852ee86b51499cd362b7a1ae415ffc522fcaea22c03dcbc0cdd5e`。SoC 使用 19,536 / 20,736 Logic、7,054 / 15,915 寄存器、10,179 / 10,368 CLS、46 / 46 BSRAM、20 / 24 DSP。
- 54 MHz NPU 域估算 Fmax 为 54.203 MHz，27 MHz CPU 域为 32.503 MHz。最小 setup / hold 裕量为 **+0.070 / +0.288 ns**。仍有 `clk_27m_d` 通用时钟布线警告 `PR1014`。建立时间裕量较小，重新布局布线后需复查时序。板测只覆盖当前板卡与工作条件。

## 复现

从仓库根目录执行。按 [SDK 说明](../sdk/app/u55_models/README.md)准备模型环境和输入，按[验证说明](npu_verification_zh.md)准备 Verilator 等工具。下列命令先跑 C 和 RTL，再核对 17 条 ResNet8 指令的分组计数。重新运行会更新工作区下对应测试目录。

```bash
export PYTHON="$HOME/fpga-tools/u55-models-app/bin/python"
bash sdk/app/u55_models/run.sh fetch
mkdir -p work/p4
TN_P2=p4 bash dv/run_tn_model.sh --rtl
"$PYTHON" -B evaluation/npu/u55/replay_u55_32.py --p4 --prepare-board > work/p4/replay.csv
"$PYTHON" -B sdk/app/u55_models/tools/public_board.py --prepare --out work/p4/vision
(
  export TN_LAYER_TRACE=1 TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
  export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1
  export TN_P1=full TN_P2=p4 TN_PACKED=1 TN_DUMP_TENSORS=1 TN_DUMP_SDRAM=0 TN_HYBRID=0
  bash dv/run_npu.sh work/p4/vision/{vww,resnet8,mbv2,lite0}__FudanPed00001.cmd
)
python3 -B -m dv.p4_compare --layers > work/p4/resnet8.csv
python3 -B -m dv.p4_compare --prepare-public
```

如需复测不定延迟存储器，可先执行 `TN_STREAM=0 TN_P2=p4 bash dv/run_tn_model.sh --rtl`，再执行上面的流式回归，以便后续统计使用 SDRAM 仿真周期。

在 PowerShell 中构建并临时加载 FPGA SRAM。以下操作覆盖 SDRAM 测试区，Flash 保持不变。按实际情况替换 COM27。

```powershell
.\sdk\fpga-build.ps1 -P2 p4
.\sdk\yolo-board.ps1 -P2 p4 -Port COM27 -Suite p4_first -Repeat 2
.\sdk\yolo-board.ps1 -P2 p4 -Port COM27 -Suite tn_model_p4
.\sdk\yolo-board.ps1 -P2 p4 -Port COM27 -Suite u55_32_p4 -Repeat 2
```

回到 WSL，核对原始回读文件、计数器和串口日志。运行结果默认保留在 `work/`，独立板测的周期受刷新相位等因素影响。

```bash
TN_P2=p4 python3 -B -m dv.tn_model_vectors --board
python3 -B -m dv.p4_compare --public-board > work/p4/public_board.csv
python3 -B -m dv.p4_compare --probes > work/p4/compare.csv
```
