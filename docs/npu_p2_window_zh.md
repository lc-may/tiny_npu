# TinyNPU P2.1～P2.4 行缓存、局部池化与双线性放大

[文档总览](npu_index_zh.md) · [描述符](npu_config_zh.md) · [P1 访存架构](npu_p1_memory_zh.md) · [实测数据](../evaluation/npu/reports/npu_p2_window_probes.csv) · [板测日志](../evaluation/npu/reports/npu_p2_window_probes_uart.txt)

Tang Nano 20K 使用 **`-P2 p2`**，对应 `TN_P2=p2` 和编译目标 `p2_p2`。该配置继承 P1 的 BL4 控制器、DMA 队列和 32 路 INT8 MAC，保留 Ibex、Flash XIP 和原 20 个操作码。新增操作码 21 为同量化域的 2 倍双线性放大。使用 `-P2 p1` 可继续构建原版本。

## 三个算子的板测

三组均使用 [固定的 TFLite 输入](../evaluation/npu/u55/probes.py)，形状为 1×16×16×16，输入 CRC32 为 `D9AF6AD5`。基线取 [P1 实板记录](../evaluation/npu/reports/npu_u55_32_p1_uart.txt)。两版 NPU 均为 54 MHz，每组各跑两次取算术平均。计数包含列表取指、几何检查、计算、读写等待及末尾排空，不含主机上传、CPU 调度和结果回读。

| 算子 | 输出 H×W×C | P1 平均周期 | P2 两次周期 | P2 平均周期 | P2 耗时 | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 倍双线性放大 | 32×32×16 | 429,915 | 26,031 / 26,055 | 26,043 | 0.4823 ms | **16.51×** |
| 2×2 AVGPOOL，步长 2 | 8×8×16 | 23,068 | 2,918 / 2,917 | 2,917.5 | 0.0540 ms | **7.91×** |
| 3×3 MAXPOOL，步长 2 | 7×7×16 | 20,573 | 2,638 / 2,597 | 2,617.5 | 0.0485 ms | **7.86×** |

| 算子 | P1 DMA 字节 | P2 读字 / 写字 | P2 DMA 字节 | 减少 | P2 流式 RTL 周期 | U55-32 High End 估算周期 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双线性放大 | 112,656 | 1,024 / 4,096 | 20,480 | 81.82% | 26,039 | 34,630 |
| 均值池化 | 5,120 | 1,024 / 256 | 5,120 | 0% | 2,917 | 3,022 |
| 最大池化 | 7,840 | 900 / 196 | 4,384 | 44.08% | 2,621 | 2,814 |

三个输出均与 P1 结果逐字节一致，[与 LiteRT 的有效元素比较](../evaluation/npu/reports/npu_p2_window_rtl.csv)为 0 LSB。DMA 字节数为 4 ×（有效读字数 + 有效写字数），不计取指和屏蔽拍。加速比为同一输入的 P1 / P2 平均周期。P2 使用通用尺寸控制和寄存后的归约通路，周期高于此前在固定尺寸原型中观察到的数值。

[U55-32 参考系统](npu_vs_u55_32_zh.md)列使用 Vela 5.3.0 的 High End 估算，未使用 U55 芯片测量。三组单算子的周期结果不能直接推断整网加速比、不同频率的芯片耗时或其他形状的表现。另一次独立的 [P2 全套算子回放](../evaluation/npu/reports/npu_u55_32_p2_rtl.csv)也覆盖了这三种窗口，输出 CRC 和 DMA 字数与本次一致。

## 快速路径

[构建入口](../fpga/build_p2_p2.tcl)在 P1 上启用 [TN_WINDOW_FAST](../rtl/fpga/p2_p2_config.sv)。[tn_engine](../rtl/npu/tn_engine.sv)锁存路径选择，几何和地址校验通过后才启动 [tn_window](../rtl/npu/tn_window.sv)。原有路由器与窗口单元互斥。输入和输出均为 NHWC4，C 是 4 的倍数，输入行距为 `W × (C / 4)` 个 32 位字。

### P2.1 行缓存和连续 DMA

复用 [tn_operand_cache](../rtl/npu/tn_operand_cache.sv) 的激活 RAM。每个 bank 存放一行，同一个列地址并行读出两行或三行，每个字含四个有符号 INT8 通道。一个有效输入行只发起一次逻辑读，SDRAM 控制器按行边界、仲裁长度和 BL4 拆分。输出按地址递增进入已有写 FIFO，写队列反压时保持地址和数据，指令完成前等待排空。

每个 bank 有 2,048 字，DMA 长度字段为 11 位，单行最多 **2,047 字**。池化还要求无补边、步长 2、指定核尺寸。超过行距或其他合法池化形状继续走 [tn_route](../rtl/npu/tn_route.sv)。使用原操作码 15 和 16 即可，无须软件设置快速路径标志。

### P2.2 2×2 均值池化

每次装入两行，通过 bank 0 和 1 同时读取一列，按通道对两列求和。四个有符号 8 位输入之和范围为 −512～508，使用 10 位累加器。对完整的和 `s` 只取整一次，结果为 `floor((s + 2 − (s < 0)) / 4)`，恰好半整数时远离零。输入和输出量化域相同，直接对原始 INT8 值求平均。此次测试不减少有效 DMA 字数，收益来自整行读取和四通道并行移位取整。

### P2.3 3×3 最大池化

bank 0 和 1 轮换保存偶数行，bank 2 保存中间奇数行。首个窗口读三行，向下移动后保留公共行并读两行。三列分别求垂直最大值，再做水平归约。VALID 的有效覆盖范围为 `(2 × Hout + 1) × (2 × Wout + 1)`。16×16 输入只需 15×15 个像素，原始行距仍按 16 列计算。

### P2.4 原生双线性放大

[SDK 枚举](../sdk/include/tiny_npu_ops.h)为 `TN_BILINEAR2`，D0 步长 1，D9 和 D12～D15 为零，输出宽高均为输入的 2 倍，通道数和量化域不变。坐标映射为 `(oy/2, ox/2)`，等价于 ONNX `asymmetric`，对应本测试的 TFLite `align_corners=false`、`half_pixel_centers=false`。偶数坐标取原值，奇数坐标取相邻点的中点，末行末列夹紧到原图。四个点求和后统一取整，不提前对水平或垂直中间结果舍入。

原生指令直接写最终张量，省去 UP2 中间图。操作码 8 保留最近邻语义。原有 `UP2 + AVGPOOL` 列表不会自动融合，需要重新生成指令。P2 对原生双线性超宽行返回错误 4，旧版对操作码 21 返回错误 2。ONNX 编译器默认仍为 `p2_full_pipe`，需显式使用 `--target p2_p2`。不支持的坐标规则或尺寸在纯 NPU 模式报错，使用混合模式时按 CPU 内核的适用范围决定能否回退。

## FPGA 与正确性

Gowin V1.9.11.03 Education，GW2AR-LV18QN88C8/I7。完整 SoC 占用 18,820 / 20,736 个 Logic、7,040 / 15,915 个寄存器、10,017 / 10,368 个 CLS、45 / 46 个 BSRAM 和 20 / 24 个 DSP。相对 P1 增加 968 个 Logic，BSRAM 和 DSP 数量不变。NPU 域估算 Fmax 56.949 MHz，CPU 域 34.758 MHz。最小 setup / hold 裕量为 +0.959 / +0.215 ns。仍有 `PR1014` 通用时钟布线警告，板测覆盖当前单板和工作条件。

本次板测位流 SHA-256 为 `be92f4597fd42e7139f7d65be83cd653a7731fa9549f6dfe3165cd60ce53b7e8`。显式标注符号扩展与常量位宽后重新综合，逐行核对两份 `.fs` 仅 `Created Time` 注释不同，配置数据和时序结果一致。

- [67 组指令](../evaluation/npu/reports/npu_p2_window_board.csv)覆盖 21 个操作码，包括 128 条指令的行人检测图。199 个 RTL 张量共 3,400,728 B 与独立 C 模型逐字节一致。实板回读 246,304 B，全部输出和 DMA 读写计数匹配。单次板测与流式 RTL 周期最大绝对差为 39 拍。
- [完整板测日志](../evaluation/npu/reports/npu_p2_window_uart.txt)记录了位流和固件哈希、输入 CRC、输出回读与 FreeRTOS 心跳。原生双线性与旧两步组合在同一条列表中写入不同输出槽并逐字节比较。
- [ONNX 测试](../tools/tinynpu/window_selftest.py)串联 AveragePool、MaxPool 和 Resize，验证 3 个输入的逐层结果，以及旧目标和 half_pixel 坐标拒绝逻辑。[ONNX 板测](../evaluation/npu/reports/npu_p2_window_onnx_uart.txt)每个输入读取 314 字、写入 109 字，最终 144 B 输出均匹配。

## 复现

在仓库根目录按[验证指南](npu_verification_zh.md)准备 WSL 或 Linux 环境。先验证 C 模型，再运行 P2 的流式 RTL。

```bash
TN_P2=p2 SANITIZE=1 bash dv/run_tn_model.sh
TN_P2=p2 TN_STREAM=1 bash dv/run_tn_model.sh --rtl
```

[编译器环境](npu_toolchain_zh.md)使用 ONNX、ONNX Runtime 和 NumPy。下方的 `python3` 指向该环境，`$PYTHON` 指向安装了 LiteRT 的 U55 评估环境。`--out` 需为新目录。环境安装方法见 [U55 评估说明](../sdk/app/u55_models/README.md)。

```bash
python3 -B -m tools.tinynpu.window_selftest --out work/p2_onnx --rtl
mkdir -p work/p1/p2_window_onnx
cp work/p2_onnx/package/{plan.json,sample_*.cmd,sample_*.cmd.rgbx,sample_*.gold} work/p1/p2_window_onnx/
"$PYTHON" -B evaluation/npu/u55/replay_u55_32.py --windows --prepare-board > work/p2_probes.csv
```

PowerShell 下按实际串口运行。以下操作临时重载 FPGA SRAM 并覆盖 SDRAM 测试区，Flash 保持不变。

```powershell
.\sdk\fpga-build.ps1 -P2 p2
.\sdk\fpga-build.ps1 -P2 p2 -CheckOnly
.\sdk\yolo-board.ps1 -P2 p2 -Suite tn_model_p2 -Port COM27
.\sdk\yolo-board.ps1 -P2 p2 -Suite u55_32_p2 -Port COM27 -Repeat 2
.\sdk\yolo-board.ps1 -P2 p2 -Suite p2_window_onnx -Port COM27
```

返回 WSL 核对输出、周期和 DMA 计数。[对比脚本](../dv/p2_compare.py)会检查两次输入上传 CRC 和归档的 P1 输出 CRC。

```bash
TN_P2=p2 python3 -B -m dv.tn_model_vectors --board
python3 -B -m dv.p2_compare > work/p2_board_compare.csv
```
