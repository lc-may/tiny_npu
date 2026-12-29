# TinyNPU P0 数据复用与 DMA 优化

[文档总览](npu_index_zh.md) · [硬件配置](npu_config_zh.md) · [C11 模型](npu_c_model_zh.md) · [验证指南](npu_verification_zh.md)

使用 `-P2 p0` 构建完整配置。Tang Nano 20K 已同时运行全部优化，NPU 和 SDRAM 工作在 54 MHz，INT8 卷积理论峰值为 32 MAC/周期。P0 支持 20 个操作码，采用 TinyNPU v1 描述符、量化、寄存器和 SDRAM 布局。

## 1. 实板结果

四个公开视觉模型各使用同一个固定样本 `FudanPed00001`，每个构建各跑两次。表中时间为从取首条描述符到完成最后一条指令的 NPU 周期均值除以 54,000，不含 UART、主机预处理与 CPU 运行时间。

| 模型 | NPU 平均周期 | NPU 耗时 (ms) | DMA 读字数 | DMA 写字数 |
| --- | ---: | ---: | ---: | ---: |
| Visual Wake Words | 1,113,736.5 | 20.625 | 137,019 | 57,954 |
| ResNet8 | 1,420,810 | 26.311 | 176,961 | 30,230 |
| MobileNetV2 | 33,615,994.5 | 622.518 | 3,396,509 | 1,670,670 |
| EfficientNet-Lite0 | 38,884,215.5 | 720.078 | 3,975,830 | 1,737,772 |

[P0 串口记录](../evaluation/npu/reports/npu_p0_public_uart.txt)包含位流哈希、指令包、输入、权重和输出 CRC。实板回读与 C 参考逐字节一致。不同刷新相位可能造成几拍偏差。单张输入用于性能回归，不代表数据集精度或端到端耗时。[U55-32 对比](npu_vs_u55_32_zh.md)现采用 [P3 五算子优化](npu_p3_stream_zh.md)后的实板结果。

### 资源和时序

Gowin 对 GW2AR-LV18QN88C8/I7 **整套 SoC** 的布局布线结果如下。

| 项目 | P0 | 器件容量或目标 |
| --- | ---: | ---: |
| Logic | 17,225 | 20,736 |
| Register | 6,773 | 15,915 |
| CLS | 9,589 | 10,368 |
| BSRAM | 44 | 46 |
| DSP | 20 | 24 |
| NPU 域估算 Fmax | 56.988 MHz | 54 MHz |
| 最小 setup 裕量 | +0.971 ns | ≥ 0 ns |
| 最小 hold 裕量 | +0.256 ns | ≥ 0 ns |

CPU 域估算 Fmax 为 31.504 MHz，目标 27 MHz。工具仍报告 `PR1014`，`clk_27m_d` 按约束使用通用布线。本次时序通过，后续布线需复查时钟偏斜与裕量。实测位流 SHA-256 为 `7ab6c3135035964eddf80aeec1079b9e4485f50ec4d97cb9bec66b711fd84d54`。位流与临时编译文件保存在本地。

## 2. 设计与宏开关

[构建脚本](../fpga/build.tcl)先加入 [full_pipe 配置](../rtl/fpga/p2_full_pipe_config.sv)，再加入 [P0 配置](../rtl/fpga/p2_p0_config.sv)。FPGA 可在后一个文件中逐项开关。仿真时可通过 `TN_P0` 传入逗号分隔的选项。

| RTL 宏 | 仿真选项 | 改动 |
| --- | --- | --- |
| `TN_P0_TILE` | `tile` | 扩大激活分块，宽 DENSE3 在多个输出通道组之间复用输入窗口 |
| `TN_P0_FAST` | `fast` | 每条描述符一次读 16 字，GAP 每行一次跨距读，减少请求和等待状态切换 |
| `TN_P0_WRITE` | `write` | 写请求入队后继续执行，后续读及完成状态等待队列排空 |
| `TN_P0_CHAIN` | `chain` | 允许同页写请求共用已激活的 SDRAM 行，在 NPU 构建中与 `write` 一起使用 |

### 激活复用

[执行器](../rtl/npu/tn_engine.sv)和[操作数缓存](../rtl/npu/tn_operand_cache.sv)复用已有 4 个 2,048 × 32 位激活存储库。对 `144 ≤ Cin ≤ 452` 且 `Cout ≥ 8` 的 DENSE3，每个分块先收集 3×3 输入窗口，再遍历全部 OC4（每组 4 个输出通道）。输入窗口只取一次，代价是每块重读各组权重和量化参数。单个 OC4 或 `Cin > 452` 的宽卷积继续走原有分段路径。

每组权重长 `K = 9 × Cin` 字。已有两库合计可存 4,096 字，扩宽索引后支持的最大对齐 K 为 4,068。单次 DMA 长度为 11 位，K 超过 2,047 时拆成 2,044 字和余量。PW 和较小的 DENSE3 也使用加深的分块。每像素仅 1 字的 PW 保留 1,024 字深度，避免 13 位像素计数器在 8,192 处回绕。

例如 16×16、Cin=Cout=256 的 3×3 卷积，每个窗口占 576 字，每库容纳 3 个窗口，每块处理 12 个像素。共 22 块，遍历 64 个 OC4。流式 RTL 共读 3,396,352 字，写 16,384 字。RTL 和实板均记录了 **12,177,459 周期**，54 MHz 下约为 225.51 ms。此例为独立的合成单算子，整网耗时还取决于其他层和中间张量的访问开销。

### 取指、GAP 和写回

[指令前端](../rtl/npu/op_dispatch.sv)一次请求后按序接收 16 字，全部收齐后检查描述符。GAP 对每个通道组使用长度为输入宽度、跨距为 `C/4` 字的行请求。两项均保持原先的有效读字数。DMA 计数器只统计张量、参数等执行期访问，不含取指。

[DMA 接口](../rtl/npu/apb_tiny_npu.sv)最多容纳两笔排队写及控制器内一笔写。写入队时锁存地址与数据，主执行器可直接推进，路由单元下一拍收到入队确认。读请求、指令完成和报错均等待所有写真正结束。同一拍完成上一笔并接收下一笔时，未完成数保持正确。

[SDRAM 仲裁](../rtl/memory/ahb_sdram.sv)与[控制器生成脚本](../fpga/prepare_sdram.py)保持 BL=1，同一 bank、同一行内可以隔一拍写下一列。最多串接 32 字。换页、队列断流、CPU 请求待处理或刷新到期时结束该组，最后一字执行自动预充电并保留写恢复时间。独立引脚仿真中，连续供给 2,048 个写字需要 4,436 拍，在 54 MHz 下等效 99.722 MB/s。这是控制器连续流测试，实际算子常被计算或后续读打断。

## 3. 正确性与复现

[42 组 P0 结果](../evaluation/npu/reports/npu_p0_board.csv)覆盖 20 个操作码、K=2,016/2,052/4,068、单 OC4 回退、末尾不满块、跨距 GAP 和 128 条指令的检测图。C 与流式 RTL 的 172 个张量共 3,281,220 字节一致。另有错误注入检查第二组量化参数非法时，第一块已提交的 12 个写字仍正确可见。[P0 实板](../evaluation/npu/reports/npu_p0_board.csv)回读 126,796 字节，42 组输出及 DMA 读写字数均匹配。[UART 日志](../evaluation/npu/reports/npu_p0_uart.txt)含位流和固件哈希。检测图中间缓冲会被复用，板端只回读最后三个检测头。

在仓库根目录的 Linux 或 WSL 环境运行。工具依赖见[验证指南](npu_verification_zh.md)。启用 `tile` 时 C 模型选择 `TN_MODEL_P0_TILE`，以匹配分块顺序、出错时的已写范围与 DMA 字数。其他开关只影响节拍，可用 `TN_MODEL_FULL_PIPE`。

```bash
bash dv/run_sdram.sh
TN_P2=p0 TN_STREAM=1 bash dv/run_tn_model.sh --rtl
```

单项实验可用 `TN_P2=p0 TN_P0=tile bash dv/run_tn_model.sh --rtl` 或 `TN_P2=p0 TN_P0=write,chain bash dv/run_tn_model.sh --rtl`。这些实验也写入 `work/p1/tn_model_p0`，板测完整配置前应重新运行完整 P0 命令。省略 `--rtl` 可单独验证 C。

在 PowerShell 中运行下列命令，将端口替换为实际串口。下载会替换 FPGA 的 SRAM 配置并覆盖测试用 SDRAM，Flash 保持不变。

```powershell
.\sdk\fpga-build.ps1 -P2 p0
.\sdk\fpga-build.ps1 -P2 p0 -CheckOnly
.\sdk\yolo-board.ps1 -P2 p0 -Suite tn_model_p0 -Port COM27
```

回到 WSL 核验板端数据。

```bash
TN_P2=p0 python3 -B -m dv.tn_model_vectors --board
```

### 复现四个公开模型

按 [SDK 应用说明](../sdk/app/u55_models/README.md)准备 Python 虚拟环境，将 `PYTHON` 指向它的解释器，准备好模型与图片。以下命令只选每个模型的第一张图进入 P0 仿真与板测。

```bash
bash sdk/app/u55_models/run.sh fetch
"$PYTHON" -B sdk/app/u55_models/tools/public_board.py --prepare --out work/p1/p0_public
export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1
export TN_P1=full TN_P2=p0 TN_PACKED=1 TN_DUMP_TENSORS=1 TN_DUMP_SDRAM=0 TN_HYBRID=0
bash dv/run_npu.sh work/p1/p0_public/{vww,resnet8,mbv2,lite0}__FudanPed00001.cmd
python3 -B dv/p0_compare.py --prepare-public
```

在 PowerShell 使用同一份位流运行两轮。

```powershell
.\sdk\yolo-board.ps1 -P2 p0 -Suite p0_first -Repeat 2 -Port COM27
```

在 WSL 运行 `python3 -B dv/p0_compare.py --public-board`，检查 FPGA 输出、状态和 DMA 计数。表中的周期均值取 `p0_mean_cycles`，毫秒数按 54 MHz 折算。
