# TinyNPU P3 五算子优化

[文档总览](npu_index_zh.md) · [P3 与 U55-32 对比](npu_vs_u55_32_zh.md) · [板测对照](../evaluation/npu/reports/npu_p3_stream_compare.csv) · [流式 RTL](../evaluation/npu/reports/npu_p3_stream_rtl.csv) · [算子与 KWS 日志](../evaluation/npu/reports/npu_p3_stream_uart.txt)

按 [20 组单算子对照表](../evaluation/npu/reports/npu_p3_stream_compare.csv)中「P2 实测周期 ÷ U55-32 High End 估算周期」从大到小选取前五项。P3 是独立配置，使用 `-P2 p3`、`TN_P2=p3` 和 ONNX 目标 `p2_p3`。它继承 P2 的 21 个操作码、32 路 INT8 MAC、BL4 SDRAM 和 DMA 队列，描述符格式不变。

## 同输入复测

五组单算子的实板加速为 **2.12～4.93 倍**。本次复测的全部 20 组中，有 12 组的 P3 周期低于 Vela 估算。五组目标中，GAP 的差距最小，仅低 36 拍（2.4%），不宜据此判断实际 U55 硬件的性能排序。

| 算子 | P2 板测周期 | P3 两次板测周期 | P3 均值 | 加速比 | U55-32 估算周期 | P3 / 估算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hard Swish（LUT） | 25,130.5 | 7,535 / 7,526 | 7,530.5 | **3.34×** | 8,896 | 0.847 |
| 全局平均池化 GAP | 3,084 | 1,452 / 1,452 | 1,452 | **2.12×** | 1,488 | 0.976 |
| ReLU6（CLIP） | 16,578.5 | 3,363 / 3,366 | 3,364.5 | **4.93×** | 8,576 | 0.392 |
| 沿通道拼接 CONCAT | 33,125 | 8,697 / 8,701 | 8,699 | **3.81×** | 17,152 | 0.507 |
| 最近邻放大 2 倍 UP2 | 66,211 | 17,875 / 17,849 | 17,862 | **3.71×** | 34,526 | 0.517 |

仅最近邻放大的有效 DMA 字数减少。它从读取 4,096 字降至 1,024 字，仍写 4,096 字，读写合计从 32,768 B 降至 20,480 B，减少 **37.5%**。其他四项的收益来自请求合并、取数与计算重叠或缩短归约时间。

测试使用 16×16×16、batch=1 的 INT8 输入。CONCAT 沿通道拼接两个同形输入，最近邻放大输出为 32×32×16，GAP 输出为 1×1×16。P2 和 P3 在 Tang Nano 20K 上以 54 MHz 各运行两次，取 NPU 计数器的算术均值。计时包含取指、检查、执行、访存等待和排空，排除 UART、输入准备与 CPU 调度。加速比为 P2 周期除以 P3 周期。U55-32 列沿用相同原图的 Vela 5.3.0 High End 估算，参考时钟为 500 MHz。这里按周期比较，不能由此推断两颗芯片在各自时钟下的耗时或能效。

## 整网收益

**行人检测。** `ped035` 的 128 条描述符中有 11 次 CONCAT 和 2 次 UP2。同一合成输入各做一次实板回归，从 [P2 的 11,872,050 周期](../evaluation/npu/reports/npu_p2_window_board.csv)降至 [P3 的 11,550,384 周期](../evaluation/npu/reports/npu_p3_stream_board.csv)，即 **219.853 → 213.896 ms，减少 2.71%**。输入、参数、指令以及三个检测头的回读 CRC 一致，DMA 读字减少 3,528。计时截止到 NPU 输出，不含解码和 NMS，也没有用合成输入评估检测精度。

**KWS 混合推理。** 五个量化 MFCC 输入各两次，NPU 段的平均周期从 327,097.4 降至 320,905.6，减少 1.89%。这部分不含 Ibex 对首层输入执行的 IM2COL 和调度，不用于整网周期比。

**视觉分类网络。** 四个网络固定使用 `FudanPed00001`。下表两侧都是[流式 RTL 仿真](../evaluation/npu/reports/npu_p3_stream_vision_rtl.csv)，已核对指令、输入、权重及全部 164 个逐层输出。每个网络都只包含一条 GAP，没有其他四种目标指令。这些结果体现了单层加速对整网时间的有限影响。四个网络另在同一 P3 位流上各做了[两次板测](../evaluation/npu/reports/npu_p3_stream_public_board.csv)，共回读 4,040 B，均与整数参考一致。与 Vela 估算的对照见[整网效率](npu_vs_u55_32_zh.md#32-四个视觉模型的-fpga-实测)。

| 模型 | P2 RTL 周期 | P3 RTL 周期 | 节省 |
| --- | ---: | ---: | ---: |
| VWW | 952,643 | 945,730 | 0.726% |
| ResNet8 | 1,122,471 | 1,119,217 | 0.290% |
| MobileNetV2 | 30,946,916 | 30,914,133 | 0.106% |
| EfficientNet-Lite0 | 34,018,195 | 33,984,687 | 0.099% |

## 实现与边界

[P3 构建宏](../rtl/fpga/p2_p3_config.sv) `TN_STREAM_OPS` 启用 GAP 和最近邻优化，`TN_STREAM_ROUTE` 启用 CLIP、LUT 和 CONCAT 的分块读取。[P4](npu_p4_dense_zh.md) 只保留前者，改用普通 3×3 卷积行缓存。关掉这组扩展可直接使用 `-P2 p2`。所有优化均由原操作码选择，软件仍需检查地址跨度、通道对齐、量化域和各张量的生存期。

| 操作 | 硬件变化 | 限制与数值规则 |
| --- | --- | --- |
| Hard Swish / LUT | [路由器](../rtl/npu/tn_route.sv)一次请求 64 字共享表或 1,024 字多通道表。读取输入字时发出首个索引，随后每拍消费一字节并请求下一项 | 保留按无符号字节索引的任意 INT8 表。多表模式为 16 个通道各一张表，通道和字节顺序不变 |
| GAP | [累加器](../rtl/npu/tn_gap.sv)用四组 16×25 位分布式 RAM 保存通道和。通道数 ≤64 且输入 ≤65,535 字时，顺序读取 NHWC4，按通道组交错累加。较大规格保留跨距读 | [调度器](../rtl/npu/tn_engine.sv)把长读拆成 1,024 字分段和不超过 2,047 字的末段。累加时先减零点，最大绝对和为 224×224×255。商不超过 255，以高位初始化余数后只需 8 次迭代。半整数远离零取整后恢复零点 |
| ReLU6 / CLIP | 输入按块读取，四通道有符号并行裁剪。写 FIFO 接收结果后，块内直接取下一字 | 使用描述符中的 INT8 上下限，适用于独立的 CLIP。卷积融合激活仍由后处理单元完成 |
| CONCAT | 两路各有 256 字缓存，独立维护读取位置。输出按像素先取左输入，再取右输入 | 两路块边界可以错开，最后一块按实际剩余字数读取。输入通道可不等宽，仍需 4 对齐且量化域相同 |
| 最近邻放大 2 倍 / UP2 | [窗口单元](../rtl/npu/tn_window.sv)用激活缓存复用输入行，每个源像素在两个轴上各复制两次，跳过插值归约 | 输入行距 `W × (C/4) ≤ 2047` 字时输入只读一遍。超过上限时回到原逐字路由，输出形状和采样规则不变 |

LUT、CLIP 和 CONCAT 共用一块 512×32 位 BSRAM。一次每个输入块最多请求 256 个连续字，底层仍由控制器按行边界和 BL4 拆分。缓存消费与写队列接收各有独立握手。GAP 在每条指令的首个像素直接写入初始和，避免清空整块 RAM。C 参考模型使用 `TN_MODEL_P3_STREAM`，其中只有 UP2 的逻辑读字数随快速路径变化。

## 验证和 FPGA 资源

Gowin V1.9.11.03 Education，GW2AR-LV18QN88C8/I7，完整 SoC 保留 Ibex 和 Flash XIP。54 MHz NPU 域估算 Fmax 为 54.817 MHz，27 MHz CPU 域为 29.964 MHz。最小 setup / hold 裕量为 **+0.276 / +0.288 ns**。工具仍报告 `clk_27m_d` 通用时钟布线警告 `PR1014`。结果覆盖当前单板和工作条件。

| 资源 | P3 使用量 | 器件总量 | 剩余 |
| --- | ---: | ---: | ---: |
| Logic | 19,354 | 20,736 | 1,382 |
| 寄存器 | 6,996 | 15,915 | 8,919 |
| CLS | 10,212 | 10,368 | 156 |
| BSRAM | 46 | 46 | **0** |
| DSP | 20 | 24 | 4 |

增设 512×32 位输入缓存用掉最后一块 BSRAM。后续增加缓存需要复用已有存储或调整分配。以下三个测试组及上述视觉网络板测使用的位流 SHA-256 为 `97db17a6f97423f0704ec3430d9d26faf93f3422cee67e0ed8f72b71bd538339`。

- [83 组指令回归](../evaluation/npu/reports/npu_p3_stream_board.csv)覆盖 21 个操作码。215 个 RTL 张量共 3,545,540 B 与 C 模型逐字节一致。[实板回读](../evaluation/npu/reports/npu_p3_stream_board_uart.txt)共 391,116 B，输出和 DMA 计数均通过。用带请求停顿和可变应答延迟的仿真存储器复测也全部通过。原 P2 的 67 组回归同步通过。
- [20 个算子与 5 个 KWS 样本](../evaluation/npu/reports/npu_p3_stream_uart.txt)各执行两次。对照 P2 的 119 次上传和全部输出分块 CRC 一致。每次 NPU 实测与对应 RTL 的最大绝对周期差分别为 43 和 30 拍。五个目标算子的有效输出均与 LiteRT 完全一致。
- [ONNX 串联测试](../tools/tinynpu/stream_selftest.py)生成 CLIP → LUT → CONCAT → UP2 → GAP，3 个输入逐层匹配。[实板记录](../evaluation/npu/reports/npu_p3_stream_onnx_uart.txt)中每次读取 3,648 字、写入 3,074 字，耗时分别为 16,681、16,680 和 16,687 拍。

## 复现

在仓库根目录运行下列命令。算子回放需使用 [SDK 模型环境](../sdk/app/u55_models/README.md)，ONNX 测试需使用[工具链环境](npu_toolchain_zh.md)。`work/p1` 为沿用的测试数据路径。

```bash
mkdir -p work/p3
TN_P2=p3 bash dv/run_tn_model.sh --rtl
"$HOME/fpga-tools/u55-models-app/bin/python" -B evaluation/npu/u55/replay_u55_32.py \
  --p3 --prepare-board > work/p3/rtl.csv
python3 -B -m tools.tinynpu.stream_selftest --out work/p3/onnx --rtl
mkdir -p work/p1/p3_stream_onnx
cp work/p3/onnx/package/{plan.json,model.params,sample_*.cmd,sample_*.cmd.rgbx,sample_*.gold} work/p1/p3_stream_onnx/
```

在 PowerShell 中构建并临时加载到 FPGA SRAM。板测会覆盖 SDRAM 测试区，不写 Flash。将 COM27 替换为本机端口。

```powershell
.\sdk\fpga-build.ps1 -P2 p3
.\sdk\yolo-board.ps1 -Port COM27 -P2 p3 -Suite u55_32_p3 -Repeat 2
.\sdk\yolo-board.ps1 -Port COM27 -P2 p3 -Suite tn_model_p3
.\sdk\yolo-board.ps1 -Port COM27 -P2 p3 -Suite p3_stream_onnx
```

返回 WSL。[统计脚本](../dv/p3_compare.py)在本地模式核对原始回读，在归档模式从日志和 CSV 再生对照表。独立上板的周期可能受 SDRAM 刷新相位影响。

```bash
TN_P2=p3 python3 -B -m dv.tn_model_vectors --board
python3 -B -m dv.p3_compare --local-rtl work/p3/rtl.csv > work/p3/compare.csv
python3 -B -m dv.p3_compare | cmp - evaluation/npu/reports/npu_p3_stream_compare.csv
```

四个视觉模型的仿真可独立复现。在 SDK 模型环境中先按[原始模型说明](../sdk/app/u55_models/README.md)准备固定的模型文件。

```bash
python3 -B sdk/app/u55_models/tools/public_board.py --prepare --out work/p3/vision
(
  export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
  export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1
  export TN_P1=full TN_P2=p3 TN_PACKED=1 TN_DUMP_TENSORS=1 TN_DUMP_SDRAM=0 TN_HYBRID=0
  bash dv/run_npu.sh work/p3/vision/{vww,resnet8,mbv2,lite0}__FudanPed00001.cmd
)
python3 -B -m dv.p3_compare --vision | cmp - evaluation/npu/reports/npu_p3_stream_vision_rtl.csv
```
