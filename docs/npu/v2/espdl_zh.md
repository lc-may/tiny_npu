# ESP-DL 模型移植到 TinyNPU v2

> 本页保留 `914cbef` 的 31 份模型基线。后续优化、COCO-320 新增支持和无 XIP 板测见 [P0](espdl_p0_zh.md)、[P1](espdl_p1_zh.md)、[P2](espdl_p2_zh.md)。

以 [Espressif ESP-DL 的固定提交](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models) 为基准。扫描 20 个组件，17 个含有模型文件，合计 55 份、120,969,232 字节。按具体文件计数，同一个网络的 P4 和 S3 导出分别验证。

**31 份完整转换并通过 C Model、BL4 RTL DV 和 FPGA 实板三端验证，24 份未能完整转换。** [实板记录与逐模型性能](espdl_board_zh.md)包含周期、输出校验和计时基准。 实板使用 Tang Nano 20K，Gowin Programmer 只配置 SRAM，再由 COM27 加载固件、指令和权重。结果表中具有 UART 原始记录和回读哈希的 `PASS` 表示完成三端验收。

| 范围 | 文件 | 结果 |
|---|---:|---|
| ESPDet Pico 猫、狗、手、人脸 | 14 | 224×224 八份、416×416 六份 |
| 手势分类、ImageNet MobileNetV2 | 4 | 11 类、1,000 类 |
| MSR 和 MNP 两阶段人脸检测 | 4 | 分别验证各模型，MNP 用独立裁剪 |
| MBF 和 MFN 人脸特征、OSNet 行人重识别 | 6 | 每份输出 512 维 |
| 行人检测 Pico | 2 | 6 个输出头 |
| PP-OCRv6 文字识别 INT8 | 1 | 6 个物理分片，合成 40×6906 输出 |
| PP-OCRv6 检测 INT8 | 1 | 首层输出 2,166,784 B，跨块归约与末段插零超过单次执行的存储限制 |
| COCO YOLO11 检测、姿态、分割 | 10 | 动态矩阵乘法与浮点注意力路径 |
| YOLO26、LT-DETRv2、PP-OCRv6 INT16、DOAnet、声纹 TDNN | 13 | 涉及 INT16、宽累加或有状态执行 |

[受阻模型单独分析](espdl_rtl_zh.md)按文件列出首个失败位置以外的约束，区分编译器可分解的部分和需要硬件支持的部分。本轮未修改 RTL。分类依据是保留原分辨率、原参数和输入输出协议，编译一个可提交的纯 NPU 图。未用 CPU 跑缺失算子或用缩小的网络替代。

## 如何核对结果

- [源文件清单](../../../evaluation/npu/v2/reports/espdl_inventory.csv)列出 55 份二进制的 SHA-256、图结构、量化类型和输入输出。源图均未内嵌测试向量。
- [逐文件验证](../../../evaluation/npu/v2/reports/espdl_results.csv)保存转换状态、首个拒绝原因、示例来源、裁剪、输入哈希、指令和参数字节、各头误差、DV 周期和硬件字段。
- [公开指标原表](../../../evaluation/npu/v2/reports/espdl_public.csv)保留 85 条配置的来源、预处理、模型时间、后处理、数据集与指标范围。详见[取数方法](espdl_public_zh.md)。
- [逐配置计时对照](../../../evaluation/npu/v2/reports/espdl_compare.csv)把同一包与公开平台、线程设置逐行关联。不得把 S31 的公开时间当作另一份 TinyNPU 测试。
- [任务结果对照](espdl_samples_zh.md)和[样例数据](../../../evaluation/npu/v2/reports/espdl_semantics.csv)包含分类、特征、检测最高分点及 OCR 文本。
- [逐指令周期](../../../evaluation/npu/v2/reports/espdl_dv_profile.csv)含 4,673 条执行指令和 31 个 END，记录源张量、物理形状及周期。每个模型各行合计等于对应 DV 周期。以 `__tn2_` 开头的名称为编译器中间值。

每份包使用一份上游图片或其裁剪。C Model 逐步与按 TinyNPU 舍入规则执行的 NumPy 原图核对，覆盖 3,381 个可对应到原图的步骤和所有最终输出。DV 按指令检查 C 模型产生的物理张量，共 165,631,900 B，同时核对状态、指令数和读写计数。最终输出含填充共 610,760 B，剔除填充和合并分片后共 514,730 个 INT8 码。板端状态、DMA 计数、全部输出数据、来源哈希与运行记录均已核对。各组 UART 数据传输无 CRC 重试。

另跑一遍按 ESP 舍入规则的 NumPy 原图。S3 的 15 份样例共 119,245 码相同。P4 的 16 份样例有 314,916 / 395,485 码不同，最大绝对差 66。4 个分类样例的 Top-1 均一致，OCR 的 40 个时间步有 38 个首选类别一致，CTC 解码均为“示例分区B”。这里只能说明单样例相符程度，无法复现官方数据集准确率或 mAP，也未实测 ESP 芯片输出。

## 实板性能与读法

本轮每份模型实测 1 次。FPGA 累计 578,215,835 周期，DV 累计 578,216,764 周期。单模型最大相对周期偏差 0.00785%。时间取自 54 MHz NPU 计数器，包含取指与执行，排除主机预处理、UART 上传、输出回读和后处理。与官方对应配置的 `model` 时间比较，倍数大于 1 表示 TinyNPU 实板耗时较长。

| 文件对应平台及模型 | RTL DV 周期 | FPGA 周期 | FPGA ms | ESP 官方 ms | 倍数 |
|---|---:|---:|---:|---:|---:|
| P4 猫检测 224 | 8,092,762 | 8,092,407 | 149.859 | 45.4 | 3.301 |
| P4 猫检测 416 | 30,757,842 | 30,757,840 | 569.590 | 174.1 | 3.272 |
| P4 手势 | 3,163,481 | 3,163,476 | 58.583 | 23.8 | 2.461 |
| P4 行人检测 | 7,172,733 | 7,172,170 | 132.818 | 45.9 | 2.894 |
| P4 OCR 识别 | 19,333,662 | 19,333,632 | 358.030 | 77.6 | 4.614 |
| P4 MFN 人脸特征 | 42,222,674 | 42,222,688 | 781.902 | 81.5 | 9.594 |
| S3 手势 | 3,138,201 | 3,138,215 | 58.115 | 69.2 | 0.840 |
| S3 ImageNet 多核 | 21,691,887 | 21,692,114 | 401.706 | 389.7 | 1.031 |
| S3 ImageNet 单核 | 21,691,887 | 21,692,114 | 401.706 | 437.9 | 0.917 |

可关联 49 条官方配置。按配置等权计算，TinyNPU 相对于 P4 的实测耗时中位比为 3.301 倍（17 行），相对于 S3 为 1.273 倍（16 行），相对于 S31 为 1.925 倍（16 行）。其中 3 条短于官方时间，分别是 S3 手势、MSR 和单核 ImageNet。每行的 `fpga_us`、`tiny_over_esp` 来自实板，`dv_us_at_54mhz`、`dv_over_esp_at_54mhz` 只作仿真换算。

按 DV 总周期加权，PW 占 29.45%，DW 占 18.03%，Concat 占 9.69%。模型间差异较大，P4 ImageNet 的 PW 与 DW 合计 85.29%，P4 MFN 的 CLIP、ADD、EW 合计 57.43%，P4 OCR 的 LUT 占 34.32%。人脸模型可优先评估通道 PReLU 融合，OCR 可评估在写回阶段查表。两者都要重新核对舍入与饱和顺序。

## 实现要点

[转换器](../../../tools/tinynpu/v2/espdl/compiler.py)读取未加密单模型 EDL1/EDL2，重排 ESP SIMD 分块权重为 OC4，保留逐通道指数、偏置与表值，输出 TinyNPU v2.0 指令。后缀可以是 `.espdl` 或 `.dl`，实际以文件头为准。仅支持对应的 ESP32-P4/S3 导出布局。

- 416 检测与 OCR 首层采用 2×2 空间到通道重排，3×3 步长 2 改为匹配相位的 2×2 步长 1。固件和加载检查允许 v2 上传完整 A 槽，V1 保持原上限。
- 按最后一次读取分配 A、B、C 和十个 64 KiB 槽。空间紧张时将跨层特征分成两个 SLICE，在下次读取前 CONCAT。MBF 与 ImageNet 的第二参数区避开 C 槽最高使用位置。
- 斜率不超过 1 且指数相同的 PReLU 用逐通道 DW 和 Max，其他情况分开正负支后再相加。MBF 把 CHW 转置吸收到全连接权重里，改用 3×3 卷积并提取中心结果。
- 大窗口均值分组执行稀疏 DENSE，缩放后只舍入一次。编译时枚举全整数和范围核验乘子。S3 的 MAC 用 Q31 高位舍入，P4 的 MAC 保持硬件半数远离零，独立重新量化查表按原平台舍入。
- OCR 的两个常数 MatMul 按输出列分块执行 PW，保留先饱和再广播加偏置的次序。末层分成 5×1,280 和 506，末片物理补到 508。恢复输出时逐时间步合并，不能直接拼接整片字节。

## 复现

以下命令用于基线提交 `914cbef`。当前分支请采用 [P2 复现步骤](espdl_p2_zh.md)，分别保留早期和当前的编译包及实板记录。

[单文件用法和输出包结构](../../../tools/tinynpu/v2/espdl/README.md)适用于自己的模型。完整批次在仓库根目录用 Linux 或 WSL 执行，使用 Python 3.10 以上、NumPy、Pillow、C11 编译器、Git 和 Verilator。已有本轮工作目录时跳过下载与生成，运行 `--all --check` 在临时目录重编译并核对全部包。

```bash
git clone --filter=blob:none --no-checkout https://github.com/espressif/esp-dl.git work/espdl/upstream
git -C work/espdl/upstream sparse-checkout set models examples esp-dl/vision esp-dl/fbs_loader
git -C work/espdl/upstream checkout --detach 11edaa0007937e5a5173cc5d16f1caf828111c52
python -m pip install -r tools/tinynpu/v2/espdl/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -B -m tools.tinynpu.v2.espdl.inventory
python -B -m evaluation.npu.v2.espdl.public --check
python -B -m tools.tinynpu.v2.espdl.selftest --upstream work/espdl/upstream
python -B -m dv.npu.v2.espdl --all
python -B -m dv.npu.v2.espdl --all --check
python -B -m evaluation.npu.v2.espdl.semantics --check
TN_SIM_JOBS=2 bash dv/npu/v2/run.sh v2_ed_q224 v2_ed_qsmall v2_ed_qocr v2_ed_q416 v2_ed_qlarge
python3 -B -m evaluation.npu.v2.espdl.compare
```

每个包写入 `work/espdl/packages/<target>_<model>/`。另外在 `work/p1/v2_ed_q*/` 写入分组的加载计划、C 参考和 DV 文件。只含拒绝记录的 `v2_ed_unsupported` 不下板。未加密模型、权重及构建产物保留在本地工作目录。

已完成上述 DV 后，Windows PowerShell 使用下列命令对五个可执行分组运行 SRAM 下载、UART 全输出回读和报告核对。脚本每次使用新的运行标签，要求单个 GW2AR-18C 和匹配的 v2 位流。加 `-DVOnly` 只检查仿真与生成对照表。省略 `-ResumeAfterDV` 会重新启动 DV。

```powershell
.\dv\npu\v2\espdl_regression.ps1 -ResumeAfterDV -Port COM27
```

每组测试均保留输入与仿真签名、UART 日志、位流和固件哈希。全部通过后可用 `python3 -B -m evaluation.npu.v2.espdl.compare --require-complete --check` 严格复查。

本轮记录标签为 `ed04`。重跑时使用新的标签替换它。下列命令从实板原始字节重新解码样例并核对语义结果，再分别打包转换器、模型和验证资料。导出目录默认是 `work/espdl/release/`，可用 `--out` 指定新目录。每份 ZIP 都附带 SHA-256 校验文件。

```bash
python -B -m evaluation.npu.v2.espdl.semantics --board-tag ed04 --check
python3 -B -m evaluation.npu.v2.espdl.export converter
python3 -B -m evaluation.npu.v2.espdl.export packages
python3 -B -m evaluation.npu.v2.espdl.export verification
```
