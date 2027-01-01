# TinyNPU v2 计算流水与 FPGA 周期

本文保留阶段 A、B 的历史测量。当前版本见[紧凑缓存和量化](compact_zh.md)。用 `python3 -B -m dv.npu.v2.gate --archive-only` 复核阶段 B 的原始签名和板测归档，当前源码和位流的验收使用 `dv.npu.v2.compact_gate`。

[开发计划](../../../npu/md/README.md) · [逐层设计](../../../npu/md/deep/README.md) · [基线](verification_zh.md) · [功能覆盖与限制](coverage_zh.md) · [三端验收脚本](../../../dv/npu/v2/gate.py)

**原始五网的 17 份输入在 Tang Nano 20K 上各运行三次，51 次的整网计数全部低于各自的 U55-32 Deep 和 High End 估算。** 这次比较保留 P7 的图、权重、输入和输出。第 4 节另列 VWW 裁剪、ped035 的 34 张留出图与同权重 TFLite 参照。Arm 侧是 Vela 5.3.0 估算，没有 U55 芯片 PMU 计数。单层长尾、内存占用和框架数值差异仍需处理。

## 1. 原图实板数据

三个版本均使用 54 MHz NPU 时钟与 27 MHz CPU 时钟。表中除最大值外均为实板均值四舍五入到整拍，降幅按未取整的基线和最终均值计算。阶段 A 将点积和后处理重叠，阶段 B 增加跨组写回和残差流水。三次测试的原始记录分别为 [v2.0 基线](../../../evaluation/npu/v2/reports/v2_benchmark.csv)、[阶段 A](../../../evaluation/npu/v2/reports/v2_overlap_bench.csv)、[阶段 B](../../../evaluation/npu/v2/reports/v2_pipe_bench.csv)。

| 模型 | 基线 | 阶段 A | 阶段 B | B 最大值 | Deep 估算 | B / Deep | B 降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| VWW | 945,866 | 747,906 | 669,962 | 669,987 | 688,201 | 0.9735 | 29.17% |
| ResNet8 | 883,687 | 709,346 | 693,160 | 693,212 | 706,123 | 0.9816 | 21.56% |
| MobileNetV2 | 29,971,447 | 22,893,878 | 20,368,081 | 20,368,139 | 24,603,652 | 0.8278 | 32.04% |
| EfficientNet-Lite0 | 33,900,848 | 26,194,633 | 24,155,710 | 24,155,742 | 30,327,896 | 0.7965 | 28.75% |
| DS-CNN KWS | 332,839 | 252,030 | 249,520 | 249,603 | 251,647 | 0.9915 | 25.03% |

[同输入对比](../../../evaluation/npu/v2/reports/v2_pipe_bench_delta.csv)逐例核对命令、权重、输入与金标摘要、逻辑描述符、输出、频率和读写字数。五网的读写字数均未改变。NPU 计数从任务取指持续到写回排空和 END，包括 Softmax。成功任务满足 `cycles = fetch + exec + launches`。SDRAM 刷新和起始相位会造成 BL4 仿真与板测的少量周期差。C Model 检查功能和搬运字数，不给出时钟预测。

五网周期比的几何平均值为 0.9102。仅两个模型达到开发预算 0.95，另三个模型达到 1.00 的整网门槛。KWS 最慢一次距 Deep 只剩 2,044 拍。按[设计中的 CPU 输入重排估算](../../../npu/md/deep/README.md)加上约 8,054 个 NPU 等效周期，KWS 均值约为 257,574 拍，超过门槛。上传、图像预处理、KWS 输入准备和主机后处理均未计入表内。频率和存储系统不同，不能据此推断实际延迟或功耗优于 Arm。

[High End 对照](../../../evaluation/npu/v2/reports/v2_pipe_bench_summary.csv)中，VWW、ResNet8、MobileNetV2、EfficientNet-Lite0 和 KWS 的实板均值与估算比依次为 0.9796、0.9829、0.8870、0.8433 和 0.9969。最小余量出现在 KWS，最慢一次只比 High End 少 703 拍。

## 2. 关键改动

1. [计算调度](../../../rtl/npu/v2/compute/tn_engine.sv)在 CAPTURE 边沿同时发布上一组累加值和清零工作累加器。[MAC](../../../rtl/npu/v2/compute/tn_mac.sv)增加 16 组 30 位快照，保留 32 个有符号乘法器。相同 OC4、同一行和同一输入块内的下一组可提前发射 K 项。分 tap 的宽卷积和原地滚动权重路径保留独立排空边界。
2. [后处理](../../../rtl/npu/v2/compute/tn_post.sv)按像素维护四个结果字的就绪位。上一组尾字还在等待写 FIFO 时，下一组只能写入已释放的行。单行尾块和正常四行块分别限制发射终点。预取可能跨越 12 个待写位置，队列满后按握手暂停，物理写完成前不能退休。
3. 对有完整四行且跳连数据已到达的残差块，最后一个 POST 标签后可立即启动 JOIN。模式位随量化、饱和与可选激活逐级延迟。短尾或右支未就绪时仍等待。ADD 的两个输入保持分别缩放和舍入。
4. [v2 C11 模型](../../../tools/tinynpu/v2/cmodel/tn2_model.c)对普通及带裁剪的 PW 独立模拟四库激活、相邻 K 对、双组累加结果、整数重定标和 DMA 字数。其他运算及融合路径沿用 v1 整数参考。[DV](../../../dv/tb_tn_stream.sv)检查 K 项跳发、重复发射、在途乘积、旧结果覆盖、权重预取与实际 DMA。逐次 LAUNCH 比对 C 与 RTL 张量，任务结束比较整个 SDRAM，实板读回模型出口并检查状态、索引和 DMA。

沿用 v2.0 命令流和 22 个操作码。新编译能力采用静态图改写、LUT、权重变换和多次发射，详见[算子逐项映射](coverage_zh.md)。其中仅一部分接入通用 ONNX 入口。v2.1 的显式分块命令、跨层 DMA 事件和通用布局仍处于设计阶段。

[阶段 B 的 247 例回归](../../../evaluation/npu/v2/reports/v2_pipe_full.csv)含 235 个正常用例和 12 个预期错误。C 与 RTL 核对 18,602,192 B 中间结果，FPGA 回读 954,444 B。按[163 个单发射用例](../../../evaluation/npu/v2/reports/v2_pipe_full_delta.csv)与首版比较，实板有 102 例缩短、27 例不变、34 例增加，合计减少 459,220 拍。最大回退为 `p0_one_group` 的 56 拍。单次运行包含刷新和起始相位差异，不将小幅波动全部归因于流水。

| 单发射实板用例 | 基线周期 | 阶段 B 周期 | 变化 |
|---|---:|---:|---:|
| `p0_pw_c4` | 79,536 | 47,916 | −39.76% |
| `p4_dense_32x32_16_16_s1` | 149,859 | 124,070 | −17.21% |
| `p0_one_group` | 31,819 | 31,875 | +0.18% |

17 份整网输入中，TinyNPU 三端的最终字节全部一致。按[框架数值记录](coverage_zh.md)核对 LiteRT，Top-1 有 16 份一致，差异为 EfficientNet-Lite0 的 `FudanPed00006`。ResNet8 最大误差为 23 个量化单位。三端一致不保证与其他推理引擎逐位相同。

## 3. 逐层与存储边界

[逐次发射记录](../../../evaluation/npu/v2/reports/v2_pipe_bench_profile.csv)来自 BL4 RTL 仿真，每个输入只模拟一次。索引 −1 表示 END 或错误尾段。分组时与原探针对齐，将 END 归入最后一层。dot_cycles 表示 K 发射拍数，ahead_cycles 是其中与前组后处理并行的部分，captures 是快照次数。它们与总时间有重叠，不能相加。

[175 个语义组](../../../evaluation/npu/v2/reports/v2_pipe_bench_layers.csv)中 93 组仍高于对应 Vela 估算。VWW 为 22/30、ResNet8 为 7/12、MobileNetV2 为 33/62、Lite0 为 21/59、KWS 为 10/12。MobileNetV2 与 Lite0 的第 4 号 DW 各多 229,576 拍，首层 RGB 各多约 194,000 拍。后续优先处理跨距 DW 取数和 RGB 首层复用。层级归因来自仿真，整网计数来自 FPGA。

| 全 SoC 资源 | [基线](../../../evaluation/npu/v2/reports/v2_fpga.csv) | [阶段 A](../../../evaluation/npu/v2/reports/v2_overlap_fpga.csv) | [阶段 B](../../../evaluation/npu/v2/reports/v2_pipe_fpga.csv) |
|---|---:|---:|---:|
| Logic | 19,285 | 19,314 | 19,369 / 20,736 |
| 寄存器 | 6,863 | 7,347 | 7,356 |
| CLS | 10,108 | 10,170 | 10,164 / 10,368 |
| BSRAM | 46 | 46 | 46 / 46 |
| DSP | 18.75 | 18.75 | 18.75 / 24 |
| 建立余量 ns | 0.024 | 0.005 | 0.113 |
| 保持余量 ns | 0.213 | 0.215 | 0.256 |

Gowin 默认布局对阶段 B 报告 −0.412 ns。仅对 v2 使用 `-place_option 1` 后通过原有 54/27 MHz 时序检查，NPU 报告 Fmax 为 54.332 MHz。工具仍提示 27 MHz 输入用普通布线资源。重建与首份通过的 .fs 逐行比较，仅创建时间注释不同，报告保留两个完整文件摘要。

**SRAM 目标未达成。** NPU 独占 29 个 BSRAM，其中操作数 24、行缓冲 1、路由和 Softmax 3、DMA 1。仅操作数数组就有 32 KiB 激活和 16 KiB 权重。按每块 18 Kibit 计，NPU 物理块合计 65.25 KiB，另有分布式 RAM。不能用片外权重压缩或工作集峰值替代物理占用。

## 4. 额外模型实验

VWW 在 P7 量化之后删除对后继输出无贡献的通道。三份输入的保留通道逐层与原始 C 结果核对，仍用原图 4 B 分类向量验收。[九次板测](../../../evaluation/npu/v2/reports/v2_pruned.csv)平均 435,527 拍，范围 435,431～435,565。模型权重与逻辑 MAC 数变化，本结果不计入原图周期表。

行人检测使用仓库已有的 ped035 权重，骨干为 MobileNetV2 0.35，配 YOLOv5 风格的特征融合和三检测头。输入 224×224，原始标量程序 128 个算子，优化图 95 次 LAUNCH。三个尺度分别回读 15,680、3,920、980 B。相同三张图的实板均值从[阶段 A 的 8,188,115 拍](../../../evaluation/npu/v2/reports/v2_yolo.csv)降到[阶段 B 的 6,839,486 拍](../../../evaluation/npu/v2/reports/v2_pipe_yolo.csv)，下降 16.47%。

[34 张留出图实板记录](../../../evaluation/npu/v2/reports/v2_yolo_all.csv)覆盖全部 PennFudan 留出集，单帧 6,839,261～6,839,925 拍，均值 6,839,710 拍。三头总计回读 699,720 B，逐字节与 C、DV 一致。[主机解码与 NMS](../../../evaluation/npu/v2/reports/v2_yolo_all_detections.csv)使用置信度阈值 0.35、NMS IoU 阈值 0.45，在 IoU ≥ 0.5 时逐框匹配。101 个预测框中 69 个匹配到 84 个标注框，精确率 68.32%，召回率 82.14%。上述周期只计至原始检测头写回。

[同权重 TFLite 导出器](../../../evaluation/npu/v2/design/ped_tflite.py)从 OC4 参数恢复 83 层权重和偏置，原始逻辑 MAC 均为 57,792,560。Vela 编译为 1 个 NPU 子图、0 个 CPU 算子。[Deep 与 High End 估算](../../../evaluation/npu/v2/reports/v2_yolo_all_vela.csv)分别为 8,827,575 和 8,790,603 拍，实板均值与估算比分别为 0.7748、0.7781。TFLite 版使用 7 次显式 PAD 保持首个采样位置，用 LOGISTIC 和 MUL 表达 SiLU。它与 TinyNPU 在定点舍入和融合上存在差别，详见[跨框架逐图核对](coverage_zh.md#ped035-检测器)。

[检测器逐层记录](../../../evaluation/npu/v2/reports/v2_yolo_all_layers.csv)按名称对齐 51 个 MobileNetV2 层和 3 个输出头。两边的特征融合层重排且部分 CONCAT 消失，将其合并为一组。共 55 组，其中 15 组的 DV 周期高于 Deep 估算，最大差距是首层 RGB 卷积平均多 244,205 拍。该分组与五分类模型的 175 组分开统计。

## 5. 三端验收与复现

[验收记录](../../../evaluation/npu/v2/reports/v2_pipe_gate.txt)覆盖阶段 B 的 511 次 FPGA 执行，包含 247 次基础回归、51 次五网测试、3 次检测器对比、34 次检测器留出集测试、9 次 VWW 裁剪测试、[31 次量化与形状扩展](../../../evaluation/npu/v2/reports/v2_extensions.csv)、[66 次数学与布局扩展](../../../evaluation/npu/v2/reports/v2_math.csv)和 [70 次平均池化测试](../../../evaluation/npu/v2/reports/v2_avgpool.csv)。其中有重复输入、交叉样本和 12 次预期错误。每份输入先通过 C 和 DV 核对，再复用对应的 DV 结果进行板测。

先按[首版验证指南](verification_zh.md)准备 `work/p1/v2_full`、`work/p1/v2_benchmark` 和 [ped035 验证集](../../../evaluation/npu/yolo/run_ped.sh)。`restage` 只复制金标、输入、常量和计划，保留原始样本名及常量复用策略，不复制 DV 或实板结果。下面使用归档套件名，需在没有同名新套件的环境中运行。已有结果的工作区可用新的套件名和运行标识避免覆盖。Python 环境需安装 ONNX、ONNX Runtime、NumPy、Pillow。

```bash
python3 -B -m dv.npu.v2.suite restage v2_full v2_pipe_full
python3 -B -m dv.npu.v2.suite restage v2_benchmark v2_pipe_bench
python3 -B -m dv.npu.v2.pruned
python -B -m dv.npu.v2.yolo v2_pipe_yolo --check-c
python -B -m dv.npu.v2.yolo --all --check-c
python -B -m dv.npu.v2.activations
python -B -m dv.npu.v2.shapes
python3 -B -m dv.npu.v2.suite bundle v2_extensions v2_activations v2_shapes
for part in layout reductions algebra transpose_conv argmax lstm; do
    python -B -m "dv.npu.v2.$part"
done
python3 -B -m dv.npu.v2.suite bundle v2_math v2_layout v2_reductions v2_algebra v2_tconv v2_argmax v2_lstm
# 以下生成器使用 SDK 的 U55 Python 环境及 P7 原始模型缓存。
OPENBLAS_NUM_THREADS=1 python -B -m dv.npu.v2.avgpool
bash dv/npu/v2/run.sh v2_pipe_full v2_pipe_bench v2_pruned v2_pipe_yolo v2_yolo_all v2_extensions v2_math v2_avgpool
```

在 Windows 的项目根目录执行。回归每次重新下载到 SRAM，检查位流新鲜度、时序、输入与仿真摘要，用 UART 回读，完成后要求 FreeRTOS 心跳。不写 Flash。

板端 `W` 包只允许写入指定的参数区、输入区、命令区和 C 槽起始的 64 KiB。早期 PACK 用例将第二个输入写到 B，固件在执行前拒绝了上传。布局编译器现使用 A、C 作为输入，`suite preflight` 在下载前检查每个数据包。该次未完成的串口记录不计入结果。

```powershell
& ./sdk/fpga-build.ps1 -Npu -NpuVersion 2
foreach ($suite in 'v2_pipe_full','v2_pipe_bench','v2_pruned','v2_pipe_yolo','v2_yolo_all','v2_extensions','v2_math','v2_avgpool') {
    $n = if ($suite -in 'v2_pipe_bench','v2_pruned') { 3 } else { 1 }
    & ./dv/npu/v2/regression.ps1 -Suite $suite -Port COM27 -RunTag replay01 -Repeat $n -ResumeAfterDV
}
```

在 WSL 中按实际运行标识解码回读的三头数据。用安装了 [U55 依赖](../../../sdk/app/u55_models/tools/requirements.txt)的 Python 运行 `ped_compare`，重新编译、检查 CPU 回退并运行 LiteRT。验收脚本 `gate` 要求当前源码与仿真摘要相符，并核对位流、固件、UART、DMA 和回读结果。板测统计、逐层数据与面积时序见[报告目录](../../../evaluation/npu/v2/reports/)。

```bash
python3 -B -m dv.npu.v2.yolo --all --audit-tag replay01
python -B -m evaluation.npu.v2.design.ped_compare
python3 -B -m dv.npu.v2.compare v2_pipe_bench
python3 -B -m dv.npu.v2.coverage --require-local
python3 -B -m dv.npu.v2.gate --current-build --require-local
```

直接复核仓库中两个位流的归档记录时运行 `python3 -B -m dv.npu.v2.gate`。本次另加 `--require-local` 复核全部输入包、DV 结果、逐层计数、串口记录和 FPGA 原始回读。新跑完整套件时另加 `--current-build`，要求所有试验来自当前 .fs，全部通过后更新资源记录。
