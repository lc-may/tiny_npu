# TinyNPU v2 A+B 纯 NPU 模型与 ESP32-P4、ESP32-S31 对比

[A+B 全部 55 份复核](espdl_ab_all_zh.md) · [交互图表](espdl_ab_compare.html) · [33 份整图实测](../../../evaluation/npu/v2/reports/v2_ab_pure_models.csv) · [35 条公开配置逐项对照](../../../evaluation/npu/v2/reports/v2_ab_pure_compare.csv) · [ESP-DL 来源](espdl_public_zh.md)

固定版本的 55 份 ESP-DL 导出中，33 份可一次提交给 TinyNPU 执行整图，覆盖 17 款模型。其中有 17 份 P4 导出和 16 份 S3 导出。ESP32-P4 与 ESP32-S31 均采用 P4 文件，所以两列对比都使用同一份 P4 文件在 TinyNPU 上的计时。S3 文件的实测时间单列。重新编译后另有 19 份需要主机协同，包括 [YOLO26](espdl_native_zh.md)，还有 3 份浮点流式模型暂缓。详见[全部候选文件的实测范围、分段周期与未下放算子](espdl_ab_all_zh.md)。

## 结论

每款模型计一次，每个平台取该模型最快的公开配置。耗时比为 TinyNPU 时间除以 ESP 时间，低于 1 表示 TinyNPU 耗时更短。最后两列固定实测周期，仅把时钟换算到 320 MHz。

| 平台 | 模型数 | 54 MHz 耗时比中位数 | 54 MHz 更快 | 320 MHz 推算耗时比中位数 | 320 MHz 推算更快 |
|---|---:|---:|---:|---:|---:|
| ESP32-P4 | 17 | 3.244× | 0 | 0.547× | 17 |
| ESP32-S31 | 16 | 1.967× | 0 | 0.332× | 16 |

仅看三方都有计时的 16 款模型，每款各跑一次的耗时相加，TinyNPU 54 MHz 为 5,420.52 ms，ESP32-P4 为 1,498.10 ms，ESP32-S31 为 2,621.40 ms。等周期换算的 TinyNPU 320 MHz 合计为 914.71 ms。合计更受大模型影响，与按模型计算的比值中位数含义不同。

若要求每一款可比模型都达到对应平台的公开速度，在周期数不变的假设下，追平 ESP32-P4 需要 261.79 MHz（OSNet 行人重识别），追平 ESP32-S31 需要 151.89 MHz（OSNet 行人重识别）。括号内为决定最低频率的模型。当前 Tang Nano 20K 实板工作在 54 MHz。

## 逐模型延迟

单位为毫秒。模型名链接到 Espressif 固定提交中的原表。TinyNPU 54 MHz 是实板计数，320 MHz 为等周期预测。ESP 列使用官方 model(ms)，不含前后处理。缺少对应计时的单元格用横杠表示。

| 模型 | TinyNPU 54 MHz | ESP32-P4 | 54 MHz / P4 | ESP32-S31 | 54 MHz / S31 | TinyNPU 320 MHz 推算 | S3 文件在 54 MHz |
|---|---:|---:|---:|---:|---:|---:|---:|
| [MobileNetV2 0.5 手势 128](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/hand_gesture_recognition/README.md#L19) | 56.056 | 23.8 | 2.355× | 43 | 1.304× | 9.459 | 55.585 |
| [MobileNetV2 ImageNet 224](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/imagenet_cls/README.md#L21) | 387.124 | 125.1 | 3.095× | 292.2 | 1.325× | 65.327 | 389.316 |
| [YOLO11n COCO 320](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/coco_detect/README.md#L22) | 1360.522 | 312.5 | 4.354× | 529.9 | 2.568× | 229.588 | 1360.524 |
| [Pico 行人检测](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/pedestrian_detect/README.md#L18) | 125.085 | 45.9 | 2.725× | 75.8 | 1.650× | 21.108 | 125.080 |
| [OSNet 行人重识别](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/person_reid/README.md#L18) | 178.892 | 36.9 | 4.848× | 63.6 | 2.813× | 30.188 | 178.892 |
| [PP-OCRv6 文字识别 S8](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/pp_ocr_v6/README.md#L20) | 234.759 | 77.6 | 3.025× | — | — | 39.616 | — |
| [人脸检测 MSR](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/human_face_detect/README.md#L22) | 27.765 | 12.4 | 2.239× | 19 | 1.461× | 4.685 | 27.767 |
| [人脸精修 MNP](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/human_face_detect/README.md#L25) | 6.902 | 2.3 | 3.001× | 3.5 | 1.972× | 1.165 | 6.902 |
| [人脸特征 MBF](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/human_face_recognition/README.md#L21) | 573.674 | 146.2 | 3.924× | 277.1 | 2.070× | 96.807 | 573.667 |
| [人脸特征 MFN](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/human_face_recognition/README.md#L18) | 341.916 | 81.5 | 4.195× | 155 | 2.206× | 57.698 | 341.893 |
| [ESPDet 猫 224](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/cat_detect/README.md#L21) | 147.292 | 45.4 | 3.244× | 79.4 | 1.855× | 24.856 | 145.894 |
| [ESPDet 猫 416](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/cat_detect/README.md#L22) | 573.626 | 174.1 | 3.295× | 277 | 2.071× | 96.799 | 567.645 |
| [ESPDet 狗 224](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/dog_detect/README.md#L21) | 147.346 | 45.4 | 3.246× | 79.8 | 1.846× | 24.865 | 148.777 |
| [ESPDet 狗 416](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/dog_detect/README.md#L22) | 573.627 | 177.2 | 3.237× | 280.7 | 2.044× | 96.800 | 616.005 |
| [ESPDet 人脸 224](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/human_face_detect/README.md#L30) | 166.777 | 47.2 | 3.533× | 85 | 1.962× | 28.144 | 166.766 |
| [ESPDet 人脸 416](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/human_face_detect/README.md#L31) | 610.577 | 176.9 | 3.452× | 281.2 | 2.171× | 103.035 | 613.012 |
| [ESPDet 手部 224](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/hand_detect/README.md#L19) | 143.335 | 45.3 | 3.164× | 79.2 | 1.810× | 24.188 | 143.329 |

- [ImageNet MobileNetV2](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/imagenet_cls/README.md#L10) 有两种公开配置。P4 多核 125.1 ms、单核 164.6 ms，S31 多核 302.1 ms、单核 292.2 ms。S31 只有一个核有 SIMD。表格取 P4 多核和 S31 单核。CSV 保留两种配置。
- MSR 生成候选框，MNP 的时间对应单个候选框。文字识别按单行输入计算，S31 没有该 S8 识别模型的公开计时。
- 320 MHz 推算使用实测周期 ÷ 320,000 得到毫秒数。假设取指、计算和存储等待周期数都不变。没有在 320 MHz 板上运行，也没有验证更高频率下的外部存储带宽。

## 实测周期和等时频率

下表使用 P4 导出。变化列比较 A+B 与 P2 两次 54 MHz 实板计数，差异小于 0.005% 时列出周期差。每份文件仅测一次，微小差异可能来自存储等待的波动。等时频率为 A+B 实测周期除以 ESP 的公开微秒数，表示总周期不变时达到同一延迟的理论频率。320 MHz 两列均为 TinyNPU 推算耗时除以对应 ESP 耗时。

| 模型 | P2 实板周期 | A+B 仿真周期 | A+B 实板周期 | 实板变化 | 320 MHz / P4 | 320 MHz / S31 | 等时 P4 MHz | 等时 S31 MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV2 0.5 手势 128 | 3,027,019 | 3,027,055 | 3,027,037 | +18 周期 | 0.397× | 0.220× | 127.19 | 70.40 |
| MobileNetV2 ImageNet 224 | 20,904,686 | 20,904,905 | 20,904,686 | 0 | 0.522× | 0.224× | 167.10 | 71.54 |
| YOLO11n COCO 320 | 72,558,084 | 73,468,186 | 73,468,169 | +1.25% | 0.735× | 0.433× | 235.10 | 138.65 |
| Pico 行人检测 | 6,596,378 | 6,754,609 | 6,754,609 | +2.40% | 0.460× | 0.278× | 147.16 | 89.11 |
| OSNet 行人重识别 | 9,158,797 | 9,660,194 | 9,660,191 | +5.47% | 0.818× | 0.475× | 261.79 | 151.89 |
| PP-OCRv6 文字识别 S8 | 12,683,091 | 12,683,083 | 12,676,972 | -0.05% | 0.511× | — | 163.36 | — |
| 人脸检测 MSR | 1,499,314 | 1,499,326 | 1,499,292 | -22 周期 | 0.378× | 0.247× | 120.91 | 78.91 |
| 人脸精修 MNP | 372,613 | 372,763 | 372,714 | +0.03% | 0.506× | 0.333× | 162.05 | 106.49 |
| 人脸特征 MBF | 30,978,399 | 30,977,499 | 30,978,399 | 0 | 0.662× | 0.349× | 211.89 | 111.80 |
| 人脸特征 MFN | 18,463,514 | 18,463,507 | 18,463,489 | -25 周期 | 0.708× | 0.372× | 226.55 | 119.12 |
| ESPDet 猫 224 | 7,731,680 | 7,954,333 | 7,953,765 | +2.87% | 0.547× | 0.313× | 175.19 | 100.17 |
| ESPDet 猫 416 | 30,206,969 | 30,975,842 | 30,975,826 | +2.55% | 0.556× | 0.349× | 177.92 | 111.83 |
| ESPDet 狗 224 | 7,733,636 | 7,956,344 | 7,956,678 | +2.88% | 0.548× | 0.312× | 175.26 | 99.71 |
| ESPDet 狗 416 | 30,206,918 | 30,975,878 | 30,975,841 | +2.55% | 0.546× | 0.345× | 174.81 | 110.35 |
| ESPDet 人脸 224 | 8,782,882 | 9,005,713 | 9,005,944 | +2.54% | 0.596× | 0.331× | 190.80 | 105.95 |
| ESPDet 人脸 416 | 32,202,185 | 32,971,135 | 32,971,158 | +2.39% | 0.582× | 0.366× | 186.38 | 117.25 |
| ESPDet 手部 224 | 7,517,074 | 7,739,889 | 7,740,116 | +2.97% | 0.534× | 0.305× | 170.86 | 97.73 |

与 [P2 实测](espdl_p2_board_zh.md) 相比，同样 33 份文件的周期总数从 590,752,183 变为 600,281,724，变化 +1.61%。其中 18 份文件的 DMA 读取量增加，共多读 540,120 个 32 位字。A+B 将最近邻上采样和部分池化改用共享逐点路径，腾出空间实现两路 INT16 点积。这 33 份整图沿用原指令和输入，所有输出摘要均与 P2 一致。

OSNet 的 P4 文件实板周期变化 +5.47%。对照新旧 RTL 的逐指令记录，整图仿真增加 501,411 周期，其中两条 AVGPOOL 共增加 501,329 周期，DMA 读取量不变。两个平均池化层都采用 2×2 窗口、步长 2，窗口互不重叠，逐点调度开销增加。详见 [P2 指令记录](../../../evaluation/npu/v2/reports/v2_opt_dv_profile.csv) 与 [A+B 指令记录](../../../evaluation/npu/v2/reports/v2_ab_qsmall_profile.csv)。

## 验证与版本

使用 [A+B 位流资源记录](../../../evaluation/npu/v2/reports/v2_ab_resources.csv)，Tang Nano 20K GW2AR-18C，54 MHz。33 份文件各运行一个固定样本，共回读 1,215,560 B，C 模型、BL4 RTL 仿真和实板输出逐字节一致，单个文件实板与仿真周期的最大相对差为 0.04818%。NPU 周期包含指令获取、执行和存储等待，排除主机预处理、串口上传、回读、解码与 NMS。

对照数据来自 [ESP-DL 11edaa0](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models)。ESP32-P4 的 CPU 为 400 MHz，ESP32-S31 为 320 MHz，公开配置中 PSRAM 均为 250 MHz。ESP 侧为官方模型运行时间，不能据此推导独立加速器周期、同频 IPC 或数据集精度。三端一致性验证的是 TinyNPU 数值路径。官方的输入样本可能不同。P4 量化规则与 TinyNPU 存在舍入差异，详见[样本语义核对](espdl_p2_board_zh.md)。CSV 中的 accuracy 和 accuracy2 沿用 ESP-DL 公布的精度及其适用范围，TinyNPU 仅做了固定样本的一致性测试。

## 复核

在仓库根目录运行以下命令可检查归档的模拟签名、UART 记录、位流身份与表格。加上 `--local` 会核对本机生成的位流、输入包和原始回读。

```bash
python3 -B -m evaluation.npu.v2.espdl.pure --check
python3 -B -m evaluation.npu.v2.espdl_ab_chart --check
```

如需复现实测，先按 [P2 准备步骤](espdl_p2_zh.md#复现与审计)用 `dv.npu.v2.optimization --p2` 生成六组原始输入包，已有的包可以直接复用。准备好与资源记录匹配的 [A+B 位流与串口固件](espdl_native_zh.md)。在 WSL 中复用相同测试包，重新运行 C 模型和 BL4 仿真。

```bash
python3 -B -m evaluation.npu.v2.espdl.pure --prepare
TN_CASE_JOBS=2 bash dv/npu/v2/run.sh v2_ab_qsmall v2_ab_q224 v2_ab_qlarge v2_ab_qend
```

在 Windows PowerShell 中按实板端口调整 COM27。这一步逐组下载至 FPGA 的易失 SRAM 并回读。四组全部通过后用具备 NumPy 的 Python 生成实测报告和交互页。

```powershell
foreach ($suite in @('v2_ab_qsmall', 'v2_ab_q224', 'v2_ab_qlarge', 'v2_ab_qend')) {
    .\dv\npu\v2\regression.ps1 -Suite $suite -ResumeAfterDV -Port COM27
    if (-not $?) { throw "$suite failed" }
}
python -B -m evaluation.npu.v2.espdl.pure --write
python -B -m evaluation.npu.v2.espdl_ab_chart
```
