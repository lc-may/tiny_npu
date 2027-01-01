# ESP-DL 模型的 TinyNPU v2 P2 实板计时

本轮 55 份模型文件中，33 份通过三端核对，另 22 份的转换拒绝原因见输出摘要。相较于[原始 31 份结果](espdl_board_zh.md)，新增 P4 和 S3 两份 COCO YOLO11n 320×320 模型。两份模型分别校验 6 个原始输出头，耗时不含检测框解码和非极大值抑制。任务语义对照使用主机 NumPy 数值参考，不能替代 ESP 设备输出或 COCO 数据集评估。

Tang Nano 20K，GW2AR-18C，NPU 54 MHz。33 个模型、33 次执行的状态、读写计数和模型输出均通过三端核对。每个模型取各次板测的平均周期再求和，共 590,752,183 周期。对应 RTL DV 为 590,752,247 周期。全部模型的单次输出含填充共 1,215,560 字节。板端与 DV 的最大相对周期差为 0.01167%，出现在 `p4_pedestrian_detect_pico_s8_v1`。

时间取自板载 NPU 计数器，包含取指和执行。主机预处理、串口加载和回读、任务后处理均不计入。公开时间采用 [ESP-DL 固定版本](espdl_public_zh.md) 的模型推理项。倍数为 TinyNPU 实测毫秒数除以对应 ESP 时间，低于 1 表示本次 TinyNPU 耗时较短。设备、频率、存储和运行时设置不同，样例的字节也未必相同。这些数据不能推断同频 IPC 或数据集精度。

## 按官方设置统计

| 公开平台 | 配置条数 | 最小倍数 | 中位倍数 | 最大倍数 | TinyNPU 更快的条数 |
|---|---:|---:|---:|---:|---:|
| ESP32-P4 | 18 | 2.239 | 3.154 | 4.596 | 0 |
| ESP32-S3 | 17 | 0.803 | 1.195 | 1.655 | 4 |
| ESP32-S31 | 17 | 1.281 | 1.913 | 2.667 | 0 |

ImageNet 单核和多核各算一个公开配置，复用同一次 TinyNPU 计时。S31 与 P4 对照使用同一 P4 文件。下表每行保留一份导出文件，右侧各列列出公开毫秒数和倍数。多项时按多核、单核排列。

## 逐模型与原始记录

| 导出文件 | DV 周期 | FPGA 周期 | FPGA ms | P4 ms / 倍 | S3 ms / 倍 | S31 ms / 倍 |
|---|---:|---:|---:|---:|---:|---:|
| `p4_espdet_pico_224_224_cat` | 7,731,447 | 7,731,680 | 143.179 | 45.4 / 3.154 | — | 79.4 / 1.803 |
| `p4_espdet_pico_416_416_cat` | 30,206,995 | 30,206,969 | 559.388 | 174.1 / 3.213 | — | 277 / 2.019 |
| `s3_espdet_pico_224_224_cat` | 7,655,753 | 7,655,753 | 141.773 | — | 120.3 / 1.178 | — |
| `s3_espdet_pico_416_416_cat` | 29,884,005 | 29,883,979 | 553.407 | — | 418.4 / 1.323 | — |
| `p4_coco_detect_yolo11n_320_s8_v1` | 72,558,087 | 72,558,084 | 1343.668 | 312.5 / 4.300 | — | 529.9 / 2.536 |
| `s3_coco_detect_yolo11n_320_s8_v1` | 72,558,044 | 72,558,145 | 1343.669 | — | 961.5 / 1.397 | — |
| `p4_espdet_pico_224_224_dog` | 7,733,634 | 7,733,636 | 143.215 | 45.4 / 3.155 | — | 79.8 / 1.795 |
| `p4_espdet_pico_416_416_dog` | 30,206,925 | 30,206,918 | 559.387 | 177.2 / 3.157 | — | 280.7 / 1.993 |
| `s3_espdet_pico_224_224_dog` | 7,811,126 | 7,811,126 | 144.650 | — | 121 / 1.195 | — |
| `s3_espdet_pico_416_416_dog` | 32,495,295 | 32,495,269 | 601.764 | — | 422.7 / 1.424 | — |
| `p4_espdet_pico_224_224_hand` | 7,516,967 | 7,517,074 | 139.205 | 45.3 / 3.073 | — | 79.2 / 1.758 |
| `s3_espdet_pico_224_224_hand` | 7,517,074 | 7,517,072 | 139.205 | — | 120.1 / 1.159 | — |
| `p4_mobilenetv2_0_5_128_128_gesture` | 3,027,055 | 3,027,019 | 56.056 | 23.8 / 2.355 | — | 43 / 1.304 |
| `s3_mobilenetv2_0_5_128_128_gesture` | 3,001,620 | 3,001,620 | 55.586 | — | 69.2 / 0.803 | — |
| `p4_espdet_pico_224_224_face` | 8,782,882 | 8,782,882 | 162.646 | 47.2 / 3.446 | — | 85 / 1.913 |
| `p4_espdet_pico_416_416_face` | 32,202,205 | 32,202,185 | 596.337 | 176.9 / 3.371 | — | 281.2 / 2.121 |
| `p4_human_face_detect_mnp_s8_v1` | 372,602 | 372,613 | 6.900 | 2.3 / 3.000 | — | 3.5 / 1.971 |
| `p4_human_face_detect_msr_s8_v1` | 1,499,342 | 1,499,314 | 27.765 | 12.4 / 2.239 | — | 19 / 1.461 |
| `s3_espdet_pico_224_224_face` | 8,782,882 | 8,782,880 | 162.646 | — | 129.4 / 1.257 | — |
| `s3_espdet_pico_416_416_face` | 32,332,299 | 32,332,315 | 598.747 | — | 422.1 / 1.418 | — |
| `s3_human_face_detect_mnp_s8_v1` | 372,799 | 372,801 | 6.904 | — | 5.9 / 1.170 | — |
| `s3_human_face_detect_msr_s8_v1` | 1,499,339 | 1,499,337 | 27.765 | — | 32.5 / 0.854 | — |
| `p4_human_face_feat_mbf_s8_v1` | 30,977,499 | 30,978,399 | 573.674 | 146.2 / 3.924 | — | 277.1 / 2.070 |
| `p4_human_face_feat_mfn_s8_v1` | 18,463,507 | 18,463,514 | 341.917 | 81.5 / 4.195 | — | 155 / 2.206 |
| `s3_human_face_feat_mbf_s8_v1` | 30,977,997 | 30,978,008 | 573.667 | — | 464.7 / 1.234 | — |
| `s3_human_face_feat_mfn_s8_v1` | 18,462,176 | 18,462,211 | 341.893 | — | 252.1 / 1.356 | — |
| `p4_imagenet_cls_mobilenetv2_s8_v1` | 20,904,686 | 20,904,686 | 387.124 | 125.1 / 3.095<br>164.6 / 2.352 | — | 302.1 / 1.281<br>292.2 / 1.325 |
| `s3_imagenet_cls_mobilenetv2_s8_v1` | 21,023,255 | 21,023,255 | 389.320 | — | 389.7 / 0.999<br>437.9 / 0.889 | — |
| `p4_pedestrian_detect_pico_s8_v1` | 6,597,148 | 6,596,378 | 122.155 | 45.9 / 2.661 | — | 75.8 / 1.612 |
| `s3_pedestrian_detect_pico_s8_v1` | 6,596,935 | 6,596,378 | 122.155 | — | 113.3 / 1.078 | — |
| `p4_person_reid_feat_osn_s8_v1` | 9,158,783 | 9,158,797 | 169.607 | 36.9 / 4.596 | — | 63.6 / 2.667 |
| `s3_person_reid_feat_osn_s8_v1` | 9,158,791 | 9,158,795 | 169.607 | — | 102.5 / 1.655 | — |
| `p4_pp_ocr_v6_rec_s8` | 12,683,093 | 12,683,091 | 234.872 | 77.6 / 3.027 | — | — |

### 核验资料

- FPGA 位流 SHA-256 `b63e1fe66cb7fd58a69d26bc3ac3201c21bcca795dcbba2be86eb10aa8840438`
- SRAM 固件 SHA-256 `94985e395b41944c0778bb6e6f45e461afade2d85cefdf8bd9b43c95179e833b`
- DV 源码集合 SHA-256 `07355e2b36f1646d536838e114de7b35a2bff021d36e670116b97c7cc3536a10`
- [模型文件与输出摘要](../../../evaluation/npu/v2/reports/v2_opt_results.csv)、[全部公开配置](../../../evaluation/npu/v2/reports/v2_opt_compare.csv)、[任务语义](../../../evaluation/npu/v2/reports/v2_opt_semantics.csv)

- `v2_opt_320` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_320.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_320_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_320_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_320_profile.csv)
- `v2_opt_q224` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_q224.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_q224_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_q224_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_q224_profile.csv)
- `v2_opt_q416` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_q416.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_q416_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_q416_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_q416_profile.csv)
- `v2_opt_qlarge` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_qlarge.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_qlarge_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_qlarge_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_qlarge_profile.csv)
- `v2_opt_qocr` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_qocr.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_qocr_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_qocr_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_qocr_profile.csv)
- `v2_opt_qsmall` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_qsmall.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_qsmall_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_qsmall_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_qsmall_profile.csv)
