# ESP-DL 模型的 TinyNPU v2 实板计时

Tang Nano 20K，GW2AR-18C，NPU 54 MHz。31 个模型、31 次执行的状态、读写计数和模型输出均通过三端核对。每个模型取各次板测的平均周期再求和，共 578,215,835 周期。对应 RTL DV 为 578,216,764 周期。全部模型的单次输出含填充共 610,760 字节。板端与 DV 的最大相对周期差为 0.00785%，出现在 `p4_pedestrian_detect_pico_s8_v1`。

时间取自板载 NPU 计数器，包含取指和执行。主机预处理、串口加载和回读、任务后处理均不计入。公开时间采用 [ESP-DL 固定版本](espdl_public_zh.md) 的模型推理项。倍数为 TinyNPU 实测毫秒数除以对应 ESP 时间，低于 1 表示本次 TinyNPU 耗时较短。设备、频率、存储和运行时设置不同，样例的字节也未必相同。这些数据不能推断同频 IPC 或数据集精度。

## 按官方设置统计

| 公开平台 | 配置条数 | 最小倍数 | 中位倍数 | 最大倍数 | TinyNPU 更快的条数 |
|---|---:|---:|---:|---:|---:|
| ESP32-P4 | 17 | 2.245 | 3.301 | 9.594 | 0 |
| ESP32-S3 | 16 | 0.840 | 1.273 | 3.102 | 3 |
| ESP32-S31 | 16 | 1.323 | 1.925 | 5.045 | 0 |

ImageNet 单核和多核各算一个公开配置，复用同一次 TinyNPU 计时。S31 与 P4 对照使用同一 P4 文件。下表每行保留一份导出文件，右侧各列列出公开毫秒数和倍数。多项时按多核、单核排列。

## 逐模型与原始记录

| 导出文件 | DV 周期 | FPGA 周期 | FPGA ms | P4 ms / 倍 | S3 ms / 倍 | S31 ms / 倍 |
|---|---:|---:|---:|---:|---:|---:|
| `p4_espdet_pico_224_224_cat` | 8,092,762 | 8,092,407 | 149.859 | 45.4 / 3.301 | — | 79.4 / 1.887 |
| `p4_espdet_pico_416_416_cat` | 30,757,842 | 30,757,840 | 569.590 | 174.1 / 3.272 | — | 277 / 2.056 |
| `s3_espdet_pico_224_224_cat` | 8,016,822 | 8,016,798 | 148.459 | — | 120.3 / 1.234 | — |
| `s3_espdet_pico_416_416_cat` | 30,422,285 | 30,422,242 | 563.375 | — | 418.4 / 1.346 | — |
| `p4_espdet_pico_224_224_dog` | 8,197,708 | 8,198,065 | 151.816 | 45.4 / 3.344 | — | 79.8 / 1.902 |
| `p4_espdet_pico_416_416_dog` | 30,757,789 | 30,757,751 | 569.588 | 177.2 / 3.214 | — | 280.7 / 2.029 |
| `s3_espdet_pico_224_224_dog` | 8,276,058 | 8,275,702 | 153.254 | — | 121 / 1.267 | — |
| `s3_espdet_pico_416_416_dog` | 33,029,543 | 33,029,560 | 611.659 | — | 422.7 / 1.447 | — |
| `p4_espdet_pico_224_224_hand` | 7,978,097 | 7,977,888 | 147.739 | 45.3 / 3.261 | — | 79.2 / 1.865 |
| `s3_espdet_pico_224_224_hand` | 7,978,228 | 7,978,228 | 147.745 | — | 120.1 / 1.230 | — |
| `p4_mobilenetv2_0_5_128_128_gesture` | 3,163,481 | 3,163,476 | 58.583 | 23.8 / 2.461 | — | 43 / 1.362 |
| `s3_mobilenetv2_0_5_128_128_gesture` | 3,138,201 | 3,138,215 | 58.115 | — | 69.2 / 0.840 | — |
| `p4_espdet_pico_224_224_face` | 8,939,177 | 8,939,177 | 165.540 | 47.2 / 3.507 | — | 85 / 1.948 |
| `p4_espdet_pico_416_416_face` | 32,736,192 | 32,736,152 | 606.225 | 176.9 / 3.427 | — | 281.2 / 2.156 |
| `p4_human_face_detect_mnp_s8_v1` | 950,318 | 950,285 | 17.598 | 2.3 / 7.651 | — | 3.5 / 5.028 |
| `p4_human_face_detect_msr_s8_v1` | 1,503,382 | 1,503,325 | 27.839 | 12.4 / 2.245 | — | 19 / 1.465 |
| `s3_espdet_pico_224_224_face` | 8,939,384 | 8,939,177 | 165.540 | — | 129.4 / 1.279 | — |
| `s3_espdet_pico_416_416_face` | 32,866,388 | 32,866,411 | 608.637 | — | 422.1 / 1.442 | — |
| `s3_human_face_detect_mnp_s8_v1` | 950,221 | 950,222 | 17.597 | — | 5.9 / 2.982 | — |
| `s3_human_face_detect_msr_s8_v1` | 1,503,382 | 1,503,416 | 27.841 | — | 32.5 / 0.857 | — |
| `p4_human_face_feat_mbf_s8_v1` | 63,199,490 | 63,199,475 | 1170.361 | 146.2 / 8.005 | — | 277.1 / 4.224 |
| `p4_human_face_feat_mfn_s8_v1` | 42,222,674 | 42,222,688 | 781.902 | 81.5 / 9.594 | — | 155 / 5.045 |
| `s3_human_face_feat_mbf_s8_v1` | 63,199,261 | 63,199,483 | 1170.361 | — | 464.7 / 2.519 | — |
| `s3_human_face_feat_mfn_s8_v1` | 42,222,674 | 42,222,686 | 781.902 | — | 252.1 / 3.102 | — |
| `p4_imagenet_cls_mobilenetv2_s8_v1` | 21,581,695 | 21,581,901 | 399.665 | 125.1 / 3.195<br>164.6 / 2.428 | — | 302.1 / 1.323<br>292.2 / 1.368 |
| `s3_imagenet_cls_mobilenetv2_s8_v1` | 21,691,887 | 21,692,114 | 401.706 | — | 389.7 / 1.031<br>437.9 / 0.917 | — |
| `p4_pedestrian_detect_pico_s8_v1` | 7,172,733 | 7,172,170 | 132.818 | 45.9 / 2.894 | — | 75.8 / 1.752 |
| `s3_pedestrian_detect_pico_s8_v1` | 7,172,520 | 7,172,399 | 132.822 | — | 113.3 / 1.172 | — |
| `p4_person_reid_feat_osn_s8_v1` | 11,111,474 | 11,111,463 | 205.768 | 36.9 / 5.576 | — | 63.6 / 3.235 |
| `s3_person_reid_feat_osn_s8_v1` | 11,111,434 | 11,111,487 | 205.768 | — | 102.5 / 2.007 | — |
| `p4_pp_ocr_v6_rec_s8` | 19,333,662 | 19,333,632 | 358.030 | 77.6 / 4.614 | — | — |

### 核验资料

- FPGA 位流 SHA-256 `c3192d48d0833efb7686da720212d10934c2b44d813836f5f52d55e8d1ce4b9a`
- SRAM 固件 SHA-256 `94985e395b41944c0778bb6e6f45e461afade2d85cefdf8bd9b43c95179e833b`
- DV 源码集合 SHA-256 `b97ef9d2075821a3b6fd6d2a8d5d635e873ce7175435cdb7862db8aaed2ae195`
- [模型文件与输出摘要](../../../evaluation/npu/v2/reports/espdl_results.csv)、[全部公开配置](../../../evaluation/npu/v2/reports/espdl_compare.csv)、[任务语义](espdl_samples_zh.md)

- `v2_ed_q224` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_q224.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_q224_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_q224_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_q224_profile.csv)
- `v2_ed_q416` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_q416.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_q416_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_q416_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_q416_profile.csv)
- `v2_ed_qlarge` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_qlarge.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_qlarge_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_qlarge_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_qlarge_profile.csv)
- `v2_ed_qocr` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_qocr.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_qocr_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_qocr_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_qocr_profile.csv)
- `v2_ed_qsmall` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_qsmall.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_qsmall_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_qsmall_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_qsmall_profile.csv)
