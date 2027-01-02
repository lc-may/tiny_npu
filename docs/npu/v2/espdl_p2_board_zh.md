# ESP-DL 历史板测 · P2（33 份整图）

当前位流请查 [A+B 整图对照](espdl_ab_compare_zh.md) 与 [55 份文件分工](espdl_ab_all_zh.md)。

相较[优化前](espdl_board_zh.md)，P2 新增 P4、S3 两份 COCO YOLO11n 320。每份核对 6 个原始输出头，计时不含框解码和非极大值抑制。

Tang Nano 20K，GW2AR-18C，NPU 54 MHz。33 份导出、33 次执行的状态、读写计数和输出均通过三端核对。各文件板测平均周期合计 590,752,183，RTL DV 合计 590,752,247。单次输出含填充共 1,215,560 字节。板端与 DV 的最大相对周期差为 0.01167%，出现在 `p4_pedestrian_detect_pico_s8_v1`。

倍数为 54 MHz 板载计数器耗时除以 [ESP-DL 公开推理时间](espdl_public_zh.md)，不含前后处理和串口。低于 1 表示本次 TinyNPU 耗时较短。

## 按官方设置统计

| 公开平台 | 配置条数 | 最小倍数 | 中位倍数 | 最大倍数 | TinyNPU 更快的条数 |
|---|---:|---:|---:|---:|---:|
| ESP32-P4 | 18 | 2.239 | 3.154 | 4.596 | 0 |
| ESP32-S3 | 17 | 0.803 | 1.195 | 1.655 | 4 |
| ESP32-S31 | 17 | 1.281 | 1.913 | 2.667 | 0 |

ImageNet 单核和多核各计一个公开配置，共用同一次 TinyNPU 计时。S31 与 P4 均用 P4 文件。

## 逐模型与原始记录

按 `path` 关联[逐模型周期和输出](../../../evaluation/npu/v2/reports/v2_opt_results.csv)与[逐配置毫秒数和倍数](../../../evaluation/npu/v2/reports/v2_opt_compare.csv)。另见[样本语义](../../../evaluation/npu/v2/reports/v2_opt_semantics.csv)。

### 核验资料

- FPGA 位流 SHA-256 `b63e1fe66cb7fd58a69d26bc3ac3201c21bcca795dcbba2be86eb10aa8840438`
- SRAM 固件 SHA-256 `94985e395b41944c0778bb6e6f45e461afade2d85cefdf8bd9b43c95179e833b`
- DV 源码集合 SHA-256 `07355e2b36f1646d536838e114de7b35a2bff021d36e670116b97c7cc3536a10`

- `v2_opt_320` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_320.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_320_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_320_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_320_profile.csv)
- `v2_opt_q224` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_q224.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_q224_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_q224_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_q224_profile.csv)
- `v2_opt_q416` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_q416.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_q416_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_q416_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_q416_profile.csv)
- `v2_opt_qlarge` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_qlarge.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_qlarge_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_qlarge_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_qlarge_profile.csv)
- `v2_opt_qocr` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_qocr.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_qocr_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_qocr_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_qocr_profile.csv)
- `v2_opt_qsmall` 的[计数器](../../../evaluation/npu/v2/reports/v2_opt_qsmall.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_opt_qsmall_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_opt_qsmall_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_opt_qsmall_profile.csv)
