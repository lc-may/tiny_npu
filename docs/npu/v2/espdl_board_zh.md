# ESP-DL 历史板测 · 优化前（31 份整图）

当前位流请查 [A+B 整图对照](espdl_ab_compare_zh.md) 与 [55 份文件分工](espdl_ab_all_zh.md)。

Tang Nano 20K，GW2AR-18C，NPU 54 MHz。31 份导出、31 次执行的状态、读写计数和输出均通过三端核对。各文件板测平均周期合计 578,215,835，RTL DV 合计 578,216,764。单次输出含填充共 610,760 字节。板端与 DV 的最大相对周期差为 0.00785%，出现在 `p4_pedestrian_detect_pico_s8_v1`。

倍数为 54 MHz 板载计数器耗时除以 [ESP-DL 公开推理时间](espdl_public_zh.md)，不含前后处理和串口。低于 1 表示本次 TinyNPU 耗时较短。

## 按官方设置统计

| 公开平台 | 配置条数 | 最小倍数 | 中位倍数 | 最大倍数 | TinyNPU 更快的条数 |
|---|---:|---:|---:|---:|---:|
| ESP32-P4 | 17 | 2.245 | 3.301 | 9.594 | 0 |
| ESP32-S3 | 16 | 0.840 | 1.273 | 3.102 | 3 |
| ESP32-S31 | 16 | 1.323 | 1.925 | 5.045 | 0 |

ImageNet 单核和多核各计一个公开配置，共用同一次 TinyNPU 计时。S31 与 P4 均用 P4 文件。

## 逐模型与原始记录

按 `path` 关联[逐模型周期和输出](../../../evaluation/npu/v2/reports/espdl_results.csv)与[逐配置毫秒数和倍数](../../../evaluation/npu/v2/reports/espdl_compare.csv)。另见[样本语义](espdl_samples_zh.md)。

### 核验资料

- FPGA 位流 SHA-256 `c3192d48d0833efb7686da720212d10934c2b44d813836f5f52d55e8d1ce4b9a`
- SRAM 固件 SHA-256 `94985e395b41944c0778bb6e6f45e461afade2d85cefdf8bd9b43c95179e833b`
- DV 源码集合 SHA-256 `b97ef9d2075821a3b6fd6d2a8d5d635e873ce7175435cdb7862db8aaed2ae195`

- `v2_ed_q224` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_q224.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_q224_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_q224_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_q224_profile.csv)
- `v2_ed_q416` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_q416.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_q416_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_q416_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_q416_profile.csv)
- `v2_ed_qlarge` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_qlarge.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_qlarge_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_qlarge_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_qlarge_profile.csv)
- `v2_ed_qocr` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_qocr.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_qocr_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_qocr_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_qocr_profile.csv)
- `v2_ed_qsmall` 的[计数器](../../../evaluation/npu/v2/reports/v2_ed_qsmall.csv)、[UART 日志](../../../evaluation/npu/v2/reports/v2_ed_qsmall_uart.txt)、[模拟签名](../../../evaluation/npu/v2/reports/v2_ed_qsmall_simulated.json)和[逐指令周期](../../../evaluation/npu/v2/reports/v2_ed_qsmall_profile.csv)
