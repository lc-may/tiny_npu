# TinyNPU P0–P7 演进与实测记录

当前只维护一套 [NPU 硬件](npu_design_zh.md)。`-Npu` 直接构建 P6 的全部数据通路。P7 是同一硬件上的默认纯 NPU 编译策略。下表中的阶段名用于追溯测试数据。早期构建和原始说明保存在 [599735b 的文档快照](https://github.com/lc-may/tiny_npu/tree/599735b004140c9f7c2433ebb811dc8a06c64340/docs)。

## 各阶段留下了什么

| 阶段 | 主要改动及在当前实现中的去向 | 原始数据 |
| --- | --- | --- |
| P0 | 扩大激活复用范围，合并描述符取指和同页写。读写调度后续并入队列 DMA。 | [板测](../../../evaluation/npu/reports/npu_p0_board.csv) · [分项对照](../../../evaluation/npu/reports/npu_p0_compare.csv) |
| P1 | 引入原生 BL4、读队列、写 FIFO 和权重双缓冲。 | [47 组板测](../../../evaluation/npu/reports/npu_p1_memory_board.csv) |
| P2 | 复用激活 RAM 加速部分 VALID 池化，增加非对称 2 倍双线性插值。 | [67 组板测](../../../evaluation/npu/reports/npu_p2_window_board.csv) |
| P3 | GAP 分组累加，最近邻放大复用行数据。该版 LUT、裁剪和拼接的专用路由缓存已由后续卷积行缓存取代。 | [算子对比](../../../evaluation/npu/reports/npu_p3_stream_compare.csv) |
| P4 | 用 2 KiB 缓冲复用普通 3×3 卷积输入行，连续读 tap 并重叠部分权重装载。 | [ResNet8 逐层计数](../../../evaluation/npu/reports/npu_p4_dense_resnet8.csv) |
| P5 | 新增第 22 条指令 EW、H/W/C 广播和通道视图。MUL 改走共享后处理通路。 | [逐元素与视图](../../../evaluation/npu/reports/npu_p5_ew_board_pairs.csv) |
| P6 | DENSE3 和 DW 支持矩形窗口、独立步长与膨胀率。统一残差、裁剪、SiLU 顺序，收窄累加器。 | [窗口](../../../evaluation/npu/reports/npu_p6_windows.csv) · [融合](../../../evaluation/npu/reports/npu_p6_fusion.csv) · [资源](../../../evaluation/npu/reports/npu_p6_resources.csv) |
| P7 | 沿用 64 B 描述符和 22 条指令。编译器按预取代价选择融合，消除可省的复制，重排单通道输入并改写部分窗口。 | [模型](../../../evaluation/npu/reports/npu_p7_summary.csv) · [配对](../../../evaluation/npu/reports/npu_p7_pairs.csv) · [窗口](../../../evaluation/npu/reports/npu_p7_windows.csv) |

## 同一输入的历史周期

[历史表](../../../evaluation/npu/reports/npu_p7_history.csv)以 FudanPed00001 为输入，核对了最终输出 CRC32。单位为千周期。P6 基线使用同一轮板测中的原始程序，避免把不同硬件和编译优化的影响混在一起。

| 模型 | P0 | P1 | P2 | P3 | P4 | P5 | P6 基线 | P7 | P7 相对 P0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VWW | 1,113.7 | 952.6 | 952.6 | 945.7 | 945.7 | 945.9 | 945.7 | 945.7 | −15.08% |
| ResNet8 | 1,420.8 | 1,122.5 | 1,122.5 | 1,119.3 | 910.4 | 910.5 | 910.4 | 883.3 | −37.83% |
| MobileNetV2 | 33,616.0 | 30,946.9 | 30,946.9 | 30,914.1 | 30,914.1 | 30,915.5 | 30,194.9 | 29,970.2 | −10.85% |
| EfficientNet-Lite0 | 38,884.2 | 34,018.2 | 34,018.2 | 33,984.7 | 33,984.7 | 33,986.8 | 33,984.7 | 33,899.6 | −12.82% |

## 同一位流上的软件收益

板卡为 Tang Nano 20K，NPU 54 MHz、Ibex 27 MHz。视觉模型每版三张图各执行两次，KWS 每版五个量化 MFCC 各执行三次。下表为 NPU 平均值，不含串口、特征提取和 CPU 打包。DMA 字节减少量为负值时表示流量增加。

| 网络 | 同板基线 → P7 指令 | 基线周期 | P7 周期 | P7 时间 | 周期变化 | 减少 DMA 字节 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VWW | 30 → 30 | 945,731 | 945,732 | 17.514 ms | 持平 | 0 |
| ResNet8 | 17 → 14 | 910,409 | 883,310 | 16.358 ms | −2.98% | 57,344 |
| MobileNetV2 | 56 → 63 | 30,194,929 | 29,970,216 | 555.004 ms | −0.74% | −181,888 |
| EfficientNet-Lite0 | 61 → 59 | 33,984,692 | 33,899,647 | 627.771 ms | −0.25% | 213,248 |
| KWS | 12 → 12 | 399,336 | 332,787 | 6.163 ms | −16.67% | 19,840 |

- ResNet8 的 2.98% 以原来的 17 条指令为基线。在同一张图上，对照已手工融合一次的 16 条程序，P7 周期进一步减少 1.39%。
- MobileNetV2 拆开 7 处融合后重获权重预取，搬运量增加但时间减少。Lite0 只融合 2 处。强制融合 9 处的周期反而升至约 3,435 万。[调度代价](../../../evaluation/npu/reports/npu_p7_cost.csv)记录了选择依据。
- KWS 以 2×2 空间重排把首层 10×4、步长 2 改为 5×2、步长 1。[50 对独立打包计时](../../../evaluation/npu/reports/npu_p7_pack.csv)从 296.15 降至 149.14 µs。分别加上提交至完成的均值，估计总耗时从 7.700 降至 6.320 ms。两段独立计时，未测连续音频链路。
- ped035 自动合并 29 处 SiLU 和 4 处拼接，128 条降至 95 条，周期减少 6.25%，与此前手工版相当。
- [34 张定向图](../../../evaluation/npu/reports/npu_p7_graphs.csv)的可编译数由 27 增至 34。[30 组窗口边界](../../../evaluation/npu/reports/npu_p7_boundaries.csv)由 10 增至 17，允许权重展开到 16 倍后为 20。测试范围限于这些图和固定样本，不能推导完整数据集准确率。

## 数据来源及复核

- P6 的 [338 次运行](../../../evaluation/npu/reports/npu_p6_board.csv)包含历史对照，回读 838,476 B。[原始串口记录](../../../evaluation/npu/reports/npu_p6_board_uart.txt)保留了当时各构建信息。
- P7 的 [241 次运行](../../../evaluation/npu/reports/npu_p7_board.csv)包含 82 次模型、24 次视图和检测、59 次逐元素、76 次窗口测试，回读 802,964 B。另有 [NPU 日志](../../../evaluation/npu/reports/npu_p7_board_uart.txt)和 [CPU 打包日志](../../../evaluation/npu/reports/npu_p7_pack_uart.txt)。结束后另行恢复固件时 COM27 未应答，恢复尝试未计分。
- 当时 P6 位流的 SHA-256 为 `b3552a5c93327d85deee64584988f1922fc23a4542192b82b19d774bb62ed90b`。合并 RTL 后用同版 Gowin 重新布局布线，两份 `.fs` 只在 `//Created Time` 注释上有差异。去掉 `//` 开头的头部行并保留原始行尾，配置数据的 SHA-256 均为 `89b86bf57231094cceac746d6d854481e344fbe052b819e842689634cf6a6a2c`。
- [验证流程](npu_verification_zh.md)给出现行测试方法。[U55 对比](npu_vs_u55_32_zh.md)区分实测和估算。[报告目录](../../../evaluation/npu/reports/README.md)保留各阶段的 CSV、UART 与分析结果。
