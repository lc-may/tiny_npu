# TinyNPU v2 逐张量量化核验

在 ResNet8 和 EfficientNet-Lite0 各三份固定输入上，v2 C 模型的六份分类概率向量均与 LiteRT 2.1.2 `BUILTIN_REF` 逐字节相同。复测使用 P7 的融合顺序、原始权重和偏置，显式开启卷积双舍入、残差 Q16 求和和同量化域平均池化的原码舍入。FC 和 Softmax 保留原算法。

## 主机复跑

从仓库根目录进入 Linux 或 WSL，使用带 `cc` 和 [U55 Python 依赖](../../../sdk/app/u55_models/tools/requirements.txt)的环境。需有原始 TFLite 文件、`work/p7/models` 中的基线命令与逐层参考，以及 `work/p1/p7_resnet8`、`work/p1/p7_lite0`。缺归档时按 [v1 验证指南](../v1/npu_verification_zh.md)准备模型和 P7 数据。

`v2_exact` 与 `v2_add16` 目录已有时只执行最后一条 Python 命令。首次生成时运行全部命令。

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m dv.npu.v2.q31 v2_exact --gap-raw --add16
python -B -m dv.npu.v2.q31 v2_add16 --all-pairs
python -B -m dv.npu.v2.q31 --verify-exact
```

[验证脚本](../../../dv/npu/v2/q31.py)在临时目录重建金标，核对已有计划、输入、参数、命令和输出的摘要，再调用 `tn2_model_run`。每条命令结束后立即复制输出，避免下一条命令复用地址。任一不匹配都会中止。成功后更新[逐条报告](../../../evaluation/npu/v2/reports/v2_quant_exact.csv)，保留原有测试包、DV 记录和板测数据。

只检查 ADD16 编译入口时可运行 `python -B -m tools.tinynpu.v2.graph.add16_selftest`，无需模型归档。编译器先按 TFLite 的 binary32 格式存取三个张量尺度，再用 binary64 计算比例。尺度为 `(0.15, 0.2, 0.1)` 且零点全为 0 时，直接用双精度小数搜索得到的系数在输入 `(57, -89)` 上给出 −93，LiteRT 给出 −92。当前搜索无法对该量化域通过全码校验，会拒绝生成 ADD16。

## 如何读报告

| 范围 | C 模型输出 | 与 LiteRT 对照 | LiteRT 有效字节 |
| --- | ---: | ---: | ---: |
| EfficientNet-Lite0 | 177 / 177 | 177 / 177 | 20,533,392 |
| ResNet8 | 42 / 42 | 36 / 36 | 258,300 |
| 12 个独立 ADD | 12 / 12 | 12 / 12 | 786,432 |
| 有符号半值与 INT32 饱和边界 | 2 / 2 | 使用有理数金标 | — |

- `graph` 的 **219** 个物理输出与 [NumPy 重放](../../../evaluation/npu/v2/design/rounding.py)逐字节比较，包含补齐通道。ResNet8 每张图的两个采样命令由编译器插入，`tensor` 为负，故有 **213** 个输出可直接与原图核对，共 20,791,692 个有效字节。Lite0 的 UINT8 输入输出边界与内部 INT8 相差 128 个码。
- `base_cmd` 指向未融合图的命令索引。`fused=1` 时比较残差相加后的结果。此前[舍入实验](../../../evaluation/npu/v2/reports/v2_rounding_study.csv)的 228 个逻辑张量还包含 15 个被 P7 融合隐藏的中间卷积输出。
- `pairs` 从原模型复制 ADD 的算子版本、量化参数和激活选项，构造输入为 `[1,128,128,4]` 的独立 LiteRT 模型。每层覆盖 256 × 256 对有序输入，同时核对 NumPy 和 C 模型。`edge` 单独检查正负半值与 INT32 两端的饱和、相加和抵消。`litert_equal` 空白表示该行没有 LiteRT 对照。

## 算法与适用范围

1. [卷积量化](../../../tools/tinynpu/v2/graph/q31.py)使用每通道 `shift[5]` 选择双舍入。先对带偏置的乘积计算 `floor((p + 2^30) / 2^31)`，再右移 0～31 位，半值远离零。未选通道保持单舍入。仅开启卷积双舍入时，六份输入只有四份 Top-1 与 LiteRT 相同。
2. [ADD16 编译](../../../tools/tinynpu/v2/graph/add16.py)用 `D15[5]` 标记 ADD、EW ADD 或融合残差。两支分别缩放至有符号 INT32 的 Q16 值，宽位相加，除以 65,536，半值远离零，最后加输出零点并裁剪。编译器逐层校验全部输入对。最近系数不符合时，固定一侧，求另一侧乘数的可行区间，重新全量校验。无法证明相等时拒绝该优化。
3. 同量化域的全局 `AVERAGE_POOL_2D` 仅将该条 GAP 的局部零点设为 0，后继命令沿用原量化参数。不能直接推广到跨域池化或 `MEAN`。

## 实板回读

在 Tang Nano 20K 上使用 54 MHz NPU、位流 `c3192d48…` 和运行标识 `slim02`。下表的周期是各输入一次执行的实板均值。核验包含完整输出向量。

| 实板用例 | 输入 | 读回字节 | 平均周期 | 结果 |
| --- | ---: | ---: | ---: | --- |
| [ResNet8](../../../evaluation/npu/v2/reports/v2_exact.csv) | 3 | 36 | 703,579 | 与 LiteRT 相同 |
| [EfficientNet-Lite0](../../../evaluation/npu/v2/reports/v2_exact.csv) | 3 | 3,000 | 25,863,717 | 与 LiteRT 相同 |
| [ADD 和 EW ADD](../../../evaluation/npu/v2/reports/v2_add16.csv) | 12 × 65,536 对 | 786,432 | 每层见逐例记录 | 与 LiteRT 相同 |
| [正负半值和饱和](../../../evaluation/npu/v2/reports/v2_exact.csv) | 2 | 32 | 172 | 与有理数金标相同 |

[整网串口记录](../../../evaluation/npu/v2/reports/v2_exact_uart.txt)和 [ADD 串口记录](../../../evaluation/npu/v2/reports/v2_add16_uart.txt)保存每次执行的位流、模拟签名、状态、DMA 和读回校验。C 与 RTL 逐层比对，板上核对最终输出。全输入证明限于所列 12 个 ADD 量化域。两个模型使用同三张照片，六份输入不能确定数据集精度或其他模型的逐层一致性。详见[紧凑版三端回归](compact_zh.md)。
