# LT-DETRv2-S 的主机协同与检测检查

[ESP-DL 总览](espdl_zh.md) · [逐节点分工](../../../evaluation/npu/v2/reports/v2_ab_native_nodes.csv) · [实板程序包](../../../evaluation/npu/v2/reports/v2_ab_vision.csv)

两份 P4 图的原始常量各超过板上 8 MiB SDRAM。A+B 的 `native` 调度在 C 模型下放每图 325 个节点，其中 44 个 S8 Conv、156 个 S8 Gemm 和 **101 个 W8A16 Gemm**。512 和 640 的主机节点分别有 732 和 735 个。`native-uart` 每图仅实测 10 个节点、10 个包，不能与 ESP 整网延时相除。

## 算子与误差边界

[切块器](../../../tools/tinynpu/v2/espdl/tiling.py)按输出反推重叠输入，首层把 2×2 RGB 像素重排为 12 通道。S8 Gemm 按独立行打包为 PW 像素，保留完整 K。宽位投影由[点积生成器](../../../tools/tinynpu/v2/espdl/native.py)分包。[主机专用模块](../../../tools/tinynpu/v2/espdl/ltdetr.py)每图处理下列 56 个节点。

| 主机算子 | 每图次数 | 计算约定 |
|---|---:|---|
| RotaryEmbedding | 24 | 按每头前后半段配对，应用导出的正弦和余弦缓存 |
| Attention | 17 | 每次至多处理 128 行查询，沿完整键序列做稳定 softmax。640 取图内系数，512 取 1/√d |
| ProposalTopKSelect | 1 | 按最大类别分数选 300 个候选，同步收集特征、类别和锚框 |
| MSDeformableAttention | 4 | 三层分别取 3、6、3 个样本，双线性插值，越界贡献为零 |
| GatedLayerNorm | 4 | sigmoid 插值，双路加权后沿通道归一化并仿射变换 |
| DFineBoxDecode | 4 | 按回归尺度恢复四边，再转换为中心和宽高 |
| InverseSigmoid | 1 | 截断概率并按图内 epsilon 保护分子与分母 |
| TopK | 1 | 保留四个最大值及 INT64 索引，同分时优先原索引小的项 |

自定义 Attention 的内部点积未计入显式 Conv、Gemm、MatMul 覆盖率。主机浮点计算、JPEG 解码和同分排序也可能影响结果。

## 官方图片结果

采用[官方示例](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/examples/ltdetrv2)的 640×640 `main/bus.jpg`。按上游代码将 RGB 直接缩放至模型分辨率，按通道减去 `(123.675, 116.28, 103.53)` 并除以 `(58.395, 57.12, 57.375)`。输入 `images` 量化为 INT8，指数为 −5。

两份图输出顺序相反，按名字读取 `logits[1,300,80]` 和 `boxes[1,300,4]`。前者为 INT16，乘以 2⁻¹¹ 后取 sigmoid 得到各类别置信度。后者为 INT16，乘以 2⁻¹⁴ 后将归一化中心坐标和宽高还原为原图的 `(左,上,右,下)`。按 IoU 匹配目标，保留小数坐标便于检查量化偏差。

在官方 0.4 阈值下，640 参考图与公开示例均检出 1 辆公交车和 4 名行人。五对框的 IoU 均超过 0.97，最大置信度绝对差约为 0.03843。官方只公布了 640 示例结果。512 的五个最高分检测与相同原图上的五个目标匹配，和官方 640 框的最小 IoU 约为 0.796。左边缘行人分数接近阈值，比较两种分辨率时应保留这一差异。

## 复现

按[源文件准备步骤](espdl_zh.md#复现)执行。下列命令分别验证专用算子、P2 串口调度、P2 计算优先调度及切块边界。A+B 的 `native` 和 `native-uart` 使用[全库复核](espdl_ab_all_zh.md#复核)。

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m dv.npu.v2.ltdetr --unit-only
python -B -m dv.npu.v2.ltdetr --policy uart
python -B -m dv.npu.v2.ltdetr --policy compute
python -B -m dv.npu.v2.tiling
```

[图级测试](../../../dv/npu/v2/ltdetr.py)按类别和框位置检查一一对应关系，640 要求 IoU ≥ 0.90、置信度绝对差 ≤ 0.06，512 与官方 640 框跨分辨率比较要求 IoU ≥ 0.70。这些是本项目的回归容差。两种策略都使用下发片段的真实 C 回读值继续执行后续节点。`--unit-only` 仅运行八种算子的构造用例。分块测试另覆盖图像接缝、非对称补边、TDNN 空洞率 2 和 3、超长行及大 K。
