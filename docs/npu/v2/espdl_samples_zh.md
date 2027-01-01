# ESP-DL 样例的任务输出对照

对 [ESP-DL 固定提交](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52) 的 31 份已转换模型各跑一份上游图片或裁剪。**S3 的 15 份样例在全部 119,245 个逻辑输出码上与主机参考一致。P4 的 16 份样例有 314,916 / 395,485 个输出码不同，最大绝对差为 66。** 两份 P4 分类样例的第一名和 OCR 样例的最终文字仍保持一致。

[逐包结果和各检测头的明细](../../../evaluation/npu/v2/reports/espdl_semantics.csv)比较两条主机路径。ESP 列使用原始 `.espdl` 图及对应 P4 或 S3 舍入规则的 NumPy 计算值。Tiny 列从 v2 C 模型的 `sample_0.gold` 去掉通道填充、合并分片后取得。再次直接解码本轮 FPGA 回读的数据，所有样例均复现同一结果表。这里没有使用 ESP 芯片实测输出，也没有按标注数据集计算精度。下文的相同、相似度和交并比都只衡量两条计算路径在这些输入上的一致程度。

## 分类、特征与文字

| 模型 | 目标 | ESP 第一名 | Tiny 第一名 | 前五名共有类别数 |
| --- | --- | --- | --- | ---: |
| ImageNet MobileNetV2 | P4 | 281 tabby | 281 tabby | 4 |
| ImageNet MobileNetV2 | S3 | 281 tabby | 281 tabby | 5 |
| 手势 MobileNetV2 | P4 | 10 no_hand | 10 no_hand | 4 |
| 手势 MobileNetV2 | S3 | 10 no_hand | 10 no_hand | 5 |

类别编号从 0 开始，按输出码降序取前五名，同分取编号较小者。P4 的 ImageNet 样例中，ESP 的前五名包含 `282 tiger_cat`，Tiny 对应为 `287 lynx`。手势样例直接使用中心裁剪，跳过手部检测。两条路径都给出了 `no_hand`，不能据此判断手势识别是否正确。类别名来自上游的 [ImageNet 类别表](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/esp-dl/vision/classification/imagenet_category_name.hpp)和[手势类别表](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/esp-dl/vision/classification/hand_gesture_category_name.hpp)。

| 特征网络 | 维度 | P4 余弦相似度 | S3 余弦相似度 |
| --- | ---: | ---: | ---: |
| 人脸 MBF | 512 | 0.968995 | 1.000000 |
| 人脸 MFN | 512 | 0.982998 | 1.000000 |
| 行人 ReID OSNet | 512 | 0.989444 | 1.000000 |

这里的两个向量来自**同一个输入、同一份模型**。输出使用单一指数，因此正比例缩放在余弦计算中抵消。人脸样例省略关键点对齐，行人样例省略行人检测。相似度只反映数值改动对该向量方向的影响。

P4 OCR 识别器使用上游演示图中的手工单行裁剪。将 6 个物理输出合并为 `[1,40,6906]` 后，40 个时间步有 38 个最大类别索引相同。按[上游 CTC 解码规则](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/pp_ocr_v6/pp_ocr_v6_rec_postprocessor.cpp)逐步取第一个最大值，合并连续重复编号，去除编号 0 的空白符，两条路径都得到 **示例分区B**。该样例未运行文本检测或透视矫正。

## 检测

每个分数头先选第一个最高分位置，再按反量化后的分数选出全局最高候选。P4 的 10 份检测样例中，7 份的全局最高分位置相同，27 个分数头中有 22 个头的位置相同。两条路径各自最高分候选框的平均 IoU 为 0.975044，最低为 0.921331。S3 的 27 个头均同位，10 份最高分候选框的 IoU 均为 1。

| P4 样例 | 分数头同位数 | ESP 最高分 | Tiny 最高分 | 最高分框 IoU |
| --- | ---: | ---: | ---: | ---: |
| ESPDet 猫 224 | 3/3 | 0.9099 | 0.9099 | 0.981481 |
| ESPDet 犬 224 | 3/3 | 0.9363 | 0.9325 | 1.000000 |
| ESPDet 人脸 224 | 2/3 | 0.8991 | 0.8991 | 0.955818 |
| ESPDet 手 224 | 3/3 | 0.6792 | 0.6225 | 0.968750 |
| ESPDet 猫 416 | 2/3 | 0.6792 | 0.7311 | 0.991736 |
| ESPDet 犬 416 | 1/3 | 0.9497 | 0.9497 | 1.000000 |
| ESPDet 人脸 416 | 2/3 | 0.9099 | 0.9149 | 0.972691 |
| 人脸 MNP | 1/1 | 0.9669 | 0.9850 | 0.921331 |
| 人脸 MSR | 2/2 | 0.7186 | 0.7186 | 0.974384 |
| 行人 Pico | 3/3 | 0.8795 | 0.8795 | 0.984247 |

CSV 的 `esp_peak` 和 `tiny_peak` 按“分数头 / 行 / 列 / 通道”编码，均从 0 开始。`peaks` 存放每个头的峰值位置、并列数量、量化分数码、换算分数、框坐标和 IoU。P4 犬 416 的 ESP 参考有两个并列最高点，首个峰值与 Tiny 相差一行，两者解出的框相同。

分数和框的换算取自[上游检测后处理](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/esp-dl/vision/detect)。ESPDet 用 sigmoid 和四边距离。行人 Pico 对分数开平方，四边距离分别用 8 档 softmax 加权求和。MSR 用 sigmoid 和对应锚框偏移。MNP 在单个中心裁剪上使用两个 logits 的最大 softmax 值，其峰值通道不代表独立的人脸标签。所有框均使用网络输入平面内的连续坐标，裁到输入边界再计算 IoU。未设置分数阈值，未运行非极大值抑制，也未将结果映射回原图。因此这些数值不能用来推算召回率或 mAP。

## 复现

在仓库根目录按[工具说明](../../../tools/tinynpu/v2/espdl/README.md)准备环境。上游需包含模型、样例图片、`esp-dl/vision/classification` 的两个类别表及 `models/pp_ocr_v6/pp_ocr_v6_dict.hpp`。每个包的目录名由目标、下划线和去掉扩展名的模型名组成。已有 `work/espdl/packages` 时只需执行核验命令。

```sh
export OPENBLAS_NUM_THREADS=1
python -B -m evaluation.npu.v2.espdl.semantics --check
```

从空目录重建时，可使用以下命令生成独立包和另存的报告。需要保留同一提交的 [55 份模型清单](../../../evaluation/npu/v2/reports/espdl_inventory.csv)。批量转换会额外生成一个本地测试套件目录。

```sh
python -B -m dv.npu.v2.espdl v2_espdl_sample_rebuild --output work/espdl/rebuild
python -B -m evaluation.npu.v2.espdl.semantics --packages work/espdl/rebuild \
    --output work/espdl/rebuild_semantics.csv
```

[复现脚本](../../../evaluation/npu/v2/espdl/semantics.py)核对模型、图片、逻辑输入和软件包摘要，重新生成物理输入并逐字节比对，随后运行 P4 或 S3 主机参考图。Tiny 输出直接读取 C 模型生成的物理字节。两侧的逻辑输出摘要都必须与包内记录一致。报告保留各模型的来源、输入和 `.gold` 的 SHA-256，便于定位换样、换包和量化策略变化。
