# 整图样本的任务输出与量化差异

[ESP-DL 总览](espdl_zh.md) · [33 份任务输出](../../../evaluation/npu/v2/reports/v2_opt_semantics.csv) · [A+B 板测摘要](../../../evaluation/npu/v2/reports/v2_ab_pure_models.csv) · [早期 31 份记录](../../../evaluation/npu/v2/reports/espdl_semantics.csv)

三端一致性与 ESP 数值对照回答不同问题。下表对比主机 NumPy 按 ESP 目标舍入执行原图的结果与 TinyNPU C 模型的逻辑输出。已按模型名核对 33 份 P2 语义记录和 A+B 板测记录，源文件、输入和最终物理输出的 SHA-256 均匹配。未在 ESP 芯片重新采集输出。

| 导出目标 | 文件数 | 逻辑输出码数 | 与 ESP 参考不同 | 最大绝对差（码） |
|---|---:|---:|---:|---:|
| P4 | 17 | 697,885 | 478,346 | 66 |
| S3 | 16 | 421,645 | 0 | 0 |

P4 的参考在半值处取偶，TinyNPU 中部分算子采用半值远离零。误差可沿网络传播。[转换工具](../../../tools/tinynpu/v2/espdl/README.md)列出各算子的舍入规则。每份文件仅测一个输入，S3 的相同结果也只覆盖这些样本。

## 分类、特征与文字

- ImageNet MobileNetV2 在两条路径均输出 `281 tabby`。手势 MobileNetV2 均输出 `10 no_hand`。两份 P4 分类的前五名各有 4 个共同类别，S3 各有 5 个。手势输入采用中心裁剪，跳过了手部检测。
- 对同一输入的两条路径计算向量余弦相似度。P4 人脸 MBF、MFN 和行人 OSNet 分别约为 0.9690、0.9830、0.9894，S3 均为 1。人脸未做关键点对齐，行人未运行前级检测。
- OCR S8 从运单裁出 `[456,418,600,456)`。六个物理输出合并为 `[1,40,6906]`，有 38 个时间步的最大类别相同。按 CTC 合并重复并去掉空白后，两条路径都得到“示例分区B”。[宽位识别和检测](espdl_audio_ocr_zh.md)单独验证。

## 检测

每个分数头取首个最大值，再以反量化分数选全局候选。P4 的 11 个检测样本中，共 30 个分数头有 22 个峰值位置相同。两条路径各自最高分候选框的平均 IoU 为 0.970261，最低为 0.921331。S3 的 30 个头均同位，11 对候选框 IoU 均为 1。这项比较未使用标注框。

CSV 的 `esp_peak` 和 `tiny_peak` 依次编码分数头、行、列和通道，从 0 开始。`peaks` 保留并列数、量化码和解码坐标。不同的峰值位置仍可能得到同一框。

## 复现

按 [P2 输入包准备](espdl_p2_zh.md#复现与审计)生成六组输入包后，在 WSL 运行。第一条命令从包内 C 模型输出恢复逻辑张量并核对 NumPy 图。第二条复查 A+B 的整图归档。

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m evaluation.npu.v2.espdl.semantics --p2 --check
python -B -m evaluation.npu.v2.espdl.pure --check
```

[语义脚本](../../../evaluation/npu/v2/espdl/semantics.py)记录每个包的 `source_sha256`、`input_sha256` 和 `gold_sha256`。最后一项可与 A+B 同名模型的 `board_sha256` 直接比较。
