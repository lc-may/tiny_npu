# YOLO11 与 YOLO26 的单图检查

[ESP-DL 总览](espdl_zh.md) · [COCO-320 整图](espdl_p2_zh.md) · [YOLO26 的 A+B 分工](espdl_native_zh.md)

本页覆盖 8 份 YOLO11 640 和 4 份 YOLO26 512/640，均需主机协同。A+B 串口调度分别实测 [97 包](../../../evaluation/npu/v2/reports/v2_ab_y11.csv)和 [110 包](../../../evaluation/npu/v2/reports/v2_ab_y26.csv)。以下检测指标由 NumPy 参考和主机后处理得到，仅用于检查输入布局与解码。

## 输入与解码

三个 YOLO11 示例使用相同的 `bus.jpg`。Pillow 解码 RGB，按比例最近邻缩放，居中填充 114，按通道除以 255 并按输入指数量化。三个输出尺度的步幅为 8、16 和 32。

- **YOLO11**　每条边对 16 个离散值做 Softmax 加权求和。分数阈值 0.25，跨类别 NMS 阈值 0.7，最多 10 个框。姿态可见性阈值为 0.5。分割按掩码系数与原型的点积在框内取正值，最近邻还原至原图。
- **YOLO26**　直接回归四边距离，每格保留最高分类分数，阈值 0.25，最多 32 个框，跳过 NMS。

## 单图结果

以[检测示例](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/examples/yolo11_detect/README.md)的三名主要行人和公交车为参照。12 份模型均找到三人，含公交车类别的 8 份也找到公交车。每个主要目标要求同类、分数 ≥ 0.5、IoU ≥ 0.75，44 个匹配框最低 IoU 为 0.9278。

- YOLO11 P4 检测得到公交车框 `[2,113,400,367]`，示例为 `[2,115,399,366]`。YOLO26 P4 512 得到 `[68,108,447,350]`，这里采用模型输入坐标。未确认上游 YOLO26 的 JPEG 与本次输入逐字节相同。
- P4 pose v2 的左、中两人鼻尖为 `[67,222]`、`[145,222]`。回归要求这两人鼻尖误差 ≤ 15 像素，可见点各 ≥ 12。右侧行人遮挡严重。
- 分割按[示例](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/examples/yolo11_seg/README.md)公布的前景面积检查，允许 15% 相对偏差。公开日志无法验证逐像素 IoU，单图也不能估计 COCO mAP。

## 输入、运算和复现

按[固定版本准备](espdl_zh.md#复现)执行。第一条命令保存每个框、关键点和掩码面积。第二条检查动态 MatMul 的切分、通道对齐和舍入。最后一条在 `compute` 调度下返回真实的 C 分段输出，与 NumPy 对照。A+B 的 `native` 和 `native-uart` 复测见[全库步骤](espdl_ab_all_zh.md#复核)。

```sh
export OPENBLAS_NUM_THREADS=1
python -B -m dv.npu.v2.espdl_yolo --output work/espdl/yolo.json
python -B -m dv.npu.v2.dynamic
python -B -m dv.npu.v2.espdl_yolo --check-c
```
