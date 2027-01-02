# TDNN 与 PP-OCRv6 的样本如何验证

[ESP-DL 总览](espdl_zh.md) · [A+B 逐节点分工](../../../evaluation/npu/v2/reports/v2_ab_native_nodes.csv) · [TDNN 板测](../../../evaluation/npu/v2/reports/v2_ab_tdnn.csv) · [OCR 与 LT-DETRv2 板测](../../../evaluation/npu/v2/reports/v2_ab_vision.csv)

## A+B 覆盖

| 模型 | `native` 在 C 模型下放的节点 | `native-uart` 每份实测 | 主机保留的工作举例 |
|---|---|---|---|
| TDNN 3 s、6 s | 各 7/22，含 S16 首层 Conv 和 Gemm | 5 个节点，5 包 | 统计池化、开方、除法和重定量 |
| OCR 检测 S8 | 118/184，含 85 个 Conv | 59 个节点，23 包 | 插零、重排、部分门控与归约 |
| OCR 识别 S16，宽 320、640 | 各 39 个节点，37 个 Conv、2 个 MatMul | 6 个节点，12 包 | LUT、池化、均值和转置 |

另有宽 320 的 OCR 识别 S8 走[整图路径](espdl_samples_zh.md)。下文的任务输出来自独立回归。声纹和文字识别使用 `compute` 的主机与 C 模型协同，检测使用 NumPy 参考。A+B 板测仅核对串口调度所选[分段及其重放结果](espdl_staged_zh.md)。

## 声纹比对

[音频前端](../../../tools/tinynpu/v2/espdl/audio.py)读取 16 kHz 单声道 PCM，取 300 或 600 帧。每帧 400 点、步长 160，预处理后做 512 点 FFT、80 维对数 Mel 和逐频带去均值，再量化为 INT16。用[上游录音](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/examples/speaker_verification) A 注册，512 维向量余弦相似度超过 0.25 判为同一人。

| 模型 | A 的非零输入码 | A 的非零声纹码 | A/B 同一人 | A/C 不同人 |
|---|---:|---:|---:|---:|
| `sv_tdnn_tiny_3s` | 23,995 / 24,000 | 497 / 512 | 0.655300 | 0.001218 |
| `sv_tdnn_tiny_6s` | 47,995 / 48,000 | 497 / 512 | 0.733875 | 0.034212 |
| 上游默认 6 秒示例日志 | — | — | 0.7300 | 0.0378 |

两种时长均正确区分 B 和 C。四次判定不足以评估等错误率。

## PP-OCRv6 检测

[检测参考](../../../dv/npu/v2/wide.py)把 750×1,170 样图缩放至 472×736，右侧填 127，按 BGR 归一化和量化。736×736 输出中有 21,534 个像素大于码值 13。八邻域连通域去掉一个孤立像素后，余下 27 个与公开区域一一对应。此处只检验前景覆盖。

## PP-OCRv6 识别

直接从[上游图片](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/examples/pp_ocr_v6)裁出文字，跳过检测和透视校正。坐标左上含、右下不含。BGR 输入双线性缩放至高 48，右侧补零。CTC 每步在 6,906 类中取最大值，合并连续重复并删除空白 0。置信度为发射字符的 Softmax 概率平均值。

| 识别模型 | 裁剪框 (x0, y0, x1, y1) | 有效宽度 | CTC 步数 | 解码结果 | 平均置信度 |
|---|---|---:|---:|---|---:|
| `pp_ocr_v6_rec_s16` | (456, 418, 600, 456) | 182 | 40 | 示例分区B | 0.999720 |
| `pp_ocr_v6_rec_s16_w640` | (456, 418, 600, 456) | 182 | 80 | 示例分区B | 0.999474 |
| `pp_ocr_v6_rec_s16_w640` | (103, 1057, 373, 1075) | 640 | 80 | 快递员可用该安全号码联系收件人 | 0.999984 |

## 复现

按[固定版本准备](espdl_zh.md#复现)后在 WSL 运行。[声纹回归](../../../dv/npu/v2/audio.py)检查六个嵌入和四个判定。[OCR 回归](../../../dv/npu/v2/digits.py)另遍历全部 65,536 个 INT16 码的拆分与还原。`--wide` 仅检查早期 INT8 部分积方案的小型用例。

```sh
export OPENBLAS_NUM_THREADS=1
python -B -m dv.npu.v2.audio --upstream work/espdl/upstream
python -B -m dv.npu.v2.digits --upstream work/espdl/upstream
python -B -m dv.npu.v2.wide --upstream work/espdl/upstream
python -B -m dv.npu.v2.digits --wide --upstream work/espdl/upstream
```
