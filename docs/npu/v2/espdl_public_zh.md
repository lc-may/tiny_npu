# ESP-DL 官方模型数据与计时范围

基于 Espressif [ESP-DL 的固定提交](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models) `11edaa0007937e5a5173cc5d16f1caf828111c52`。[公开数据表](../../../evaluation/npu/v2/reports/espdl_public.csv)覆盖模型库的 20 个组件中含有模型包的 17 个，共 55 个 `.espdl` 文件。其余 3 个组件单列在下方。清单限于 `models/`，不重复统计示例、教程里的副本。

85 条官方计时中，ESP32-P4 有 35 条，ESP32-S31 有 26 条，ESP32-S3 有 24 条。81 条来自组件 README 的 `model(ms)`，另 4 条来自 DOAnet 组件引用的实测报告。这里没有 TinyNPU 实测数据。官方计时无法证明两端使用相同输入字节、相同编译选项或相同输出，跨设备比较应明示范围。

## 按组件查看

表中数字是单次模型执行的毫秒数。范围表示同一组件内不同模型、芯片设置或固件版本的最小至最大值，不能当作重复测试的抖动。破折号表示未找到该组合的官方计时。每行链接指向固定版本的原文。

| 组件 | 文件 | 计时 | P4 | S31 | S3 | 准确度与限制 |
|---|---:|---:|---:|---:|---:|---|
| [cat_detect](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/cat_detect/README.md#L13) | 4 | 6 | 45.4–174.1 | 79.4–277 | 120.3–418.4 | COCO2017 猫类 mAP50–95，224 和 416 分开 |
| [dog_detect](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/dog_detect/README.md#L13) | 4 | 6 | 45.4–177.2 | 79.8–280.7 | 121–422.7 | COCO2017 犬类 mAP50–95 |
| [hand_detect](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/hand_detect/README.md#L13) | 2 | 3 | 45.3 | 79.2 | 120.1 | 自定义验证集 mAP50–95 |
| [hand_gesture_recognition](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/hand_gesture_recognition/README.md#L13) | 2 | 3 | 23.8 | 43 | 69.2 | 准确度未列。预处理使用完整 gesture.jpg |
| [human_face_detect](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/human_face_detect/README.md#L12) | 8 | 12 | 2.3–176.9 | 3.5–281.2 | 5.9–422.1 | 自定义验证集。MSR 生成候选框，每个候选框调用一次 MNP，MNP 行的 mAP 属于整条两阶段链路 |
| [human_face_recognition](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/human_face_recognition/README.md#L12) | 4 | 6 | 81.5–146.2 | 155–277.1 | 252.1–464.7 | IJB-C 在 FAR 为 1E-4 时的 TAR，MFN 90.03%，MBF 93.94%。按模型公布 |
| [imagenet_cls](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/imagenet_cls/README.md#L12) | 2 | 6 | 125.1–164.6 | 292.2–302.1 | 389.7–437.9 | ImageNet 验证集 Prec@1。单核与多核独立记录，S31 只有一个核有 SIMD |
| [pedestrian_detect](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/pedestrian_detect/README.md#L12) | 2 | 3 | 45.9 | 75.8 | 113.3 | 未列准确度 |
| [person_reid](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/person_reid/README.md#L12) | 2 | 3 | 36.9 | 63.6 | 102.5 | 未列准确度 |
| [coco_detect](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/coco_detect/README.md#L13) | 4 | 6 | 312.5–1366 | 529.9–2199.4 | 961.5–3906.3 | COCO val2017 mAP50–95，320 和 640 分开 |
| [coco_pose](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/coco_pose/README.md#L13) | 4 | 6 | 1528.9–1541 | 2433.9–2455 | 4371.2–4422.9 | COCO mAP50–95，v1 默认量化，v2 量化感知训练 |
| [coco_seg](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/coco_seg/README.md#L16) | 2 | 3 | 1815.1 | 2875 | 4993.4 | COCO 框和掩码的 mAP50–95 分开记录 |
| [yolo26](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/yolo26/README.md#L15) | 4 | 6 | 929.8–1516 | 1557.6–2428.3 | 2348.2–3792.9 | COCO val2017 mAP50–95，512 和 640 分开 |
| [ltdetrv2](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/ltdetrv2/README.md#L10) | 2 | 4 | 4878.8–8577.6 | — | — | COCO val2017 mAP50–95。区分 256 KB 和 512 KB L2，外部 PSRAM 为 200 MHz |
| [pp_ocr_v6](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/pp_ocr_v6/README.md#L13) | 4 | 4 | 77.6–2023.1 | — | — | 未列准确度。检测按一张图计，识别按一条文本裁剪计。宽版取宽 415 的最长文本行 |
| [speaker_verification](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/speaker_verification/README.md#L12) | 2 | 4 | 93.9–180.3 | 202.5–388.6 | — | vox1-O-clean 量化后等错误率，3 秒 4.51%，6 秒 2.19%。按模型公布 |
| [doanet](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/examples/doanet/RESULTS.md#L260-L298) | 3 | 4 | 111.141–111.372 | 241.042 | 343.542 | 6 个 96 ms 块产生一次输出，72 次稀疏输出的角度平均绝对误差及 ±10°、±20° 命中率 |

### 没有模型包的组件

- [color_detect](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/README.md) 是颜色跟踪组件。该提交没有独立组件 README 和模型耗时。
- [feat_database](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/feat_database/README.md) 提供特征数据库接口，没有模型推理计时。
- [motion_detect](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/motion_detect/README.md#L3-L22) 对两帧图像做运动检测。其 12 条操作耗时与 FPS 保留如下，不写入按模型文件关联的 CSV。

| RGB888 宽×高 | 采样步长 | P4 毫秒 / FPS | S31 毫秒 / FPS | S3 毫秒 / FPS |
|---|---:|---:|---:|---:|
| 1280×720 | 1 | 86.75 / 11.53 | 117.88 / 8.48 | 197.01 / 5.08 |
| 1280×720 | 2 | 26.51 / 37.72 | 38.41 / 26.03 | 60.68 / 16.48 |
| 640×360 | 1 | 21.68 / 46.12 | 29.48 / 33.93 | 49.26 / 20.30 |
| 640×360 | 2 | 6.63 / 150.81 | 9.61 / 104.11 | 15.18 / 65.88 |

## 如何与本地结果关联

用相对于上游根目录的 `path` 关联文件，保留 `target` 和 `setting`。三列合起来唯一。一个 `p4` 文件可能有 P4 与 S31 两条计时，ImageNet 还分核数。模型名 `model` 采用表中去掉芯片后缀的名称，可与文件名不同。

- 组件 CMake 选择目录，例如 [cat_detect 的映射](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/cat_detect/CMakeLists.txt#L20-L23)。S31 复用 `p4` 的情况由构建规则证明。[YOLO26 示例](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/examples/yolo26_detect/main/CMakeLists.txt#L26-L52)也为 S31 选择 `p4`，默认文件是 512 版，640 版按同目录、同尺寸匹配。DOAnet 的三个目标则有[各自独立的导出文件](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/doanet/README.md#L7-L17)。
- `preprocess`、`inference` 和 `postprocess` 为原始毫秒值，`unit` 为 `ms`，对应的 `*_us` 按十进制乘 1000。推理比较只取 `inference_us`。原文写明 0.0 ms 时保留零，缺项留空。没有用 FPS、CPU 占空比或端到端时间反推。
- `metric` 和 `accuracy` 配对，第二组指标用 `metric2` 和 `accuracy2`。数值保留原表量纲。例如 mAP 的 0.663 与 TAR 表中的 90.03 不能直接相减。16 条计时没有单独准确度。另有 3 条 MNP 行只提供联合指标。预训练模型的准确度不能归给 TinyNPU 单图测试。
- `config`、`optimizer`、`precision_note`、`l2`、`flash_mb` 和 `psram_mb` 记录可确定的测试条件。不同组件的 PSRAM 时钟存在差别。OCR 说明笼统写了 int8，同时识别模型明确有 s16 文件，精度判断应检查实际张量类型。
- `source`、`metric_source`、`config_source` 和 `mapping_source` 为固定提交中的相对路径及行号。DOAnet 使用原报告中的平均模型时间，`first_output_ms` 单列首个结果的墙钟时间，`audio_duty` 是音频端到端占空比。P4 使用早期比较与[后续固件验证](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/examples/doanet/RESULTS.md#L386-L397)两行。S3 和 S31 的默认 10 步配置只列出包含前端的耗时或占空比，未混入 6 步模型耗时。

## 复跑与输入边界

在项目根目录使用 Python 3.10+ 和 Git。默认读取 `work/espdl/upstream` 的 Git 文件清单并核对固定提交。可用 `--work` 更换 `upstream` 所在的父目录。

```sh
python3 -B -m evaluation.npu.v2.espdl.public --check
python3 -B -m evaluation.npu.v2.espdl.public
```

第一条只校验归档，第二条重建 CSV。[提取脚本](../../../evaluation/npu/v2/espdl/public.py)核对提交树、现有模型文件、组件 README 和构建脚本的 Git 对象。稀疏工作区允许从本地对象库读取缺少的 CMake 文件。DOAnet 的四条人工摘录及 YOLO26 的示例映射受固定提交中两份文件的对象标识约束。复跑不下载文件，也不改动上游工作区。

[输入生成器](../../../tools/tinynpu/v2/espdl/inputs.py)为 10 个组件的 31 个图像模型准备单图 NHWC 输入。其中 30 个模型用 Pillow 解码示例 JPEG，按 [ImagePreprocessor](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/esp-dl/vision/image/dl_image_preprocessor.cpp) 和 [ImageTransformer](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/esp-dl/vision/image/dl_image_process.cpp#L803-L851) 的最近邻坐标规则缩放。量化采用[每通道归一化查表](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/esp-dl/vision/image/dl_image_norm_quant.hpp#L16-L30)和文件内输入指数，按[目标舍入配置](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/esp-dl/dl/dl_define_private.hpp#L44-L48)及[舍入实现](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/esp-dl/dl/tool/include/dl_tool.hpp#L90-L154)区分 P4 与 S3。输入元数据保留原图和张量各自的 SHA-256。

PP-OCRv6 的 INT8 识别模型使用[独立的预处理规则](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/pp_ocr_v6/pp_ocr_v6_image_preprocessor.cpp#L54-L98)。从示例运单人工选取“示例分区B”一行，裁剪范围为 `[456,418,600,456)`，跳过检测与透视校正。双线性缩放到 48×182 后转为 BGR 并量化，右侧补 138 列零码，形成 48×320 输入。上游未指明短文本测试的确切文字，不能认定为同一裁剪。

MSR 单独处理整图，MNP、手势识别、人脸特征及行人重识别使用带说明的中心裁切，未运行前级检测或人脸关键点对齐。主机 JPEG 解码结果和设备解码器可能不同。这些输入用于单模型回归，不能据此复现上游应用端到端准确度。
