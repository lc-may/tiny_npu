# ESP-DL 公开数据与计时范围

[公开配置 CSV](../../../evaluation/npu/v2/reports/espdl_public.csv) · [逐文件对照](../../../evaluation/npu/v2/reports/v2_ab_all_compare.csv) · [A+B 整图耗时](espdl_ab_compare_zh.md)

上游版本固定为 [11edaa0](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models)。`models/` 下 20 个组件中，17 个提供共 55 份导出文件。`color_detect`、`feat_database` 和 `motion_detect` 没有独立模型包，示例副本也不重复计数。

| 公开计时 | P4 | S31 | S3 | 合计 |
|---|---:|---:|---:|---:|
| 配置数 | 35 | 26 | 24 | 85 |

81 条来自组件 README 的 `model(ms)`，另 4 条来自 DOAnet 报告。不同配置可能有不同固件、核数或 PSRAM 时钟。每条的 `source`、`config_source`、`metric_source` 和 `mapping_source` 提供出处及行号。

## 如何与本地结果关联

- 用 `path`、`target`、`setting` 共同标识一条记录。模型显示名可能与文件名不同。S31 对照按构建规则复用 P4 文件，例如 [cat_detect](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/models/cat_detect/CMakeLists.txt#L20-L23) 和 [YOLO26](https://github.com/espressif/esp-dl/blob/11edaa0007937e5a5173cc5d16f1caf828111c52/examples/yolo26_detect/main/CMakeLists.txt#L26-L52)。DOAnet 的三个目标各有独立导出。
- 只取 `inference_us` 与整图 NPU 的 `board_cycles / 54` 微秒对比。公开表的毫秒值按十进制乘 1,000，缺项留空。DOAnet 的首个输出时间和占空比单列。协同图只测部分 NPU 段，排除在整图比较之外。
- 汇总时每个平台、每款模型只取最快公开配置。耗时比为 TinyNPU 除以 ESP。320 MHz 列按相同周期数换算，未验证该频率的时序和存储带宽。
- `metric` 与 `accuracy` 仅描述上游评测，尚未在 ESP 设备重跑相同输入。TinyNPU 的[样本核对](espdl_samples_zh.md)不能替代数据集评测。

## 复跑与输入边界

按[固定版本准备步骤](espdl_zh.md#复现)取得本地工作树，再运行 `python -B -m evaluation.npu.v2.espdl.public --check`。[提取脚本](../../../evaluation/npu/v2/espdl/public.py)核对 Git 树、模型、README 和构建脚本。去掉 `--check` 会重建公开数据 CSV。

[图像输入生成器](../../../tools/tinynpu/v2/espdl/inputs.py)将原图摘要、裁剪和量化方式写入元数据。主机 JPEG 解码、中心裁剪与设备相机或上游应用可能不同。OCR 使用单行裁剪，具体输入见 [OCR 样本](espdl_audio_ocr_zh.md)。
