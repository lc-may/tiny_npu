# A+B 实现后重新编译 55 份 ESP-DL 文件及实板对照

[交互表](espdl_ab_compare.html) · [全库 CSV](../../../evaluation/npu/v2/reports/v2_ab_all_models.csv) · [全部 85 条公开配置](../../../evaluation/npu/v2/reports/v2_ab_all_compare.csv) · [逐模型编译和 C 结果](../../../evaluation/npu/v2/reports/v2_ab_scan.csv) · [下放方案逐节点记录](../../../evaluation/npu/v2/reports/v2_ab_native_nodes.csv)

从 [ESP-DL 11edaa0](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models) 的 Git 树枚举 55 份模型，校验每个文件后逐份调用当前整图编译器。仅在编译无法生成完整设备指令流时，才评估 A+B 的分段路径。整图的输入装载、命令提交、结果回读由主机完成，所有模型算子由 NPU 完成。分段路径还会调用主机完成图中算子或数据重排。

| 运行方式 | 文件数 | 验证与计时范围 |
|---|---:|---|
| 整图 NPU | 33 | 新编译的权重、输入和命令逐字节核对 A+B 板测包，C、DV 与实板输出一致。可比较模型延迟 |
| CPU 协同 | 19 | 同一输入分别验证计算优先调度与实板调度。实板只记录已运行的 NPU 段 |
| 浮点暂缓 | 3 | DOAnet 原图包含浮点和流状态，无 TinyNPU 时间 |

本轮重新编译全部文件，复用并核对了 33 份整图和 [4 份 YOLO26](../../../evaluation/npu/v2/reports/v2_ab_y26.csv) 的 A+B 实板记录。另补测 [8 份 YOLO11 640](../../../evaluation/npu/v2/reports/v2_ab_y11.csv)、[5 份 LT-DETRv2 与 OCR](../../../evaluation/npu/v2/reports/v2_ab_vision.csv)、[2 份 TDNN](../../../evaluation/npu/v2/reports/v2_ab_tdnn.csv)。所有记录均核对同一份 [A+B 位流摘要](../../../evaluation/npu/v2/reports/v2_ab_resources.csv)。

以下统计只使用与 ESP 完全匹配且由 NPU 执行全图的导出。耗时比为 TinyNPU 除以 ESP，每款模型只取各平台最快公开配置。320 MHz 以实测周期数不变为前提，尚未在该频率实测。

| 参考平台 | 可比模型 | 54 MHz 耗时比中位数 | 实测更快 | 320 MHz 耗时比中位数 | 推算更快 |
|---|---:|---:|---:|---:|---:|
| ESP32-P4 | 17 | 3.244× | 0 | 0.547× | 17 |
| ESP32-S31 | 16 | 1.967× | 0 | 0.332× | 16 |

## A+B 新增的下放能力

和 [P2 的 compute 调度](espdl_staged_zh.md)相比，A+B 把同一批 19 份协同图中的 NPU 节点从 2,628 增加到 3,040，新增 412 个。按算子乘加数加权，覆盖率从 94.19% 提升到 100.00%。这批协同图仍然各自需要主机算子。

计算优先调度 `native` 在 C 模型上逐一核验了 5,807 个节点，剩余 2,767 个节点由主机运行。乘加数统计显式 Conv、Gemm、MatMul。宽位点积需要主机展开输入窗口并组装通道，矩阵乘也有动态权重打包成本。即使 MAC 覆盖率达到 100%，整图也可能仍需要 CPU。

串口实板调度 `native_uart` 限制重复传输，实际下放 439 个节点，覆盖 5.34% 的上述 MAC。共验证 284 个程序包，回读 13,315,636 字节。C、BL4 DV、实板逐包核对，实板输出再注入主机图，核对后续包的输入及最终张量。两个调度的主机与设备分工不同，不能用覆盖率外推完整耗时。

## 需要 CPU 协同的文件及暂缓项

时间单位为 ms。NPU 段列只计 54 MHz 实板已执行的设备指令，不含主机计算、上传或回读。右侧为 ESP-DL 的完整模型公开时间，两者测量范围不同，因此不计算比值。各平台按原文件取最快公开配置，S3 导出保留独立计时。横杠表示没有匹配的公开值。

| 文件标识 | 比 P2 新增 NPU 节点 | 计算优先 NPU / 主机节点 | 实板 NPU 节点 | 实板 MAC 占比 | NPU 段 ms | P4 整图 | S31 整图 | S3 整图 | 尚需解决 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `p4_coco_detect_yolo11n_s8_v1` | 2 | 161 / 88 | 16 | 6.349% | 388.809 | 1366 | 2199.4 | — | 640 首层分块、400 位置注意力布局 |
| `s3_coco_detect_yolo11n_s8_v1` | 2 | 159 / 90 | 16 | 6.349% | 388.877 | — | — | 3906.3 | 640 首层分块、400 位置注意力布局 |
| `p4_coco_pose_yolo11n_pose_s8_v1` | 2 | 167 / 90 | 20 | 4.966% | 372.772 | 1541 | 2455 | — | 640 首层分块、400 位置注意力布局 |
| `p4_coco_pose_yolo11n_pose_s8_v2` | 2 | 169 / 89 | 16 | 5.563% | 401.005 | 1528.9 | 2433.9 | — | 640 首层分块、400 位置注意力布局 |
| `s3_coco_pose_yolo11n_pose_s8_v1` | 2 | 169 / 89 | 16 | 5.563% | 401.002 | — | — | 4422.9 | 640 首层分块、400 位置注意力布局 |
| `s3_coco_pose_yolo11n_pose_s8_v2` | 2 | 169 / 89 | 16 | 5.563% | 401.006 | — | — | 4371.2 | 640 首层分块、400 位置注意力布局 |
| `p4_coco_seg_yolo11n_seg_s8_v1` | 2 | 175 / 94 | 16 | 3.982% | 382.576 | 1815.1 | 2875 | — | 640 首层分块、400 位置注意力布局、InsertZeros |
| `s3_coco_seg_yolo11n_seg_s8_v1` | 2 | 175 / 96 | 16 | 3.982% | 388.571 | — | — | 4993.4 | 640 首层分块、400 位置注意力布局、InsertZeros |
| `p4_ltdetrv2_s_512` | 101 | 325 / 732 | 10 | 1.752% | 231.992 | 4878.8 | — | — | 常量超过 8 MiB、动态采样、TopK 与归一化 |
| `p4_ltdetrv2_s_640` | 101 | 325 / 735 | 10 | 1.138% | 228.210 | 7929.1 | — | — | 常量超过 8 MiB、动态采样、TopK 与归一化 |
| `p4_pp_ocr_v6_det_s8` | 0 | 118 / 66 | 59 | 7.853% | 167.956 | 2023.1 | — | — | 736 首层分块、插零反卷积和多倍率上采样 |
| `p4_pp_ocr_v6_rec_s16` | 33 | 39 / 40 | 6 | 0.010% | 2.352 | 152.3 | — | — | INT16 查表、归约和平均池化 |
| `p4_pp_ocr_v6_rec_s16_w640` | 33 | 39 / 41 | 6 | 0.005% | 2.352 | 325.6 | — | — | INT16 查表、归约和平均池化 |
| `p4_sv_tdnn_tiny_3s` | 2 | 7 / 15 | 5 | 86.000% | 129.808 | 93.9 | 202.5 | — | INT16 均值、方差、除法和平方根 |
| `p4_sv_tdnn_tiny_6s` | 2 | 7 / 15 | 5 | 86.320% | 261.927 | 180.3 | 388.6 | — | INT16 均值、方差、除法和平方根 |
| `p4_yolo26n_512_s8_p4` | 31 | 217 / 92 | 57 | 10.248% | 411.449 | 929.8 | 1557.6 | — | INT16 查表、矩阵布局与逐元素算子 |
| `p4_yolo26n_640_s8_p4` | 31 | 201 / 107 | 46 | 9.239% | 615.181 | 1516 | 2428.3 | — | INT16 查表、矩阵布局与逐元素算子 |
| `s3_yolo26n_512_s8_s3` | 31 | 217 / 92 | 57 | 10.248% | 411.556 | — | — | 2348.2 | INT16 查表、矩阵布局与逐元素算子 |
| `s3_yolo26n_640_s8_s3` | 31 | 201 / 107 | 46 | 9.239% | 615.178 | — | — | 3792.9 | INT16 查表、矩阵布局与逐元素算子 |

### 协同调度能得出的延迟结论

串行运行时，NPU 各段的实测耗时之和是这一调度的整图耗时下限。公开配置 CSV 中的 `serial_budget_ms` 是 ESP 官方整图耗时减去 54 MHz NPU 各段耗时，表示若要达到该公开速度，留给主机计算和段间传输的时间。负值表示仅设备段就已经超时，正值也不能证明协同执行更快。此结论只适用本次串行调度。

- `p4_sv_tdnn_tiny_3s` 的 NPU 段共 129.808 ms，已超过 ESP32-P4 整图 93.9 ms，差值为 35.908 ms。
- `p4_sv_tdnn_tiny_6s` 的 NPU 段共 261.927 ms，已超过 ESP32-P4 整图 180.3 ms，差值为 81.627 ms。

### A+B 尚未覆盖的环节

- YOLO11 640 的首层输出 320×320×16 共 1,638,400 B，超过 1,310,720 B 的单个激活槽。A+B 的行 Softmax 可处理 400 个位置。整图编译器的注意力组合仍针对 COCO 320，640 还需要前段分块、拼接以及逐头矩阵布局。分割头另含 InsertZeros。
- YOLO26 的 102 个卷积和 4 个矩阵乘都可下放。每份图还包含 21 个宽位查表节点，以及逐元素运算和布局处理。详见 [YOLO26 的两种调度](espdl_native_zh.md)。
- OCR 检测的 736×736 首层和上采样头需要分块。末端若显式生成插零张量，735×735×16 就需要 8,643,600 B，超过 8 MiB SDRAM。可评估把反卷积拆成分相计算。OCR 识别 S16 仍有 15 个宽位查表及归约。
- TDNN 的宽位点积已下放，统计池化仍依赖主机的均值、除法和平方根。LT-DETRv2 的常量体积超过板上 SDRAM，还涉及动态采样、TopK 和归一化。

浮点暂缓的三个文件如下。对应平台的公开数据保留在全库 CSV 中。

- `models/doanet/models/esp32p4/doanet_int16_no_stft_streaming_mf1536.espdl`
- `models/doanet/models/esp32s3/doanet_int16_no_stft_streaming_mf1536.espdl`
- `models/doanet/models/esp32s31/doanet_int16_no_stft_streaming_mf1536.espdl`

## 可直接比较的整图延迟

计时单位为 ms，包含取指、计算和存储等待，排除前后处理及 UART。320 MHz 保留原实测周期，不额外增加带宽等待，尚未做该频率的硬件测试。每份文件各测一个固定样本。官方样本和量化舍入可能不同，不能由这些延迟推断数据集精度。P4 与 S31 使用 P4 文件，S3 文件不替代 P4 文件。详见[逐模型耗时比、等时频率及 P2 对照](espdl_ab_compare_zh.md)。

| 文件标识 | A+B 54 MHz | A+B 320 MHz 推算 | ESP32-P4 | ESP32-S31 | ESP32-S3 |
|---|---:|---:|---:|---:|---:|
| `p4_espdet_pico_224_224_cat` | 147.292 | 24.856 | 45.4 | 79.4 | — |
| `p4_espdet_pico_416_416_cat` | 573.626 | 96.799 | 174.1 | 277 | — |
| `s3_espdet_pico_224_224_cat` | 145.894 | 24.620 | — | — | 120.3 |
| `s3_espdet_pico_416_416_cat` | 567.645 | 95.790 | — | — | 418.4 |
| `p4_coco_detect_yolo11n_320_s8_v1` | 1360.522 | 229.588 | 312.5 | 529.9 | — |
| `s3_coco_detect_yolo11n_320_s8_v1` | 1360.524 | 229.588 | — | — | 961.5 |
| `p4_espdet_pico_224_224_dog` | 147.346 | 24.865 | 45.4 | 79.8 | — |
| `p4_espdet_pico_416_416_dog` | 573.627 | 96.800 | 177.2 | 280.7 | — |
| `s3_espdet_pico_224_224_dog` | 148.777 | 25.106 | — | — | 121 |
| `s3_espdet_pico_416_416_dog` | 616.005 | 103.951 | — | — | 422.7 |
| `p4_espdet_pico_224_224_hand` | 143.335 | 24.188 | 45.3 | 79.2 | — |
| `s3_espdet_pico_224_224_hand` | 143.329 | 24.187 | — | — | 120.1 |
| `p4_mobilenetv2_0_5_128_128_gesture` | 56.056 | 9.459 | 23.8 | 43 | — |
| `s3_mobilenetv2_0_5_128_128_gesture` | 55.585 | 9.380 | — | — | 69.2 |
| `p4_espdet_pico_224_224_face` | 166.777 | 28.144 | 47.2 | 85 | — |
| `p4_espdet_pico_416_416_face` | 610.577 | 103.035 | 176.9 | 281.2 | — |
| `p4_human_face_detect_mnp_s8_v1` | 6.902 | 1.165 | 2.3 | 3.5 | — |
| `p4_human_face_detect_msr_s8_v1` | 27.765 | 4.685 | 12.4 | 19 | — |
| `s3_espdet_pico_224_224_face` | 166.766 | 28.142 | — | — | 129.4 |
| `s3_espdet_pico_416_416_face` | 613.012 | 103.446 | — | — | 422.1 |
| `s3_human_face_detect_mnp_s8_v1` | 6.902 | 1.165 | — | — | 5.9 |
| `s3_human_face_detect_msr_s8_v1` | 27.767 | 4.686 | — | — | 32.5 |
| `p4_human_face_feat_mbf_s8_v1` | 573.674 | 96.807 | 146.2 | 277.1 | — |
| `p4_human_face_feat_mfn_s8_v1` | 341.916 | 57.698 | 81.5 | 155 | — |
| `s3_human_face_feat_mbf_s8_v1` | 573.667 | 96.806 | — | — | 464.7 |
| `s3_human_face_feat_mfn_s8_v1` | 341.893 | 57.694 | — | — | 252.1 |
| `p4_imagenet_cls_mobilenetv2_s8_v1` | 387.124 | 65.327 | 125.1 | 292.2 | — |
| `s3_imagenet_cls_mobilenetv2_s8_v1` | 389.316 | 65.697 | — | — | 389.7 |
| `p4_pedestrian_detect_pico_s8_v1` | 125.085 | 21.108 | 45.9 | 75.8 | — |
| `s3_pedestrian_detect_pico_s8_v1` | 125.080 | 21.107 | — | — | 113.3 |
| `p4_person_reid_feat_osn_s8_v1` | 178.892 | 30.188 | 36.9 | 63.6 | — |
| `s3_person_reid_feat_osn_s8_v1` | 178.892 | 30.188 | — | — | 102.5 |
| `p4_pp_ocr_v6_rec_s8` | 234.759 | 39.616 | 77.6 | — | — |

## 复核

安装 [Python 依赖](../../../tools/tinynpu/v2/espdl/requirements.txt) 后在仓库根目录复查归档。增加 `--local` 可验证本地输入、板卡回读、主机重放记录及布局布线产物。

```bash
python -B -m evaluation.npu.v2.espdl.ab_coverage --check
python -B -m evaluation.npu.v2.espdl_ab_chart --check
```

从[固定版本源文件和样本](espdl_zh.md#复现)重新生成分类及 C 模型结果，使用 WSL。已有 A+B 实板输入包时追加 `--verify-packets` 核对所有整图的指令、参数和输入。整图测试包与位流的准备见[整图复现步骤](espdl_ab_compare_zh.md#复核)。

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m evaluation.npu.v2.espdl.ab_scan
for g in tdnn vision y11 y26; do python -B -m dv.npu.v2.staged prepare "$g" --native-board || exit 1; done
TN_CASE_JOBS=3 bash dv/npu/v2/run.sh v2_ab_tdnn v2_ab_vision v2_ab_y11 v2_ab_y26
```

以下 PowerShell 命令将 A+B 位流加载到 FPGA 易失 SRAM。按实际端口调整 COM27，并使用安装依赖的 WSL Python。

```powershell
$tag = Get-Date -Format yyyyMMdd-HHmmss
foreach ($g in 'tdnn','vision','y11','y26') {
    .\dv\npu\v2\regression.ps1 -Suite "v2_ab_$g" -ResumeAfterDV -Port COM27 -RunTag $tag
    wsl.exe -d Ubuntu2204 -- python3 -B -m dv.npu.v2.staged verify $g --native-board --tag $tag
    if ($LASTEXITCODE) { throw "Replay failed for $g" }
}
```

最后在 WSL 生成全部表格。重测 YOLO26 后，原有专用报告也需根据新记录重新核对。

```bash
python -B -m evaluation.npu.v2.espdl.pure --write
python -B -m evaluation.npu.v2.espdl.ab_coverage --write
python -B -m evaluation.npu.v2.espdl_ab_chart
```
