# ESP-DL 分段执行与实板结果

这里保留 P2 位流的原始分工与周期。新增指令后的结果见 [A+B 和 YOLO26 实测](espdl_native_zh.md)。

后续设计见[19 份协同模型改为纯 NPU 的硬件与面积评估](espdl_full_npu_area_zh.md)，其中补计 LT-DETRv2 自定义 Attention 内部的点积。

在 [ESP-DL 固定版本 11edaa0](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models) 的 55 份导出文件中，**33 份在 TinyNPU v2 上整图运行，19 份由主机 CPU 和 TinyNPU v2 协同运行**。余下 3 份 DOAnet 有浮点子图和跨帧状态，本轮暂缓。这里按文件计数，同一网络的 P4、S3 或不同输入尺寸各算一份。

[55 份分工与结果](../../../evaluation/npu/v2/reports/v2_stage_models.csv) · [19 份逐节点分工](../../../evaluation/npu/v2/reports/v2_stage_nodes.csv) · [纯 NPU 的周期与 ESP 对比](espdl_p2_board_zh.md) · [模型转换](../../../tools/tinynpu/v2/espdl/README.md)

## 验收范围

- **33 份纯 NPU**。重新生成包并与 P2 参考输出核对。复核原有 [P2 三端记录](../../../evaluation/npu/v2/reports/v2_opt_results.csv)及本地包、RTL 仿真结果摘要和实板原始回读。这 33 份沿用此前板测，未重复计入本次新增板测。
- **19 份协同执行**。原尺寸、原参数、每份一个公开样例。主机为运行 Python/NumPy 的 PC，板上 RISC-V 负责加载和提交程序。未修改 RTL、C 指令模型或固件。仍用 54 MHz、32 MAC、31,337 B 片上存储上限和 8 MiB 外部 SDRAM。板卡通过 JTAG 写入易失 SRAM，固件经串口启动。
- **三端核对**。使用 `uart` 对应的真实样本生成 96 个程序组。每组从 C 模型取得物理输出，BL4 RTL 仿真逐指令比对 C 模型，FPGA 核对状态、读写计数和每组物理输出的全部字节。共回读 **3,821,492 B**。再从原始输入执行主机图，在每个分段入口逐字节核对重新生成的命令、权重和激活，注入实板回读，核对之后的每个入口和所有最终张量。这样可以发现分支拼接和布局错误。整图由主机调度。
- **覆盖率与实测周期分开报告**。`compute` 和 `wide` 在主机用 v2 C 模型验证。`uart` 的计数只涵盖表中所列 NPU 段，不含主机运算、串口和后处理。不能把这些周期作为整网耗时与 ESP32-P4、S3、S31 比较。没有通过串口传完整个 `wide` 方案。三种调度的最终样例输出 SHA-256 一致。YOLO11 没有额外可拆分的 S16 稠密算子，`wide` 采用相同调度。

## 每个模型的分工

新增 19 份图共 5,807 个节点，按原图乘加数加权，`compute` 的设备覆盖率为 **94.19%**，`wide` 为 **97.16%**。本次实板 `uart` 方案覆盖 **4.71%**，共执行 364 条 NPU 指令。串口上传 8,522,488 B，回读 3,821,492 B，不计协议开销。这些比例不能直接换算成速度提升。

百分数只统计原图显式 Conv、Gemm、MatMul 的逻辑乘加数。分母为这些节点的总乘加数，分子为交给设备计算点积的部分。计入卷积边界的完整核，排除通道对齐、数位展开、Softmax、访存和专用注意力内部运算。100% 表示这些乘加均由 NPU 完成，CPU 仍可能承担其他节点。表中 DV 和 FPGA 两列对应 `uart` 一次推理的 NPU 周期之和。

| 导出文件标识 | 节点 | compute | wide | uart | 板测包数 | DV 周期 | FPGA 周期 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p4_coco_detect_yolo11n_s8_v1` | 249 | 100.000% | 100.000% | 5.410% | 2 | 12,138,306 | 12,138,297 |
| `s3_coco_detect_yolo11n_s8_v1` | 249 | 100.000% | 100.000% | 5.410% | 2 | 12,138,321 | 12,138,301 |
| `p4_coco_pose_yolo11n_pose_s8_v1` | 257 | 100.000% | 100.000% | 4.143% | 3 | 11,251,281 | 11,251,285 |
| `p4_coco_pose_yolo11n_pose_s8_v2` | 258 | 100.000% | 100.000% | 4.740% | 2 | 12,138,301 | 12,138,326 |
| `s3_coco_pose_yolo11n_pose_s8_v1` | 258 | 100.000% | 100.000% | 4.740% | 2 | 12,138,321 | 12,138,282 |
| `s3_coco_pose_yolo11n_pose_s8_v2` | 258 | 100.000% | 100.000% | 4.740% | 2 | 12,138,321 | 12,138,303 |
| `p4_coco_seg_yolo11n_seg_s8_v1` | 269 | 100.000% | 100.000% | 3.393% | 2 | 12,138,321 | 12,138,281 |
| `s3_coco_seg_yolo11n_seg_s8_v1` | 271 | 100.000% | 100.000% | 3.393% | 2 | 12,138,143 | 12,138,072 |
| `p4_ltdetrv2_s_512` | 1057 | 89.732% | 89.732% | 1.747% | 2 | 8,545,413 | 8,545,410 |
| `p4_ltdetrv2_s_640` | 1060 | 93.175% | 93.175% | 1.134% | 2 | 8,338,886 | 8,338,879 |
| `p4_pp_ocr_v6_det_s8` | 184 | 100.000% | 100.000% | 7.853% | 23 | 9,072,257 | 9,069,692 |
| `p4_pp_ocr_v6_rec_s16` | 79 | 0.010% | 98.297% | 0.010% | 12 | 127,034 | 126,997 |
| `p4_pp_ocr_v6_rec_s16_w640` | 80 | 0.005% | 98.297% | 0.005% | 12 | 127,050 | 127,023 |
| `p4_sv_tdnn_tiny_3s` | 22 | 86.000% | 100.000% | 86.000% | 5 | 7,009,669 | 7,009,657 |
| `p4_sv_tdnn_tiny_6s` | 22 | 86.320% | 100.000% | 86.320% | 5 | 14,144,152 | 14,144,161 |
| `p4_yolo26n_512_s8_p4` | 309 | 84.605% | 99.540% | 8.801% | 5 | 15,090,571 | 15,090,626 |
| `p4_yolo26n_640_s8_p4` | 308 | 84.729% | 99.544% | 6.996% | 4 | 15,654,493 | 15,654,549 |
| `s3_yolo26n_512_s8_s3` | 309 | 84.605% | 99.540% | 8.801% | 5 | 15,086,149 | 15,090,612 |
| `s3_yolo26n_640_s8_s3` | 308 | 84.729% | 99.544% | 6.996% | 4 | 15,654,493 | 15,654,506 |

### 计算路径

1. 转换器优先调用原整图编译器。无法整图部署时，[分区器](../../../tools/tinynpu/v2/espdl/segments.py)从 INT8 卷积或全连接开始，枚举连续、单输入、单活跃输出的可编译子图。跳接仍在使用的张量不能被切掉。主机按最后一次使用释放中间张量。输入尺寸、权重和指数来自原图。
2. `compute` 优先选择连续子图，再对放不进张量槽的层做[空间和通道分块](../../../tools/tinynpu/v2/espdl/tiling.py)。卷积窗口带重叠边界，每个输出只量化一次。序列卷积按膨胀间隔重排行。动态 MatMul 用实时右操作数重新打包 PW 权重。19 份新增模型中，所有 S8 Conv、Gemm、MatMul 均有设备路径。遇到 LT-DETRv2 时，权重分批加载，无需整网常驻 SDRAM。
3. `wide` 进一步将 INT16 普通卷积、Gemm 和静态 MatMul 拆成有符号基 4 数位。NPU 做点积，主机用宽整数合并并执行最终量化。一个逻辑乘加需要 64 对数位乘积，另有尾部填充。两份 OCR 识别图预计分别传输约 275 MB 和 544 MB，属于可执行性验证，不建议作为串口默认策略。
4. `uart` 在枚举的常规子图中，用动态规划在每图 512 KiB 的输入、参数、命令和读回预算内最大化 Conv/Gemm 乘加数。另行下发的 TDNN 一维卷积和 OCR 门控投影不受这个预算限制。其他节点由主机运行。逐节点 CSV 中 `stream` 为连续子图，`tiled` 为分块，`dynamic` 为运行时权重，`digits` 和 `wide` 为数位拆分，`host` 为主机执行。CSV 中的节点计数按原图统计，和硬件指令数不同。

### 样例质量

- [YOLO11 和 YOLO26](espdl_yolo_zh.md) 在公交图上检查目标框、姿态和掩码。12 份图合计 44 个主要目标框与公开示例的最低 IoU 为 0.9278。主机处理未下放的布局、局部浮点运算和解码。
- [LT-DETRv2](espdl_ltdetr_zh.md) 两份图的 W8A16、归一化、注意力、动态采样和选择等由主机处理。640 样例五个目标均匹配，框 IoU 均高于 0.97。
- [PP-OCRv6 和 TDNN](espdl_audio_ocr_zh.md) 检测样例的 27 个有效区域与示例逐一匹配，两份识别图均解码出“示例分区B”。`uart` 的识别图只在板上计算 6 个门控投影的点积，绝大部分工作留在 CPU。TDNN 每份下发 4 个一维卷积和一个全连接，主机处理音频前端、剩余宽位节点和相似度。额外的 4 次声纹判定均符合预期。

这些测试检查转换、数值一致性和少量公开样例。主机算子与验证参考可能共用实现。不能从这些结果推导数据集精度、mAP、声纹错误率或与 ESP 芯片逐位等价。

## 复现

在项目根目录使用带有 NumPy、Pillow、C 编译器和 Verilator 的 Linux 或 WSL 环境。原始数据固定在 `work/espdl/upstream`，参见[原始模型及样本](espdl_zh.md)。Windows 和 WSL 示例共用仓库目录。

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m dv.npu.v2.staged packages
python -B -m dv.npu.v2.staged_test
for group in y11 y26 vision tdnn; do
    python -B -m dv.npu.v2.staged prepare "$group"
    python -B -m dv.npu.v2.staged compute "$group"
done
for group in y26 vision tdnn; do
    python -B -m dv.npu.v2.staged wide "$group"
done
bash dv/npu/v2/run.sh v2_stage_y11 v2_stage_y26 v2_stage_vision v2_stage_tdnn
```

实板仿真后在 PowerShell 中执行以下命令。每次选用新的 `RunTag`。串口、JTAG 和开发板型号需与本机相符。

```powershell
$tag = Get-Date -Format 'yyyyMMdd-HHmmss'
foreach ($group in 'y11','y26','vision','tdnn') {
    & .\dv\npu\v2\regression.ps1 -Suite "v2_stage_$group" -Port COM27 -ResumeAfterDV -RunTag $tag
}
$tag
```

回到生成包的 WSL 环境，使用刚才打印的标签。下例中的 `mix02` 是本轮记录使用的标签。

```bash
tag=mix02
for group in y11 y26 vision tdnn; do
    python -B -m dv.npu.v2.staged verify "$group" --tag "$tag"
done
```

单独复核仓库中的记录可用 `python -B -m dv.npu.v2.staged_gate`。加入 `--local` 会额外校验工作目录中的 P2 和各组原始记录，加入 `--write` 会从本地已验证数据重建两份汇总 CSV。四组实板结果分别为 [YOLO11](../../../evaluation/npu/v2/reports/v2_stage_y11.csv)、[YOLO26](../../../evaluation/npu/v2/reports/v2_stage_y26.csv)、[LT-DETRv2 和 OCR](../../../evaluation/npu/v2/reports/v2_stage_vision.csv)、[TDNN](../../../evaluation/npu/v2/reports/v2_stage_tdnn.csv)。

## 实时串口推理

除分批板测外，[实时执行器](../../../tools/tinynpu/v2/espdl/live.py)也能在同一次推理中交替执行主机和 FPGA 算子。每段即时上传，校验 CRC 与状态，读取输出后才生成下一段的输入。Windows Python 需有 NumPy 和 pyserial。使用上一步的位流和 `sdk/out/tn2test.frame`，运行命令会重新加载易失 SRAM。默认使用模型包中的样例，`--input` 可传原图形状和类型的量化 `.npy`。输出文件必须是新路径。

```powershell
python -B -m tools.tinynpu.v2.espdl.live work/espdl/staged/p4_sv_tdnn_tiny_3s --port COM27 --check --out work/tdnn-live.npz
```

[3 秒 TDNN 实时记录](../../../evaluation/npu/v2/reports/v2_stage_live_tdnn.txt)的 5 个程序组共 7,009,626 个 NPU 周期，输出摘要与上表的分批板测和 C 模型相同。该模型的 `compute` 与 `uart` 下放同样的节点。这次额外运行没有计入 96 个分段包。
