# P0 逐通道 PReLU、张量视图与激活融合

以 Git 基线 `914cbef` 的 [ESP-DL 实测记录](../../../evaluation/npu/v2/reports/espdl_results.csv)为对照。31 份 P4/S3 包使用相同权重、图像和量化输入复编，C 模型逐一核对输入及最终物理输出的 SHA-256，并与独立 NumPy 计算核对 3,312 个保留张量。5 份代表性整网另做 BL4 RTL 和实板回归，板上读回 321,636 B，全部一致。

## 实板与 DV

GW2AR-18C，NPU 54 MHz，CPU 27 MHz。每个包一次运行，周期包含命令取指与执行，不含 UART 上传、图像前处理和检测框后处理。降幅按同一包两次 FPGA 周期之差除以基线计算。

| 网络 | 指令数变化 | 基线 FPGA | P0 DV | P0 FPGA | FPGA 周期降幅 |
|---|---:|---:|---:|---:|---:|
| MNP P4 | 45 → 23 | 950,285 | 375,882 | 376,029 | 60.43% |
| MNP S3 | 45 → 23 | 950,222 | 376,219 | 376,253 | 60.40% |
| ESPDet 224 猫 P4 | 139 → 134 | 8,092,407 | 7,738,556 | 7,738,448 | 4.37% |
| 行人检测 P4 | 176 → 174 | 7,172,170 | 7,170,850 | 7,170,739 | 0.02% |
| PP-OCR v6 识别 P4 | 285 → 278 | 19,333,632 | 18,690,378 | 18,690,375 | 3.33% |

MNP 收益主要来自删除 PReLU 的多次中间落盘。行人模型仅命中两处短张量 LUT，0.02% 的单次差值不足以证明稳定收益。31 份包合计 LAUNCH 从 4,673 降到 4,266，命令流从 155,932 B 降至 144,824 B。按 C 读写字计，张量与参数流量从 476,520,904 降至 413,361,576 B，减少 13.25%，不含命令读取。

## 数据路径与边界

1. **PReLU** 使用步长 1 的显式 1×1 DW。D15 为 `0x0050524c`，D12 存非负分支乘数，负分支用每通道 qparam 的 31 位有符号乘数。POST 按加偏置前的 MAC 符号选择乘数，共用量化乘法器。编译器从 64 开始搜索可精确表示的 2 的幂次权重，P4 沿用半值远离零，S3 使用 Q31 首次舍入。154 层均能单发，输入码与通道组合检查覆盖 8,224,768 项。若两支无法共享移位则保留原分解。前驱 Conv 仍单独输出 INT8，保留原有中间舍入和饱和。
2. **视图** 在槽位分配前识别同一父张量按顺序完整重组的两个通道切片，保留母张量生命周期。PW 用 F_VIEW、D1 字节偏移及 D12/D13 物理通道步距取数。14 份 ESPDet 移除 32 个 CONCAT、58 个 SLICE，52 次 PW 改从母张量读。会延长超过 64 KiB 母张量生命周期、输出头或不满足四通道对齐的场景保留原路径。
3. **LUT** 相邻且单消费者的 PW/DW 和 256 项查表合成一次 LAUNCH，分别命中 10 次与 1 次。F_SILU 与 D15=`0x004c5554` 联合选通，D2 指向主参数区的 256 B 表。启动时读取 64 个字，复用空闲的 DENSE3 行缓存。POST 先舍入、裁剪，再按有符号字节的原始位模式索引，取代原独立 LUT 的回读。带残差、视图、第二参数银行重定位或需要 DENSE3 行缓存的情形不合并。

## 硬件代价

原 FF 寄存器堆实现首次布线 setup 为 −0.416 ns，未用于板测。v2 板级目标用两份 32×24 双读镜像和高 8 位寄存器实现 Ibex 寄存器堆，复位清有效位，保持 x0 恒为零。对原 FF 和字级参考的 25,923 次采样一致，含 65 次异步复位。板测使用此实现的独立综合工程，仓库通过 v2 专用宏选中相同逻辑，v1 保持原 FF 实现。

实测位流占 10,130/10,368 CLS、30 BSRAM、18.75 DSP，setup +0.007 ns、hold +0.203 ns。时序余量很小，Gowin 对 `clk_27m_d` 保留 PR1014 通用布线告警。NPU 按 13 个完整 BSRAM、102 个 RAM16 与所有 4,496 个寄存器保守计费，共 31,330 B。另有 24 个 CPU RAM16 纳入全片资源，未计入 NPU。P0 尚带 Flash XIP。

## 复现与证据

在本阶段提交下，使用 ESP-DL 版本 `11edaa0007937e5a5173cc5d16f1caf828111c52`，置于 `work/espdl/upstream`。使用新工作目录和未用过的 RunTag。生成命令在 WSL 下运行，实板命令在 PowerShell 下运行。

```sh
python -B -m dv.npu.v2.optimization v2_opt_p0 p4_human_face_detect_mnp_s8_v1 p4_pedestrian_detect_pico_s8_v1 p4_espdet_pico_224_224_cat s3_human_face_detect_mnp_s8_v1 p4_pp_ocr_v6_rec_s8 --all
bash dv/npu/v2/ibex_rf.sh
bash dv/npu/v2/run.sh v2_opt_p0
```

```powershell
.\dv\npu\v2\regression.ps1 -Suite v2_opt_p0 -Rebuild -ResumeAfterDV -Port COM27 -RunTag p0test
```

[31 包 C 记录](../../../evaluation/npu/v2/reports/v2_opt_p0_c.csv) · [三端计数器](../../../evaluation/npu/v2/reports/v2_opt_p0.csv) · [逐指令 DV](../../../evaluation/npu/v2/reports/v2_opt_p0_profile.csv) · [UART 原始记录](../../../evaluation/npu/v2/reports/v2_opt_p0_uart.txt) · [仿真指纹](../../../evaluation/npu/v2/reports/v2_opt_p0_simulated.json) · [资源及位流](../../../evaluation/npu/v2/reports/v2_opt_p0_resources.csv)

这里的一致性目标是保持 TinyNPU 基线输出。上游 ESP-DL 的舍入差异和任务精度仍需分别评估。
