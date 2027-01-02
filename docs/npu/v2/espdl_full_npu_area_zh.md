# 19 份协同图的资源评估与实测差异

[当前映射限制](espdl_rtl_zh.md) · [A+B 实板验证](espdl_native_zh.md) · [逐图扫描](../../../evaluation/npu/v2/espdl_area/models.csv)

## 已实现的 A+B

在 GW2AR-18C 上，通过共享最近邻上采样和局部池化的逐点路径、限制搬运粒度和复用行引擎，A+B 已通过 54 MHz 整机布局布线。实现包含二维整字 MOVE、Q22 行 Softmax 和两路 INT16 点积。19 份图仍需主机，原因见[逐族分析](espdl_rtl_zh.md)。

| 整机资源 | [P2 UART](../../../evaluation/npu/v2/reports/v2_opt_p2_resources.csv) | [A+B UART](../../../evaluation/npu/v2/reports/v2_ab_resources.csv) | 增量 |
|---|---:|---:|---:|
| LUT / ALU | 15,319 / 3,692 | 16,049 / 3,714 | +730 / +22 |
| FF | 6,678 | 6,831 | +153 |
| DSP | 18.75 | 20.75 | +2 |
| CLS | 10,204 | 10,350 | +146 |
| BSRAM / RAM16 | 30 / 126 | 30 / 126 | 0 / 0 |
| NPU 存储上限，含寄存器 | 31,337 B | 31,356 B | +19 B |

整机剩余 18 个 CLS。NPU 存储上限距严格的 32,000 B 限额仅 644 B，单加一块 2,304 B BSRAM 就会超限。外部 8 MiB SDRAM 单独计。

## 评估边界

早期预算以 P2 为基线，假设 CPU 只装载未经处理的权重、提交指令并读取最终结果。中间重排、分块、拼接、动态权重准备和所有数据相关的选择均在设备完成。图外预处理、NMS、CTC、声纹比对及 3 份浮点 DOAnet 不计入。Softmax、LayerNorm 和变形采样等假定允许定点近似，仍需校准和任务精度验证。

[原始扫描](../../../evaluation/npu/v2/espdl_area/survey.py)使用 P2 的 `wide` 调度。19 份图显式 Conv、Gemm、MatMul 共约 66.295 G MAC。若加上 LT-DETRv2 两份图的自定义 Attention 内部点积，还需计入约 5.005 G 和 12.011 G MAC。后者仍在主机，解释了[显式 MAC 全覆盖](espdl_staged_zh.md)时的 CPU 负担。

## 增量预算

以下为**实施前**按通用功能组估计的新增量。A 包括通用多维访问、行尾掩码和跨块调度，范围大于已实现的二维整字搬运。不能把该表直接加到现有 A+B 上，或用总额减去 A+B 实测差值推算剩余代价。

| 功能 | 新增 LUT | 新增 FF | 新增 ALU | 增量 DSP 预算 |
|---|---:|---:|---:|---:|
| A. 多维 DMA、边界、转置打包、跨块调度和 INT8 行 Softmax 扩展 | 1,100–1,900 | 500–850 | 200–370 | 0 |
| B. 两路宽位点积、DW、48 位累加、偏置、舍入和饱和 | 1,250–2,100 | 550–1,100 | 120–320 | 3 |
| C. 宽位逐元素、查表、广播、池化及跨块归约 | 800–1,500 | 350–700 | 110–240 | 1 |
| D. 长序列 Attention、指数与倒数、LayerNorm、RoPE 调度 | 1,000–1,800 | 450–900 | 140–350 | 复用 B/C |
| E. TopK、Gather、动态双线性采样、门控和框解码 | 1,200–2,300 | 500–1,000 | 160–420 | 复用 B/C |
| **19 份合计** | **5,350–9,600** | **2,350–4,550** | **730–1,700** | **4** |

假设错峰复用 X、W 和行缓存，不新增专用 RAM。按 P2 加上表中 FF，NPU 存储估为 31,631–31,906 B。若增加独立工作区则需重新计费。LT-DETRv2 还需要分批加载超出整片 SDRAM 的常量。

[独立电路](../../../evaluation/npu/v2/espdl_area/probes.sv)的[计数](../../../evaluation/npu/v2/espdl_area/gowin.csv)只检查面积与 DSP 映射，未验证完整算子和时序。[阶段 A 整机试验](../../../evaluation/npu/v2/espdl_area/stage_a/README.md)则记录了共享路径和保留窗口快路的差异。完整 A–E 的同一位流尚无整机布局布线数据。

## 复现

按[固定版本准备](espdl_zh.md#复现)后运行。第一条命令复核历史调度和张量容量。第二条在 `work/espdl_area` 生成独立工程，需 Gowin 工具，已有输出可省略 `--gw` 及路径。默认核对 CSV，`--write` 才会更新归档。

```powershell
python -B -m evaluation.npu.v2.espdl_area.survey
python -B evaluation/npu/v2/espdl_area/measure.py --gw ..\Gowin_V1.9.11.03_Education_x64\IDE\bin\gw_sh.exe
```
