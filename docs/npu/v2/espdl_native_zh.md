# TinyNPU v2 A+B 与 ESP-DL YOLO26n

**YOLO26n 的 P4、S3 两种量化版本、512 和 640 两种分辨率均支持分段运行。** 每份图的 102 个卷积和 4 个矩阵乘都能生成 NPU 指令。主机 CPU 仍需调度分段、展开卷积窗口、重排矩阵、处理宽位激活与部分逐元素运算。板上 Ibex 负责加载和提交命令。当前无法将这四份图打成一次提交的纯 NPU 包。

[逐模型周期与输出摘要](../../../evaluation/npu/v2/reports/v2_ab_models.csv) · [逐节点分工](../../../evaluation/npu/v2/reports/v2_ab_nodes.csv) · [实板逐包记录](../../../evaluation/npu/v2/reports/v2_ab_y26.csv) · [19 份协同图 C 模型回归](../../../evaluation/npu/v2/reports/v2_ab_native_c.csv)

## 计算覆盖与实板验证

输入取自[原 YOLO 单图验证](espdl_yolo_zh.md)的 `bus.jpg`，源文件与样本分别核对 SHA-256。四份模型各有三个尺度的框回归和分类输出，共 24 个输出张量。这里验证固定输入的执行一致性，未测 COCO mAP。

| 每份模型的分工 | 512 | 640 |
|---|---:|---:|
| 图节点 | 309 | 308 |
| P2 计算优先调度已下放 | 186 | 170 |
| A+B `native` 下放 | 217 | 201 |
| A+B `native` 主机 | 92 | 107 |
| A+B `native-uart` 实板下放 | 57 | 46 |
| 实板段占全图显式卷积和矩阵乘 MAC | 10.25% | 9.24% |

- **计算优先**　`native` 用 C 指令模型逐段执行，按完整节点对照独立参考。每份图下放 75 个 INT8 卷积、21 个宽位普通卷积、6 个宽位 DW、4 个动态矩阵乘和 2 组 Softmax 与量化。原来的 `wide` 通过 INT8 部分积与主机重构实现其中 21 个宽位普通卷积，6 个宽位 DW 留在主机。新路径直接在两路宽位 MAC 上完成计算、偏置和量化。矩阵乘的输入打包和动态权重准备仍需主机。
- **实板分段**　`native-uart` 采用原串口预算筛选的 INT8 子图，额外下放全部 4 个动态矩阵乘、2 组 Softmax 与量化、完整 P5 框回归末层宽位 1×1 卷积。主机处理其余节点。全部 27 个宽位卷积的原生调度会为每对输出通道重复发送展开输入，串口任务只测其中一层。另用实图抽查 DW、PW 和 K=2304 的普通卷积。整字 MOVE 由独立用例验证，图内布局仍有主机参与。
- **剩余工作**　512 / 640 的主机节点包括 LUT 21 / 21、Swish 10 / 15、Add 5 / 6、Mul 2 / 2、重新量化 7 / 11、Transpose 16 / 16、Reshape 14 / 14、Concat 9 / 12、Split 6 / 8、Resize 2 / 2。纯 NPU 还需要宽位查表与逐元素运算、通道级布局转换、设备侧切块和跨段存储调度。部分形状操作可通过编译器视图消除。

### 54 MHz 实板分段周期

每行均使用 A+B 位流。毫秒值只把实测 NPU 段总周期除以 54,000，不含主机、UART、后处理或模型加载。两种调度覆盖的计算量不同，这些数字不能作为整网延迟与 ESP32-P4 或 S31 比较。

| ESP-DL 文件 | 包数 / 发射 | 上传 B | 回读 B | DV 周期 | FPGA 周期 | NPU 段 ms |
|---|---:|---:|---:|---:|---:|---:|
| P4 512 | 27 / 70 | 1,103,360 | 772,096 | 22,222,400 | 22,218,243 | 411.449 |
| P4 640 | 28 / 61 | 1,992,228 | 1,564,800 | 33,219,718 | 33,219,755 | 615.181 |
| S3 512 | 27 / 70 | 1,103,312 | 772,096 | 22,221,831 | 22,224,016 | 411.556 |
| S3 640 | 28 / 61 | 1,992,164 | 1,564,800 | 33,219,489 | 33,219,629 | 615.178 |

110 个分段共发射 262 条指令，回读 **4,673,792 B** 全部与 C 模型相同。相对 DV 的最大单图周期差约 0.019%。新调度增加了实际计算覆盖率，不能直接将其周期与 P2 串口小子集相减作为加速比。

验证依次检查 C 模型、BL4 仿真每条指令的物理结果、FPGA 状态和 DMA 计数、各包回读字节。随后从原图重放主机计算，每个入口重新生成命令、参数和输入字节，核对归档后注入实际板卡回读，检查后续各段及六个最终张量。实板只执行表中所列分段，回放由主机完成。

## 实现与取舍

[ISA 字段](isa_zh.md) · [指令生成](../../../tools/tinynpu/v2/espdl/native.py) · [C 模型](../../../tools/tinynpu/v2/cmodel/tn2_model.c) · [RTL](../../../rtl/npu/v2/compute/tn_softmax.sv) · [整机资源](../../../evaluation/npu/v2/reports/v2_ab_resources.csv)

| Gowin 整机 | 原 P2 UART | A+B UART | 增量 |
|---|---:|---:|---:|
| Logic | 19,767 | 20,519 | +752 |
| LUT | 15,319 | 16,049 | +730 |
| ALU | 3,692 | 3,714 | +22 |
| FF | 6,678 | 6,831 | +153 |
| CLS | 10,204 | 10,350 | +146 |
| DSP | 18.75 | 20.75 | +2 |
| BSRAM / RAM16 | 30 / 126 | 30 / 126 | 0 / 0 |
| NPU 存储上限，含寄存器 | 31,337 B | 31,356 B | +19 B |

GW2AR-18C 仍余 18 个 CLS。54 MHz NPU 与 27 MHz CPU 对应的报告 Fmax 为 54.010 MHz 和 36.180 MHz，最小建立、保持裕量为 +0.004 ns、+0.227 ns。Gowin PR1014 提示 `clk_27m_d` 使用普通布线。时序余量很小，需要对每次新布局重新验收。NPU 单独计入 13 个 BSRAM、102 个 RAM16 和 4,704 个寄存器位，距离 32,000 B 还有 644 B。共享 SDRAM 为 8 MiB。

- **A**　二维整字带符号步进 DMA 支持转置、补零、重复、反向以及边界保护。Softmax 对每行 4–400 个 INT8 输入做整行归一化。表项采用 22 位小数的上限，输入步长 1/8。公共比例可在归一化时抵消。对所有整数比例 1 到 2²² 穷举，4,069,486 同时使 256 项指数表的 L1 和 L2 误差最小，计算过程与样本无关。原比例 2²² 与浮点参考相比有 6 个差 1 的输出码，包括 S3 640 的一处。新比例在 12 份 YOLO 的 16 个边界、4,364,288 个码上均一致。未来输入仍可能存在定点误差。检查时与整数参考逐码比较，另对浮点量化边界要求差值不超过 1。
- **B**　两路独立有符号 INT16 乘加使用两个 MULTADDALU18X18，48 位累加与偏置，支持 W8A16 权重符号扩展。每行重读权重，逐位移位并舍入。K 最多 4095，每包最多 224 行，输入受 A 槽容量约束。当前实现优先满足容量和正确性，吞吐受重复搬运限制。
- **资源代价**　双线性插值保留窗口缓存。最近邻上采样及局部池化改用共享逐点路径。旧用例中 6 项读计数增加，例如 UP2 从 30 到 120 字，16×16×16 的 VALID 3×3 最大池化从 900 到 1,764 字。写入计数和输出保持一致。P2 的整网周期只适用于对应的历史位流。

## 回归与复现

[新增功能 34 项](../../../evaluation/npu/v2/reports/v2_native.csv)覆盖舍入、溢出、补零、搬运、真实 YOLO26 片段等。[旧功能 55 项](../../../evaluation/npu/v2/reports/v2_ab_compat.csv)覆盖 22 个原操作码。[异常 28 项](../../../evaluation/npu/v2/reports/v2_ab_invalid.csv)包含四次操作中途越界的精确读写计数。其他 15 份协同图在 A+B 上只做了完整 C 调度回归，既往 P2 的实板记录单列在[分段报告](espdl_staged_zh.md)。

先按[转换工具说明](../../../tools/tinynpu/v2/espdl/README.md)准备固定版本源模型、样本和 Python 环境。兼容性用例需预先生成 P7 的 `tn_model_p7` 与 `p7_ew`。在仓库根目录的 WSL 运行，使用新的工作目录或保留已生成的异常用例。

```bash
python -B -m dv.npu.v2.native_table
python -B -m dv.npu.v2.native
python -B -m dv.npu.v2.native_regression
python -B -m dv.npu.v2.native_errors
for group in y11 y26 vision tdnn; do python -B -m dv.npu.v2.staged native "$group"; done
python -B -m dv.npu.v2.staged prepare y26 --native-board
bash dv/npu/v2/run.sh v2_native v2_ab_compat v2_ab_invalid v2_ab_y26
```

在 Windows PowerShell 中构建整机。每次复测使用新标签。以下操作下载到 FPGA 易失 SRAM，测试数据写入 SDRAM。

```powershell
.\sdk\fpga-build.ps1 -Npu -NpuVersion 2
foreach ($name in 'v2_native','v2_ab_compat','v2_ab_invalid','v2_ab_y26') {
    .\dv\npu\v2\regression.ps1 -Suite $name -ResumeAfterDV -Port COM27 -RunTag ab02
}
```

回到 WSL，核对主机图与板卡实测结果并生成汇总。仅核对仓库归档时执行最后一条命令即可。

```bash
python -B -m dv.npu.v2.staged verify y26 --native-board --tag ab02
python -B -m dv.npu.v2.compact_resources > evaluation/npu/v2/reports/v2_ab_resources.csv
python -B -m dv.npu.v2.native_gate --write
python -B -m dv.npu.v2.native_gate
```
