# 第一阶段 A 在 Tang Nano 20K 上的容量试验

目标是在保留现有 Ibex、总线、SDRAM、UART 启动和 32 MAC 阵列的完整 SoC 上，验证 A 阶段关键增量能否布局布线。器件为 GW2AR-LV18QN88C8/I7，版本 C。使用 Gowin Education V1.9.11.03 和项目原有引脚、时钟及 `place_option 1` 配置。未替换正式 RTL 或位流。

[资源与时序原始汇总](routed.csv) · [试验工程生成器](prepare.py) · [19 份图的完整需求](../../../../../docs/npu/v2/espdl_full_npu_area_zh.md)

**缩减后的 A 阶段关键电路可以放入 Tang Nano 20K。建议先采用 `shared` 方案。** 在带地址大区间检查和 Q22 的两版中，保留全部窗口快路时未达 54 MHz，复用串行路由后时序达标。这是资源和时序结论，九份新增模型的整网验证尚未完成。

| 整机方案 | Logic / 20,736 | LUT | ALU | 寄存器 | CLS / 10,368 | NPU Fmax | Setup / Hold 裕量 (ns) | 54 MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 19,767 | 15,319 | 3,692 | 6,678 | 10,204 | 54.086 MHz | +0.030 / +0.256 | 通过 |
| stride | 20,330 | 15,789 | 3,785 | 6,679 | 10,314 | 55.262 MHz | +0.423 / +0.213 | 通过 |
| serial | 19,626 | 15,160 | 3,710 | 6,676 | 10,158 | 54.680 MHz | +0.230 / +0.077 | 通过 |
| guard | 20,225 | 15,684 | 3,785 | 6,679 | 10,288 | 51.331 MHz | −0.963 / +0.213 | 未通过 |
| **shared** | **19,557** | **15,090** | **3,711** | **6,676** | **10,170** | **55.141 MHz** | **+0.383 / +0.213** | **通过** |

所有版本 SoC 均使用 30 BSRAM、126 RAM16、18.75 DSP。NPU 存储上限均为 31,337 B，按整块计费并含寄存器。相对基线，`shared` 减少 229 LUT，增加 19 ALU，减少 2 个寄存器，净减少 210 Logic，剩余 1,179 Logic 和 198 CLS。收益来自改用串行路由和综合映射变化，不能据此断言新增功能没有成本。Fmax 为时序工具估值，不代表板测频率。

`guard` 的最差路径从描述符 D15 经运算类型选择进入 `u_geometry/reject_header`。若需保留窗口快路，建议提前寄存扩展类型后再做几何校验，并重新检查启动拍序和完整 SoC 时序。

## 测量边界

原先规划的通用多维 DMA、字节拼接、独立调度器和 Softmax 扩展粗估新增 1,300–2,270 Logic，当前基线只余 969。试验改为在原行 Softmax 状态机中分时复用读写指针、行列计数、握手和除法器。只搬运对齐的 32 位整字，内层和换行都支持源、目的独立有符号步进，可以填零。转置、通道补齐、边界和插零由编译器拆成多次操作。没有实现独立三维地址发生器、任意字节重排或自动命令链。

- `stride` 保留原窗口快路，扩展 Q20 行 Softmax 的输出量化指数，新增二维搬运。
- `serial` 将 UP2、MAXPOOL、AVGPOOL 切回已有串行路由，专用窗口只做 BILINEAR2。算子执行周期可能增加。
- `guard` 在 `stride` 基础上，增加搬运地址大区间检查和更宽的首址偏移，扩展行模式改用 Q22 指数表并限制每行至多 400 项。保留旧 Q0.7 行模式。
- `shared` 同时采用 `guard` 的地址检查与 Q22 精度，以及 `serial` 的窗口复用。

实验描述符尚未形成正式 ABI。前两版未加搬运地址范围保护，后两版只校验张量大区间，仍需验证重叠、逐张量边界和非法字段。所有试验仅用于评估，不用于板卡下载。

## 验证范围

[单元仿真](tb.cpp)使用 [8 份 YOLO11 的样例输入](samples.py)，按既有板测输入 SHA-256 核验。将每头 400 行分成两个 200 行批次。P4 半值取偶，S3 半值向正无穷，输出指数为 −8、−9 或 −11。Q22 最大分母为 400 × 2²²，仍可复用 31 位无符号求和与 256×32 位表。

[仿真记录](unit.txt)中 2,560,000 个输出码全部符合独立整数 Q22 计算。相对原图 FP32 Softmax 再量化，P4 检测图相差 4 码，S3 检测图相差 1 码，最大误差 1 LSB。其余 6 份一致。另验证了负跨距转置、交错写回、填零及越界拦截。这是单元级握手模型，未覆盖整机 BL4、C 指令模型或 FPGA 回读。

[四相卷积验证](phases.py)按实际张量依赖找到两份 YOLO11 分割和 OCR 检测共 4 处 InsertZeros → 2×2 卷积。按输出坐标奇偶拆成四个 1×1 卷积，再交错写回，避免物化 8,643,600 B 的最大插零张量。NumPy 下共 5,985,280 个中间输出码一致，三份图共 21 个最终输出摘要与归档一致。

目前没有完成 9 份图全部节点的 ISA 编排、分块访存、动态权重打包、布局转换及板测。时序通过限定在当前试验源码，不能直接推导整网性能或模型覆盖率。

## 复现

在仓库根目录运行。各版产物只生成在 `work/stage_a_*`，每次重新生成会覆盖同名试验工程。

```powershell
$area = 'evaluation/npu/v2/espdl_area/stage_a'
$gw = (Resolve-Path '..\Gowin_V1.9.11.03_Education_x64\IDE\bin\gw_sh.exe').Path
foreach ($mode in 'stride','serial','guard','shared') {
    python -B "$area/prepare.py" $mode
    if ($LASTEXITCODE) { throw 'prepare failed' }
    Push-Location "work/stage_a_$mode"
    try {
        & $gw area.tcl *> build.log
        if ($LASTEXITCODE) { throw 'build failed' }
    } finally { Pop-Location }
}
python -B -m evaluation.npu.v2.espdl_area.stage_a.collect
```

[汇总脚本](collect.py)还需要原始 `fpga/npu_v2/impl` 基线。仿真使用 WSL、Verilator、NumPy、原始 ESP-DL 和与归档匹配的输入，优先读取 `work/espdl/staged` 的输入包。

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m evaluation.npu.v2.espdl_area.stage_a.samples
python -B -m evaluation.npu.v2.espdl_area.stage_a.phases
obj=$(mktemp -d)
verilator -Wno-fatal --cc --exe --build -j 2 --top-module tn_softmax \
    work/stage_a_guard/tn_softmax.sv \
    "$PWD/evaluation/npu/v2/espdl_area/stage_a/tb.cpp" \
    --Mdir "$obj" -o unit -CFLAGS "-UNDEBUG"
"$obj/unit" work/stage_a_samples
```
