# 阶段 A 容量试验（P2 基线，历史记录）

在 Tang Nano 20K（GW2AR-LV18QN88C8/I7 C）上，`shared` 以串行池化和最近邻上采样换取逻辑空间。加上二维搬运和 Q22 行 Softmax 后，整机布局布线通过 54 MHz。保留窗口快路的 `guard` 未通过。当前 [A+B 架构](../../../../../docs/npu/v2/architecture_zh.md) 已有后续改动，资源和时序以 [v2_ab_resources.csv](../../reports/v2_ab_resources.csv) 为准。

[资源与时序原始汇总](routed.csv) · [试验工程生成器](prepare.py) · [19 份图的完整需求](../../../../../docs/npu/v2/espdl_full_npu_area_zh.md)

| 整机方案 | Logic / 20,736 | LUT | ALU | 寄存器 | CLS / 10,368 | NPU Fmax | Setup / Hold 裕量 (ns) | 54 MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 19,767 | 15,319 | 3,692 | 6,678 | 10,204 | 54.086 MHz | +0.030 / +0.256 | 通过 |
| stride | 20,330 | 15,789 | 3,785 | 6,679 | 10,314 | 55.262 MHz | +0.423 / +0.213 | 通过 |
| serial | 19,626 | 15,160 | 3,710 | 6,676 | 10,158 | 54.680 MHz | +0.230 / +0.077 | 通过 |
| guard | 20,225 | 15,684 | 3,785 | 6,679 | 10,288 | 51.331 MHz | −0.963 / +0.213 | 未通过 |
| **shared** | **19,557** | **15,090** | **3,711** | **6,676** | **10,170** | **55.141 MHz** | **+0.383 / +0.213** | **通过** |

[原表](routed.csv) 中五个版本均含 Ibex、UART 启动、SDRAM 和 32 MAC，使用 30 BSRAM、126 RAM16、18.75 DSP，NPU 存储上限 31,337 B。对比 P2，`shared` 节省 210 Logic，剩 198 CLS。Fmax 来自静态时序分析。试验位流只用于评估。

## 测量边界

- `stride` 保留原窗口快路，扩展 Q20 行 Softmax 的输出量化指数，新增二维搬运。
- `serial` 将 UP2、MAXPOOL、AVGPOOL 切回已有串行路由，专用窗口只做 BILINEAR2。算子执行周期可能增加。
- `guard` 在 `stride` 基础上，增加搬运地址大区间检查和更宽的首址偏移，扩展行模式改用 Q22 指数表并限制每行至多 400 项。保留旧 Q0.7 行模式。
- `shared` 同时采用 `guard` 的地址检查与 Q22 精度，以及 `serial` 的窗口复用。

试验 MOVE 复用行 Softmax 的指针、握手和计数器，按整字独立步进或填零。`stride`、`serial` 缺少搬运范围保护，`guard`、`shared` 只检查大区间。试验描述符不能用于生成当前指令流。

## 验证范围

[单元仿真](tb.cpp)使用 [8 份 YOLO11 的样例输入](samples.py)，按既有板测输入 SHA-256 核验。将每头 400 行分成两个 200 行批次。P4 半值取偶，S3 半值向正无穷，输出指数为 −8、−9 或 −11。Q22 最大分母为 400 × 2²²，仍可复用 31 位无符号求和与 256×32 位表。

[仿真记录](unit.txt)中 2,560,000 个输出码全部符合独立整数 Q22 计算。相对原图 FP32 Softmax 再量化，P4 检测图相差 4 码，S3 检测图相差 1 码，最大误差 1 LSB。其余 6 份一致。另验证了负跨距转置、交错写回、填零及越界拦截。这是单元级握手模型，未覆盖整机 BL4、C 指令模型或 FPGA 回读。

[四相卷积验证](phases.py)按实际张量依赖找到两份 YOLO11 分割和 OCR 检测共 4 处 InsertZeros → 2×2 卷积。按输出坐标奇偶拆成四个 1×1 卷积，再交错写回，避免物化 8,643,600 B 的最大插零张量。NumPy 下共 5,985,280 个中间输出码一致，三份图共 21 个最终输出摘要与归档一致。

这些结果只验证单元和图变换。模型分段与整图覆盖见 [A+B 的 55 份导出文件核对](../../../../../docs/npu/v2/espdl_ab_all_zh.md)。

## 复现

[prepare.py](prepare.py) 用精确字符串替换 P2 的 `tn_engine.sv`、`tn_route.sv` 和 `tn_softmax.sv`。直接在 A+B 上运行会触发断言。以下 PowerShell 命令在独立工作树中保留 A+B 的试验脚本和样本索引，只还原这三个文件到 `22d3166`。从仓库根目录执行，使用 Gowin Education V1.9.11.03。

```powershell
git worktree add --detach ../tinynpu-stage-a 0bc4862
if ($LASTEXITCODE) { throw 'worktree failed' }
Set-Location ../tinynpu-stage-a
$rtl = 'rtl/npu/v2/compute'
git restore --source=22d3166 --worktree -- "$rtl/tn_engine.sv" "$rtl/tn_route.sv" "$rtl/tn_softmax.sv"
if ($LASTEXITCODE) { throw 'restore failed' }
.\sdk\fpga-build.ps1 -Npu -NpuVersion 2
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

[collect.py](collect.py) 比对该工作树中新建的 P2 基线 `fpga/npu_v2/impl` 和四个 `work/stage_a_*` 工程，忽略含时间戳的位流摘要。不要混用 A+B 的构建目录。单元仿真还需要 WSL、Verilator、NumPy 和该工作树下的 `work/espdl/upstream`，优先读取 `work/espdl/staged` 的历史输入。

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
