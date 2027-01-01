# TinyNPU 验证与板测

[文档总览](npu_index_zh.md) · [RTL 设计](npu_design_zh.md) · [配置与 ABI](npu_config_zh.md) · [使用手册](npu_usage_zh.md) · [编译器](npu_toolchain_zh.md) · [历史摘要](npu_history_zh.md)

**所有回归使用同一套 32 MAC RTL。** `run_p5.sh`、`run_p6.sh`、`run_p7.sh` 是按功能组织的测试入口。硬件实现固定，P7 通过软件改变描述符和数据布局。比较旧版性能时使用已归档的原始报告，比较优化决策时在同一硬件上分别运行基线程序和优化程序。

## 1. 基础回归

在 WSL/Linux 的仓库根目录执行。准备 Python 3、宿主 C/C++ 编译器、Icarus Verilog、Verilator 和 GNU Make。`dv/run_npu.sh` 可自动加载 `$HOME/fpga-tools/oss-cad-suite/environment`。其他脚本直接从 PATH 获取工具。

```bash
bash dv/run_tn_mac.sh
bash dv/run_p6_math.sh
bash dv/run_sdram.sh
bash dv/run_npu.sh
TN_STREAM=1 bash dv/run_npu.sh
bash dv/run_tn_model.sh --rtl
bash dv/run_hybrid_runtime.sh
```

| 测试 | 检查内容 |
| --- | --- |
| [MAC](../../../dv/run_tn_mac.sh) | 32 路有符号乘加、初值与极值。`GOWIN_PRIM` 可指定 GW2A 的 `prim_sim.v`，缺少时跳过原语仿真 |
| [算术](../../../dv/tb_p6_math.sv) | 定点量化、GAP 和长内积的边界情况 |
| [SDRAM](../../../dv/run_sdram.sh) | 普通 SoC SDRAM 及 NPU 的 BL4 引脚、AHB 仲裁、刷新和 DMA 队列 |
| [执行器](../../../dv/run_npu.sh) | 先验证 [时钟桥](../../../dv/tb_tn_bridge.sv)，再用 [C++ 测试台](../../../dv/tb_npu.cpp) 检查邮箱、故障处理和指令列表。无参数时运行四组确定性分类用例 |
| [P7 C11 模型](../../../dv/run_tn_model.sh) | 已知答案、错误路径和打包图。`--rtl` 逐张量比较 C 与 RTL，另核对 DMA 字数。基础包的 104 张指令表覆盖全部 22 个操作码和 236 个输出张量，含 EW 广播减法。扩展回归见第 2 节 |
| [混合计划](../../../dv/run_hybrid_runtime.sh) | 计划校验、CPU 定点内核、段间调度与异常。混合图的 C/RTL 比较见 [混合执行](npu_hybrid_zh.md) |

`run_npu.sh` 默认直接实例化 `apb_tiny_npu`，由测试台插入可变 DMA 停顿。`TN_STREAM=1` 改用 [tb_tn_stream](../../../dv/tb_tn_stream.sv)，接入 [AHB SDRAM](../../../rtl/memory/ahb_sdram.sv) 与 [BL4 控制器](../../../rtl/memory/tn_sdram_bl4.sv)。两种模式都检查功能，周期应在相同存储模型下比较。`run_tn_model.sh --rtl` 默认使用 BL4，可用 `TN_STREAM=0` 切换。

裁剪路径可单独遍历 256³ 组有符号字节输入和上下界。

```bash
mkdir -p work
iverilog -g2012 -s tb_tn_clip -o work/tnclip.vvp \
    rtl/npu/v1/tn_post.sv rtl/npu/v1/tn_quant.sv dv/tb_tn_clip.sv
vvp work/tnclip.vvp
```

## 2. 算子和编译器专项

激活 [ONNX 编译环境](npu_toolchain_zh.md)。下列测试使用生成的输入和仓库内已有的参数，无需外部训练数据或连接 FPGA。各脚本会更新 `work/` 下的公共测试文件，应依次运行。

```bash
export TN_PY="$(command -v python)"
python -B -m tools.tinynpu.isa_selftest
bash dv/run_p5.sh
bash dv/run_p6.sh
bash dv/run_p7.sh
```

- `isa_selftest` 用 C 模型检查 Python 编码的 22 种操作码、卷积融合和 EW 广播组合，另覆盖 448×448 放大与第二参数区。
- [逐元素和视图](../../../dv/run_p5.sh) 覆盖 5 种二元运算、8 种 H/W/C 广播掩码、通道切片与拼接，另检查 ped035 三个输出头。
- [窗口与融合](../../../dv/run_p6.sh) 以可变停顿和 BL4 两种模式运行参数化卷积、残差、裁剪与 SiLU 组合，复查 127 个 EW/视图程序和 C 模型基础图。最后在 BL4 上验证 [48 组 ONNX 窗口和 7×7 残差程序](../../../tools/tinynpu/v1/conv_window_selftest.py)。见 `work/p6/stalls.log`、`work/p6/stream.log` 与 `work/p6/onnx/rtl.log`。
- [P7 软件](../../../dv/run_p7.sh) 用 [逐元素测试](../../../tools/tinynpu/v1/elementwise_selftest.py)、[窗口改写测试](../../../tools/tinynpu/v1/window_rewrite_selftest.py) 和 [算子组合图](../../../tools/tinynpu/v1/graph_coverage.py) 检查广播、窗口边界与权重展开。随后核对视图消除、查表合并和残差开销估算。`work/p7/latest_graphs.txt` 指向本次图报告目录，微图 RTL 日志为 `work/p7/rtl.log`。其中的校准集结果仅用于回归。

仅重放某个打包用例时，使用第 1 节生成的文件，按实际用例名替换 `ped035.cmd`。需要复用 `verify` 或图解码时保留 SDRAM 镜像。

```bash
TN_STREAM=1 TN_PACKED=1 TN_DUMP_TENSORS=1 \
    bash dv/run_npu.sh work/p1/tn_model_p7/ped035.cmd
cmp work/p1/tn_model_p7/ped035.cmd.tensors work/p1/tn_model_p7/ped035.reference.tensors
```

## 3. 准备完整模型和测试计划

完整回归额外需要固定公开 TFLite 模型、三张 Penn-Fudan 图片、五条已量化 MFCC 和 RISC-V 工具链。两个 Python 环境的 NumPy 版本不同。`TN_PY` 指向安装了 [ONNX 依赖](../../../tools/tinynpu/v1/requirements.txt) 的解释器，`PYTHON` 指向安装了 [LiteRT/Vela 依赖](../../../sdk/app/u55_models/tools/requirements.txt) 的解释器。按 [五模型应用](../../../sdk/app/u55_models/README.md) 准备后，在 WSL 的仓库根目录执行。首次运行需要网络。

```bash
export TN_PY="$HOME/venvs/tinynpu/bin/python"
export PYTHON="$HOME/fpga-tools/tn-u55-5.3.0/bin/python"
bash sdk/app/u55_models/run.sh fetch
"$PYTHON" -B sdk/app/u55_models/tools/public_board.py --prepare --out work/p1/p2_public
"$PYTHON" -B evaluation/npu/u55/replay_u55_32.py --prepare-board
TN_STREAM=1 TN_PACKED=1 TN_DUMP_TENSORS=1 TN_DUMP_SDRAM=0 \
    bash dv/run_npu.sh work/p1/p2_public/resnet8__FudanPed00001.cmd
bash dv/run_p6.sh --models
bash dv/run_p7.sh --models
```

[视觉模型准备程序](../../../sdk/app/u55_models/tools/public_board.py) 生成 VWW、ResNet8、MobileNetV2 和 EfficientNet-Lite0 的原始指令、参数、输入、C 参考及 LiteRT 对照，并缓存 `work/ped/*.rgbx`。[算子与 KWS 回放](../../../evaluation/npu/u55/replay_u55_32.py) 生成 `work/p1/u55_32_npu/` 的 KWS 混合计划与 RTL 张量。单独回放的 ResNet8 首张图是残差融合的参考。

`run_p6.sh --models` 在窗口专项中加入 ResNet8 与 KWS。`run_p7.sh --models` 生成 [分类排程](../../../dv/p7_models.py)、[检测图和视图](../../../dv/p7_view.py)、[KWS 布局](../../../dv/p7_kws.py) 的候选及对照程序。四个视觉模型各选第一张图的原始、按代价优化和全部融合三种程序做 BL4 RTL 检查，其余图片走 C 参考及板测。脚本最后生成 `work/p1/p7_*/plan.json` 和 `work/p7/pack/p7_pack.frame`。

## 4. FPGA 构建与实测

在仓库根目录的 PowerShell 中构建，或用 `-CheckOnly` 复核已有产物。`-CheckOnly` 不检查源码是否比位流更新。

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\fpga-build.ps1 -Npu -CheckOnly
Get-FileHash -Algorithm SHA256 .\fpga\npu\impl\pnr\tangnano20k_npu.fs
```

[构建检查](../../../sdk/fpga-build.ps1) 核对 ROM 初始化、`u_mac` 的 32 个 PADD9 和 32 个 MULT9X9、BL4、队列 DMA、XIP、窗口及行缓存实例，同时检查引脚、27/54 MHz 时钟的 setup/hold 与整机资源上限。报告来自 `fpga/npu/impl/`，普通布线时钟告警 PR1014 仍需结合时序报告复核。资源预算见 [P6 布局布线记录](../../../evaluation/npu/reports/npu_p6_resources.csv)。

完成第 3 节后连接单块板，按实际串口替换 `COM27`。以下命令会通过 JTAG 临时配置 FPGA 和 UART 加载 SRAM 固件，覆盖 SDRAM 测试区。先测独立 Ibex 打包程序，再运行八个推理套件。每次完整复测使用新的 `-RunTag`，避免混入之前的日志。

```powershell
$port = 'COM27'
$tag = 'current01'
.\dv\p7_pack.ps1 -Port $port
foreach ($suite in 'p7_resnet8','p7_vww','p7_mbv2','p7_lite0') {
    .\sdk\yolo-board.ps1 -Npu -Suite $suite -Repeat 2 -Port $port -RunTag $tag
}
.\sdk\yolo-board.ps1 -Npu -Suite p7_kws -Repeat 3 -Port $port -RunTag $tag
foreach ($suite in 'p7_view','p7_ew','p7_windows') {
    .\sdk\yolo-board.ps1 -Npu -Suite $suite -Port $port -RunTag $tag
}
```

| 套件 | 预期执行数 | 检查项 |
| --- | ---: | --- |
| 四个视觉模型 | 52 | 含 ResNet8 单处融合和 Lite0 全融合对照 |
| `p7_kws` | 30 | 五个 MFCC，各两种输入布局、三轮 |
| `p7_view` | 24 | 视图、查表、激活和 ped035 三输出头 |
| `p7_ew` | 59 | 逐元素、广播、门控与不规则通道 |
| `p7_windows` | 76 | 常规窗口、边界与残差 |
| **合计** | **241** | 不含独立的 50 对 Ibex 打包测量 |

## 5. 复核日志和计数

在 WSL 使用与 `-RunTag` 完全相同的标识。核对期间保留第 3 节的计划、参考输出、位流和固件。`p7_pack.ps1` 的日志固定写入 `work/p7/pack/uart.log`，再次运行前应另存需保留的记录。

```bash
"$TN_PY" -B -m dv.p7_board --run-tag current01
python3 -B -m dv.p7_pack --check
python3 -B -m evaluation.npu.u55.p7_report
```

[板测校验](../../../dv/p7_board.py) 读取 `work/p1/<suite>/board-npu-current01/` 下的 `uart.log`、`.raw` 和 `.json`，在 `work/p7/board/` 中生成 `runs.csv` 和 `uart.txt`。[汇总脚本](../../../evaluation/npu/u55/p7_report.py) 在同目录生成 `summary.csv`、`history.csv`、`pairs.csv` 和 `windows.csv`。独立 [打包测试](../../../dv/p7_pack.py) 的结果在 `work/p7/pack/pack.csv`。

- **核对输出时**，检查返回值、传输 CRC、最终可见输出与 `.gold` 的每个字节，以及与 C 参考一致的 DMA 计数。板上只读保留的输出头。中间张量由 C 与 RTL 逐条比较，通道视图完整记录父张量，写回计数只覆盖实际修改的通道。
- **核对计数时**，正常完成的指令表应满足 `status=2`、`index+1=count`、`cycles=fetch+exec+count`。NPU 耗时为 `cycles/54000` ms，主机报告的 Ibex 提交至完成时间为 `cpu_ticks/27000` ms，数据 DMA 字节数为 `4×(reads+writes)`。UART 传输、图像预处理、音频特征提取和检测后处理均需另计。
- **解释结果时**，固定图像与 MFCC 只用于部署验证。模型准确率需在独立数据集评估。U55-32 列来自 Vela 估算，归档的 FPGA 结果绑定当时的位流和输入，重新构建后应记录本次哈希。

归档入口包括 [历史摘要](npu_history_zh.md)、[板测逐次明细](../../../evaluation/npu/reports/npu_p7_board.csv)、[UART 记录](../../../evaluation/npu/reports/npu_p7_board_uart.txt)、[同板对照](../../../evaluation/npu/reports/npu_p7_pairs.csv)、[历史周期](../../../evaluation/npu/reports/npu_p7_history.csv) 和 [报告清单](../../../evaluation/npu/reports/README.md)。
