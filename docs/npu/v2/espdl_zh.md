# ESP-DL 模型在 TinyNPU v2 上的运行方式

[转换单个文件](../../../tools/tinynpu/v2/espdl/README.md) · [55 份文件逐项核对](espdl_ab_all_zh.md) · [整图耗时](espdl_ab_compare_zh.md) · [交互图表](espdl_ab_compare.html)

当前数据对应 [A+B 位流](../../../evaluation/npu/v2/reports/v2_ab_resources.csv)和 [ESP-DL 11edaa0](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models)。按导出文件计数，P4、S3 或输入尺寸不同的文件分开统计。

| 执行方式 | 文件数 | 测过什么 | 可以比较什么 |
|---|---:|---|---|
| 整图 NPU | 33 | 17 份 P4、16 份 S3。每份一个样本，C 模型、BL4 RTL 仿真和 FPGA 最终输出一致 | 54 MHz 模型执行时间。与 P4、S31 对照均选 P4 文件 |
| 主机 CPU 协同 | 19 | 计算优先调度用 C 模型验证。串口调度的 284 个程序包经三端核对，再注入实板回读重放主机图 | 实际下放的 NPU 段周期和覆盖率。缺少主机、传输等耗时，不能计算整网加速比 |
| 浮点暂缓 | 3 | DOAnet 含浮点计算和跨帧状态 | 无 TinyNPU 计时 |

板上 Ibex 负责启动和提交，协同图的主机指运行 Python 的 PC。三端一致只覆盖测试输入。ESP 侧为[上游公布的配置和计时](espdl_public_zh.md)，320 MHz 一栏仅按实测周期不变换算。

## 按问题查阅

- **整图编译在哪里停下**　先看[扫描结果](../../../evaluation/npu/v2/reports/v2_ab_scan.csv)的 `lower_error`，再看[映射限制](espdl_rtl_zh.md)和[逐节点分工](../../../evaluation/npu/v2/reports/v2_ab_native_nodes.csv)。第一个报错只能定位首个障碍。
- **如何拆图和验证**　[调度与串口推理](espdl_staged_zh.md)说明如何生成和重放各段，[A+B 与 YOLO26](espdl_native_zh.md)说明哪些运算进入硬件及怎样检查回读。
- **如何判断预测结果**　[分类、检测和特征](espdl_samples_zh.md) · [YOLO](espdl_yolo_zh.md) · [TDNN 和 OCR](espdl_audio_ocr_zh.md) · [LT-DETRv2](espdl_ltdetr_zh.md)。这些是固定样本的语义检查，未做数据集精度评测。

## 复现

以下命令在仓库根目录执行。仅核对已提交的记录时，在 Linux 或 WSL 安装 Python 3.10+ 和[依赖](../../../tools/tinynpu/v2/espdl/requirements.txt)即可。无需启动板卡。

```bash
python -m pip install -r tools/tinynpu/v2/espdl/requirements.txt
python -B -m evaluation.npu.v2.espdl.ab_coverage --check
python -B -m evaluation.npu.v2.espdl.pure --check
python -B -m evaluation.npu.v2.espdl_ab_chart --check
python -B -m dv.npu.v2.native_gate
```

要从源文件重跑转换和 C 模型，还需 Git、C11 编译器和以下固定版本。已有相同检出时跳过前三条命令。权重、样本和构建产物保留在 `work/`。

```bash
git clone --filter=blob:none --no-checkout https://github.com/espressif/esp-dl.git work/espdl/upstream
git -C work/espdl/upstream sparse-checkout set models examples esp-dl/vision esp-dl/fbs_loader
git -C work/espdl/upstream checkout --detach 11edaa0007937e5a5173cc5d16f1caf828111c52
export OPENBLAS_NUM_THREADS=1
python -B -m evaluation.npu.v2.espdl.public --check
python -B -m tools.tinynpu.v2.espdl.selftest --upstream work/espdl/upstream
python -B -m evaluation.npu.v2.espdl.ab_scan --check
```

重做 DV 和实板测试时，先准备 [A+B 位流和固件](espdl_native_zh.md#回归与复现)，再分别按[整图测试](espdl_ab_compare_zh.md#复核)和[分段测试](espdl_ab_all_zh.md#复核)执行。重建报告前核对位流哈希、运行标签和输入包。

## 历史记录

[初版 31 份整图](espdl_board_zh.md) → [P0 激活与视图](espdl_p0_zh.md) → [P1 访存与归约](espdl_p1_zh.md) → [P2 注意力与启动](espdl_p2_zh.md) · [P2 整图记录](espdl_p2_board_zh.md) · [扩展前的面积估算](espdl_full_npu_area_zh.md)

初版命令保留在提交 `914cbef` 的同名文档中。上述周期各自对应当时的 RTL、编译器、样本和位流。A+B 复用了部分输入包并重新板测。
