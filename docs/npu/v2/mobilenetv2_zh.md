# 用 C 模型逐步运行 MobileNetV2

[原理与接口](c_model_zh.md) · [可编译的 C 示例](../../../tools/tinynpu/v2/cmodel/examples/mbv2_trace.c) · [完整 62 步记录](../../../evaluation/npu/v2/reports/v2_mbv2_trace.csv) · [RTL 逐步周期](../../../evaluation/npu/v2/reports/v2_ab_qlarge_profile.csv)

这里用 ESP-DL 的 P4 版 `imagenet_cls_mobilenetv2_s8_v1` 和上游 `cat.jpg`。目标是复现一个输入的**整图整数推理**。从图像预处理到选出类别，只有中间 62 次 LAUNCH 在 NPU 上执行。示例中的索引从 0 起，地址为字节地址，PC 为命令字序号。

## 1. 生成一次可核对的输入

以下命令在仓库根目录执行，已用 WSL、小端主机、Python 3.12.4 和 C11 编译器验证。将 [ESP-DL 固定版本](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52) 解压到 `work/espdl/upstream`，保留 `models` 和 `examples`。输出目录用新路径。已有相同包可直接跳到第 2 步。

```bash
python -m pip install -r tools/tinynpu/v2/espdl/requirements.txt
up=work/espdl/upstream
out=work/full/docs-mbv2
python -B -m tools.tinynpu.v2 espdl \
  "$up/models/imagenet_cls/models/p4/imagenet_cls_mobilenetv2_s8_v1.espdl" \
  --example-root "$up" --out "$out"
python -B -m tools.tinynpu.v2 inspect "$out"
```

[输入处理](../../../tools/tinynpu/v2/espdl/inputs.py)解码 `examples/mobilenetv2_cls/main/cat.jpg`，将整张 300×300 图片按左上对齐最近邻缩到 224×224。RGB 三通道分别以 float32 计算 `sat8(round_even((pixel - mean) × (1/std) × 64))`。均值为 `[123.675,116.28,103.53]`，标准差为 `[58.395,57.12,57.375]`。指数为 −6。首像素打包后为 `d0 d1 e1 00`，即 `[-48,-47,-31,0]`。第 4 字节用于对齐，卷积只取 3 个通道。

[打包器](../../../tools/tinynpu/v2/espdl/package.py)对照 TinyNPU 语义的 NumPy 结果逐步核验 C 输出，并另外计算 ESP 语义的差异。`manifest.json` 记录哈希、步骤和形状。下表为绝对地址，`plan.json` 的 `offset` 相对 `0x30000000`。

| 文件 | SDRAM 地址 | 字节 | 用途 |
|---|---|---:|---|
| `model.params` | `0x30000000` | 3,687,456 | 权重、逐通道参数和表。第二常量区为空 |
| `sample_0.cmd.rgbx` | `0x30390000` | 200,704 | 槽 A，224×224×4 |
| `sample_0.cmd` | `0x30750000` | 2,340 | 585 个小端字，包含 END |
| `sample_0.reference.tensors` | 主机 | 6,793,288 | 按发射顺序拼接的物理输出 |
| `sample_0.gold` | 主机 | 1,000 | 对照最终 `0x30770000` 处的分类分数 |

## 2. 编译并运行独立 C 示例

```bash
out=work/full/docs-mbv2
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -Isdk/include -Itools/tinynpu/v1 -Itools/tinynpu/v2/cmodel \
  tools/tinynpu/v1/tn_model.c tools/tinynpu/v2/cmodel/tn2_model.c \
  tools/tinynpu/v2/cmodel/examples/mbv2_trace.c -o work/full/mbv2_trace
work/full/mbv2_trace "$out" > work/full/mbv2.csv
diff --strip-trailing-cr -u evaluation/npu/v2/reports/v2_mbv2_trace.csv work/full/mbv2.csv
```

`mbv2_trace.c` 按上表装入零初始化的 8 MiB 镜像，先用 `tn2_decode` 保存描述符，再从镜像独立执行 `tn2_model_run`。每次回调比较描述符、逐字节比较当前 Y，再输出 CSV。最后直接读 SDRAM 与 `gold` 比较。输出到标准错误的摘要应为

```text
rc=0 status=2 index=61 reads=4111128 writes=1698322 trace_bytes=6793288
PASS top1_index=281 score_s8=42
```

示例固定了这份包的大小、输出头和计数。CSV 的 `read_words/write_words` 是单步增量，`trace_offset` 是参考文件内的字节偏移，`y0…y3` 为有符号首四字节。CRC32 用于快速定位。`rhs` 等寄存器即使被继承，也只有当前模式需要时才参与运算。

## 3. 解码首个 LAUNCH

直接查看 `sample_0.cmd` 前 11 个小端字。`SET32` 的下一个字是数据，不单独译码。

| PC | 字值 | 生效的字段 |
|---|---|---|
| 0–1 | `81390000 834d0000` | D1 输入 A，D3 输出 B |
| 2–3 | `84000000 85000360` | D4 权重基址，D5 量化参数在参数文件偏移 `0x360` |
| 4–6 | `86e000e0 87200003 88700070` | D6–D8 给出 224×224×3 → 112×112×32 |
| 7–8 | `99000000 01010101` | D9 四边各补 1 |
| 9 | `8b007f00` | D11 裁剪区间 [0,127] |
| 10 | `02020101` | CONV3，步长 2，启用裁剪。C 描述符中 `c_cmd=0x01020101` |

D10 初值为 0，四个零点都为 0。PC 11 起只改写变化的字段，PC 17 发射 DW，沿用 D9 和 D11。`LAUNCH` 序号 1 对应 PC 17。

## 4. 手算左上角的第 1 通道

四边填充按 D9 原值执行。第一个 3×3 窗口覆盖输入行、列 −1 到 1，越界值等于 `zx`。九个核位置中只有 4、5、7、8 对点积有贡献。第一个 OC4 内通道 1 的权重在 `model.params[(tap×3 + rgb)×4 + 1]`。

| 核位置 | 输入 RGB | 权重 | 点积 |
|---:|---|---|---:|
| 4 | −48, −47, −31 | 50, 96, 23 | −7,625 |
| 5 | −47, −46, −30 | 6, 12, 0 | −834 |
| 7 | −45, −44, −27 | −37, −80, −21 | 5,752 |
| 8 | −45, −44, −27 | −5, −10, 1 | 638 |

和为 −2,069。参数偏移 `0x360 + 12 = 0x36c` 处的 `(bias,mul,shift)=(10549,1,10)`。计算 `round((−2069+10549)/1024)=8`，裁剪后仍为 8。通道 0 的 −95,787 经右移 14 位舍入为 −6，再裁成 0。因此槽 B 首四字节为 `[0,8,0,6]`，全层 CRC32 为 `18ABC4EC`。

本层每组 4 个输出通道读完整 RGBX 图一次、27 个权重字和 12 个量化字。读 `8×(224×224+27+12)=401720` 字，写 `112×112×8=100352` 字。不要把输入文件大小直接当作 DMA 读量。

## 5. 跟踪深度卷积、投影和残差

| 发射 | 运算与数据流 | 输出 H×W×C | 首四个 INT8 |
|---:|---|---|---|
| 1 | DW，B → A，各通道独立做 3×3 | 112×112×32 | 0, 35, 58, 28 |
| 2 | PW，A → B，投影到 16 通道 | 112×112×16 | −2, 3, 8, −9 |
| 3 | PW，B → A，扩张 | 112×112×96 | 0, 0, 21, 19 |
| 4 | DW，A → B，步长 2 | 56×56×96 | 8, 8, 0, 26 |
| 5 | PW，B → A，保留给跳连 | 56×56×24 | 6, −5, 2, 6 |
| 6 | PW，A → B | 56×56×144 | 0, 7, 2, 8 |
| 7 | DW，B → C，保持 A 不变 | 56×56×144 | 11, 5, 16, 9 |
| 8 | PW 加残差，C 与 A → B | 56×56×24 | 10, −22, −16, 3 |

- 第 2 步首通道的 `(13638−14025)/256` 舍入成 −2。每块装 `4×floor(1024/8)=512` 个像素，12,544 个像素分 25 块。读 `12544×8 + 25×4×(32+12)=104752` 字。
- 第 8 步 PC 76 的 `TN_F_ADD` 生效。首通道 `(12012−10880)/256` 先舍入为 4，两侧缩放均为 1，加第 5 步保留的 6 得 10。若此时才回读 A，得到的是第 5 步的输出，原图已被覆盖。
- 全图的 10 个 Add 中有 6 个融合入 PW，索引为 8、15、18、24、27、30。另 4 个在 38、42、50、55 单独发射。4 个重定标对应 13、35、47、52 的 LUT。加上 1 个 CONV3、17 个 DW、34 个 PW、GAP 和 FC，合计 62 次。完整地址及中间值见[逐步 CSV](../../../evaluation/npu/v2/reports/v2_mbv2_trace.csv)。

## 6. 从 7×7 特征图取出类别

1. 发射 59 把 7×7×320 投影为 7×7×1280，写到 `0x30770000`。
2. 发射 60 读 49 个位置。`D15=0x00524544` 选择扩展 GAP，`D12=0x10031` 表示乘 2 后除 49。通道 0 的和为 223，`round(223×2/49)=9`。输出 `[9,31,12,9,…]` 写到 `0x30760000`。
3. 发射 61 执行 FC，覆盖 `0x30770000`。类别 281 的点积为 84,926，偏置 716，乘 1 右移 11 位得到 42。PC 584 的 `f0000000` 结束提交。
4. 对 1,000 个**有符号**分数取 argmax，最高两项是 281 → 42、285 → 41。输出指数 −2，最高分对应 10.5。该图没有末尾 Softmax，分数不能直接解释成概率。

## 7. 分别核对数值和时间

| 证据 | 本样本的结果 |
|---|---|
| C 与 TinyNPU 语义 NumPy | 62 步通过。最后 1,000 B 的 CRC32 为 `687713D2` |
| [BL4 RTL 仿真](../../../evaluation/npu/v2/reports/v2_ab_qlarge_profile.csv) | `v2_ab_qlarge` 原分组下共 20,904,905 周期，含取指 2,014、检查 62、执行 20,902,829。逐步表的 −1 行为末尾开销 |
| [A+B 实板归档](../../../evaluation/npu/v2/reports/v2_ab_qlarge.csv) | 同一命令、参数和图片。最终 1,000 B 一致，20,904,686 周期，54 MHz 下约 387.124 ms。没有逐层板上回读 |
| [ESP 语义参考](../../../evaluation/npu/v2/reports/v2_ab_pure_models.csv) | 与 TinyNPU 相比，1,000 项中 772 项不同，最大绝对差 6，平均绝对差 1.376。这个样本不能证明跨框架逐位等价或数据集精度 |

[原始分组](espdl_ab_compare_zh.md#复核)用 `TN_CASE_JOBS=2` 跑 6 份文件。[仿真主程序](../../../dv/npu/v2/tb_stream.cpp)每个进程启动时复位一次。按原分组重放时，6 份结果和逐步周期与归档一致。将本例单独放入新进程，首层从 1,172,155 增至 1,172,165 周期，合计 20,904,915。其余步骤、输出及 DMA 计数均未变。C 模型不产生周期数。

若示例在 `trace[N]` 停止，先查 CSV 的 `trace_offset` 和 `bytes` 找到所属发射。例如 `trace[3487233]` 落在索引 8 的 `[3487232,3562496)`，对应残差输出的 `Y[1]`。先核对索引 7 的主支与索引 5 的旁路，再查量化参数。
