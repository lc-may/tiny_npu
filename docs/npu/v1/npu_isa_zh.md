# TinyNPU v1 指令集与 C 模型对照

[文档总览](npu_index_zh.md) · [RTL 设计](npu_design_zh.md) · [编译工具链](npu_toolchain_zh.md) · [寄存器与配置](npu_config_zh.md) · [C11 模型使用指南](npu_c_model_zh.md) · [Arm Ethos-U55 指令对照](#7-arm-ethos-u55-指令对照)

TinyNPU 的一条指令是一个 **64 字节的 `tn_op_desc`**，描述一次张量运算。纯 NPU 的 `.cmd` 文件由这些描述符顺序拼接而成，没有文件头或结束指令。执行从给定基址开始，完成 `count` 条或遇到第一处错误时停止。[TNHY 混合计划](npu_hybrid_zh.md)由软件解析，只有其中的 NPU 指令段交给 `tn_model_run`。

当前 RTL 和 [P7 C 模型](npu_c_model_zh.md)实现全部 22 个操作码。[ONNX 编译器](npu_toolchain_zh.md)使用同一套 TinyNPU v1 编码，窗口改写、广播、通道视图和融合策略都落到下列字段。[TNHY 混合计划](npu_hybrid_zh.md)中的 NPU 段另受 SDK 运行时校验约束。

编码取自 [SDK 的 `tiny_npu_ops.h`](../../../sdk/include/tiny_npu_ops.h)。[`tn_model_check`](../../../tools/tinynpu/v1/tn_model.c#L86-L219) 校验描述符，[`tn_model_layout`](../../../tools/tinynpu/v1/tn_model.c#L221-L245) 在校验通过后给出各操作数的字节数。下表链接到 [`execute`](../../../tools/tinynpu/v1/tn_model.c#L474-L574) 的各条执行路径。第 6 节用 `PW + ADD` 演示如何从原始指令字复算输出。

## 1. 操作码速查

取 `opcode = cmd & 0xff`。表中 `Ci = cin`、`Co = cout`，`K` 为单个输出通道的内积长度。除特别标明的维度外，输出保持输入的高、宽和通道数。`S` 表示高和宽各自变为 `ceil(输入长度 / 步长)`。最后一列给出[基础测试](../../../dv/tn_model_vectors.py)、[逐元素与视图测试](../../../dv/p5_vectors.py)或[卷积窗口测试](../../../dv/p6_vectors.py)中的用例名。生成的文件名为 `<用例名>.cmd`。

| 编号 | SDK 操作码 | 运算与专用字段 | C 实现 | 示例向量 |
| ---: | --- | --- | --- | --- |
| 1 | `TN_CONV3` | RGB 3×3 卷积，`Ci=3`，`K=27`，空间尺寸 S，输出 Co 通道 | [`mac`](../../../tools/tinynpu/v1/tn_model.c#L333-L408) | `conv_rgb` |
| 2 | `TN_PW` | 1×1 卷积，`K=Ci`，输出 Co 通道，可融合残差加法 | [`mac`](../../../tools/tinynpu/v1/tn_model.c#L385-L403) | `pw_add` |
| 3 | `TN_DW` | 逐通道卷积，`Ci=Co`。默认 3×3、空间尺寸 S。可设 `Kh×Kw`，`K=Kh×Kw` | [`mac`](../../../tools/tinynpu/v1/tn_model.c#L385-L403) | `dw3`、`edge_dw_8x8` |
| 4 | `TN_ADD` | 与同形 RHS 相加，`zx=zm`，D12–D15 分别缩放两路 | [`scaled_sum`](../../../tools/tinynpu/v1/tn_model.c#L281-L286) | `add` |
| 5 | `TN_RELU6` | 用 D11 的上下限直接裁剪 INT8 输入，范围由软件给定 | [`execute`](../../../tools/tinynpu/v1/tn_model.c#L491-L494) | `relu` |
| 6 | `TN_GAP` | 每通道先减 `zx` 再求全图均值，加 `zy`，输出 1×1×Ci | [`execute`](../../../tools/tinynpu/v1/tn_model.c#L495-L505) | `gap` |
| 7 | `TN_FC` | 全连接，1×1×Ci → 1×1×Co，`K=Ci`，尾通道填 `zy` | [`mac`](../../../tools/tinynpu/v1/tn_model.c#L373-L403) | `fc_tail` |
| 8 | `TN_UP2` | 最近邻放大，高宽各翻倍，每个像素复制到 2×2 区域 | [`execute`](../../../tools/tinynpu/v1/tn_model.c#L510-L517) | `up2` |
| 9 | `TN_CONCAT` | 每像素先写 X 再写 RHS，`Co>Ci`，RHS 有 `Co-Ci` 个通道，`zr=zx` | [`execute`](../../../tools/tinynpu/v1/tn_model.c#L518-L524) | `concat` |
| 10 | `TN_SLICE` | 每像素取通道区间 `[D12,D12+Co)`，D12 须为 4 的倍数，`D12+Co≤Ci` | [`execute`](../../../tools/tinynpu/v1/tn_model.c#L525-L529) | `slice` |
| 11 | `TN_MAX5` | 固定 5×5 最大池化，步长 1，四边各补 2，只比较有效像素 | [`pool`](../../../tools/tinynpu/v1/tn_model.c#L444-L472) | `max5` |
| 12 | `TN_IM2COL3` | 按 `[ky][kx][ic]` 展平 3×3 窗口，空间尺寸 S，`Co=9×Ci`，越界填 `zx` | [`execute`](../../../tools/tinynpu/v1/tn_model.c#L533-L540) | `im2col` |
| 13 | `TN_SILU` | 逐元素 SiLU，输入输出为有符号 Q4.4，`zx=zy=0` | [`silu`](../../../tools/tinynpu/v1/tn_model.c#L267-L273) | `silu` |
| 14 | `TN_DENSE3` | 普通卷积，输出 Co 通道。默认 3×3、空间尺寸 S。可设 `Kh×Kw`，`K=Kh×Kw×Ci` | [`mac`](../../../tools/tinynpu/v1/tn_model.c#L333-L408) | `dense_small`、`edge_dense_rect` |
| 15 | `TN_MAXPOOL` | D12 指定窗口，按显式补边计算输出高宽，取有效像素最大值 | [`pool`](../../../tools/tinynpu/v1/tn_model.c#L444-L472) | `maxpool` |
| 16 | `TN_AVGPOOL` | 窗口和尺寸同 MAXPOOL，对有效像素的原始 INT8 值求均值 | [`pool`](../../../tools/tinynpu/v1/tn_model.c#L444-L472) | `avgpool` |
| 17 | `TN_DW5` | 逐通道 5×5 卷积，`Ci=Co`，`K=25`，空间尺寸 S | [`mac`](../../../tools/tinynpu/v1/tn_model.c#L385-L403) | `dw5` |
| 18 | `TN_LUT` | 按输入的无符号字节查 INT8 表，D12 选共享表或 16 张通道表 | [`execute`](../../../tools/tinynpu/v1/tn_model.c#L545-L551) | `lut16` |
| 19 | `TN_MUL` | 两路去零点后相乘，D12/D13 缩放，D14 选广播方式，D15 为 0 | [`execute`](../../../tools/tinynpu/v1/tn_model.c#L552-L560) | `mul1` |
| 20 | `TN_SOFTMAX` | 1×1×Ci 向量，查 Q20 指数表并归一化，`zy=-128`，D12–D15 全为 0 | [`softmax`](../../../tools/tinynpu/v1/tn_model.c#L410-L423) | `softmax` |
| 21 | `TN_BILINEAR2` | 双线性放大，高宽各翻倍，`win×(Ci/4)≤2047` 个字，D12–D15 全为 0 | [`bilinear2`](../../../tools/tinynpu/v1/tn_model.c#L427-L442) | `p2_bilinear_3_5_12` |
| 22 | `TN_EW` | 支持双输入 ADD、SUB、MUL、MIN、MAX。D9 选择运算和 H/W/C 广播 | [`elementwise`](../../../tools/tinynpu/v1/tn_model.c#L294-L312) | `ew_sub_hc`、`ew_sub_wc` |

## 2. 解码 64 字节描述符

每条指令有 16 个小端 32 位字，`Dn` 的字节偏移为 `4×n`。同一字内按低位到高位列出字段。[指令编码](../../../tools/tinynpu/v1/encoding.py)与[测试向量](../../../dv/tn_model_vectors.py)共享这一布局。按字段宽度读取时，Python `struct` 的格式为 `<6I6H4B6bH4I`，按字读取时用 `<16I`。

| 字 | `tn_op_desc` 字段 | 含义 |
| --- | --- | --- |
| D0 | `cmd` | 版本、步长、融合标志、操作码 |
| D1、D2、D3 | `x`、`rhs`、`y` | 输入、第二输入、输出的 SDRAM 字节地址 |
| D4、D5 | `weights`、`qparams` | 权重与量化记录地址，或同一张表的地址 |
| D6、D7、D8 | `hin, win`、`cin, cout`、`hout, wout` | 每字两个无符号 16 位数，先低后高 |
| D9 | `top, bottom, left, right` | 四个无符号 8 位补边长度。`TN_EW` 使用低字节编码运算和广播 |
| D10 | `zx, zm, zr, zy` | 四个 INT8 零点，分别对应 X、MAC 中间结果、RHS、Y |
| D11 | `clip_min, clip_max, reserved` | 两个 INT8 裁剪端点。置 `TN_F_WINDOW` 时高 16 位描述窗口，其余情况写 0 |
| D12–D15 | `lhs_mul, lhs_shift, rhs_mul, rhs_shift` | 两组 32 位无符号乘数和移位量，部分指令另有定义，见速查表 |

### D0 指令头

```c
uint32_t cmd = TN_ABI_V1 | (s << TN_STEP_SHIFT) | flags | opcode;
```

| 位 | 字段 | 合法值 |
| --- | --- | --- |
| `[31:24]` | ABI | 固定为 1，`TN_ABI_V1 = 0x01000000` |
| `[23:18]`、`[15:13]` | 保留 | 必须为 0 |
| `[17:16]` | 步长 `s` | 通常为 1。只有 CONV3、DW、IM2COL3、DENSE3、MAXPOOL、AVGPOOL、DW5 可设为 2 |
| `[12]` | `TN_F_WINDOW` | 仅 DW、DENSE3 可用。D0 给出纵向步长，D11 高半字给出其余窗口参数 |
| `[11]` | `TN_F_VIEW` | 可配 PW、DW、DW5 和 DENSE3，不能与残差同时启用。DENSE3 仅支持输出视图 |
| `[10]` | `TN_F_SILU` | 对算子结果或已裁剪的结果执行 Q4.4 SiLU |
| `[9]` | `TN_F_ADD` | 在卷积结果上融合残差，D2 必须提供与输出同形的 RHS |
| `[8]` | `TN_F_RELU6` | 在可选残差之后按 D11 裁剪 |
| `[7:0]` | `opcode` | 1–22 |

执行顺序固定为 **算子 → 残差加法 → 裁剪 → SiLU**，跳过未启用的步骤。独立 `TN_RELU6`、`TN_SILU` 均使用自己的操作码，`flags=0`。独立或融合裁剪都要求 `clip_min≤clip_max`。

| 操作码 | `TN_F_ADD` | `TN_F_RELU6` | `TN_F_SILU` | 限制 |
| --- | --- | --- | --- | --- |
| CONV3、PW、DW、DENSE3、DW5 | 可选 | 可选 | 可选 | 包括不融合在内共 8 种组合。视图占用 D12–D15，不能再选 ADD |
| FC、ADD、MUL、EW | 禁止 | 可选 | 可选 | 包括不融合在内共 4 种组合。EW 的广播仅作用于该算子本身 |
| 其余操作码 | 禁止 | 禁止 | 禁止 | 如需其他后处理，另发指令 |

SiLU 的输入和输出都必须按有符号 Q4.4 解释。[指令头检查](../../../tools/tinynpu/v1/tn_model.c#L99-L105)要求融合 SiLU 时 `zy=0`，若是未融合残差的 MAC，还要求 `zm=0`。有残差时，`zm` 是加法之前的中间零点，可以非零。软件须另行保证尺度为 `1/16`。

### 实例解码 · ped035 第一条卷积

在仓库根目录用小端 Linux 或 WSL 读取 [`ped.cmd`](../../../evaluation/npu/yolo/ped035/ped.cmd) 的前 64 字节。每行从左至右是四个字，左侧是文件偏移。

```bash
od -Ax -tx4 -N64 -w16 evaluation/npu/yolo/ped035/ped.cmd
```

```text
000000 01020101 30390000 00000000 304d0000
000010 30000000 300001b0 00e000e0 00100003
000020 00700070 01010101 00000000 00006000
000030 00000000 00000000 00000000 00000000
000040
```

- D0 的 `0x01020101` 选中 ABI v1、步长 2、`TN_F_RELU6` 和 `TN_CONV3`。D11 的低两字节是 `00 60`，输出裁剪到 `[0,96]`。
- D1、D3 指向 `TN_A` 和 `TN_B`。D6–D8 解出 `224×224×3 → 112×112×16`。D9 四边都是 1，本条使用对称补边。
- D4 为 `0x30000000`，D5 为 `0x300001b0`。本例权重占 `27×16=432` 字节，恰好等于两地址之差。量化记录还需 `12×16=192` 字节。

## 3. 形状、地址与操作数长度

### 张量与指令表

张量为单张 INT8 NHWC4。以下连续布局规则适用于未设置 `TN_F_VIEW` 的指令。记 `C4(c) = 4×ceil(c/4)`，每像素按通道连续存储，低字节在前。`tn_model_layout` 给出的 `x`、`y` 分别为 `hin×win×C4(Ci)` 和 `hout×wout×C4(Co)` 字节。`hin, win` 均在 1–224，`Ci, Co` 均在 1–1280，且遵循以下规则。

- 除 CONV3 和 Softmax 外，输入通道数必须是 4 的倍数。CONV3 只读 RGB，每像素的第 4 字节不参与点积。Softmax 可接收任意合法通道数。
- 除 FC 和 Softmax 外，输出通道数必须是 4 的倍数。最后一组不足 4 个有效通道时，FC 的补位写 `zy`，Softmax 的补位写 `-128`。
- D1–D5 中用到的地址必须是 4 字节对齐的 SoC 地址。在主机镜像中用 `sdram + (addr - TN_MODEL_BASE)` 定位，`TN_MODEL_BASE=0x30000000`，镜像大小为 8 MiB。

| 用途 | 地址和跨度规则 |
| --- | --- |
| X、Y、RHS | 从 `TN_A=0x30390000`、`TN_B=0x304d0000`、`TN_C=0x30610000` 三个槽首地址中选择，每槽最多 `0x140000` 字节。还可用 `0x30760000 + i×0x10000`，`i=0..9`，每槽 64 KiB。Y 必须与所有输入分槽，X 和 RHS 可同址 |
| D4、D5 | MAC 权重与量化记录均放在 `[0x30000000,0x30390000)`，两段可以分开。也可一起放在 `[TN_PARAM2,TN_LIST)`，即 `[0x30630000,0x30750000)`。使用第二常量区时，软件须将整张指令表中 C 槽的张量限制在前 128 KiB。LUT 和 Softmax 只使用第一常量区 |
| 指令表 | `list≥TN_LIST=0x30750000`，64 字节对齐，`count>0`。`list+64×count≤0x30760000`。从 `TN_LIST` 开始最多容纳 1024 条 |

### 通道视图

`TN_F_VIEW` 保持逻辑 `Ci/Co`。D1、D3 为父槽首加 4 字节对齐的通道偏移，D12、D13 为输入、输出父张量通道数，D14、D15 为 0。父通道数为 4 的倍数且不超过 1280。`tn_tensor_base` 去除地址低 11 位后得到槽首，两侧分别检查 `偏移 + 逻辑通道数 ≤ 父通道数`。DENSE3 只支持输出视图，要求 `D12=Ci` 且 D1 的偏移为 0。

```text
X(h,w,c) = D1 + (h × win  + w) × D12 + c
Y(h,w,c) = D3 + (h × wout + w) × D13 + c
```

`tn_model_layout` 返回整个父张量的物理长度，实际只读写逻辑通道。通道视图可直接实现部分切片和拼接，详见[地址示例](npu_config_zh.md#66-通道视图)。

### 第二输入的长度

D2 由 ADD、融合 ADD、CONCAT、MUL 和 EW 使用。`sizes.rhs` 对两种加法等于 `sizes.y`，对 CONCAT 等于 `sizes.y - sizes.x`，对 MUL 和 EW 随广播方式变化。`tn_model_layout` 只报告缓冲区字节数，重复读取会使 DMA 流量超过缓冲区大小。

### D9 补边与输出尺寸

[`pixel`](../../../tools/tinynpu/v1/tn_model.c#L319-L323) 在未设置 `TN_F_WINDOW` 时将输出位置 `(oy,ox)` 和核内坐标 `(ky,kx)` 映射到输入位置 `(oy×s+ky-top, ox×s+kx-left)`。高宽两轴分别检查。

- **固定窗口**下，CONV3、DW、DENSE3、IM2COL3 的窗口半径 `r=1`，**DW5** 的 `r=2`。每轴前后补边可为 `(r,r)`。步长 2 且该轴输入长度为偶数时，还可用 `(r-1,r)`。两种写法的输出长度相同，窗口起点相差一个像素。SDK 的 [`tn_same_upper3` 和 `tn_same_upper5`](../../../sdk/include/tiny_npu_ops.h#L104-L115) 会在符合条件的轴上选后者。MAC 跳过越界采样，等效于输入补 `zx`。
- **MAX5** 固定四边补 2。**MAXPOOL、AVGPOOL** 用 `D12 = 256×Kh + Kw`，核高宽各为 1–5，高 16 位为 0。每边补 0–2 且小于该轴核长 `k`。每轴 `out = 1 + floor((in + before + after - k)/s)`，结果须在 1–224。三种池化都跳过越界样本。
- **TN_EW** 要求步长 1，保持 H/W/C。D9 的位 0–2 选 ADD、SUB、MUL、MIN、MAX（0–4），位 3–5 分别广播 RHS 的 H、W、C，其余位为 0。详见[逐元素运算](#ew-运算与广播)。
- **其他指令**要求 D9 为 0，步长为 1。UP2、BILINEAR2 的输出像素数是输入的四倍，最高 448×448。RTL、C 模型与编译器均检查完整输出长度。[TNHY](npu_hybrid_zh.md) 的 NPU 段另有每条指令最多输出 65,535 像素的限制。

### 参数化卷积窗口

设置 `TN_F_WINDOW` 后，D9 仍按上、下、左、右排列。D11 低 16 位仍可用于裁剪。[SDK 编码](../../../sdk/include/tiny_npu_ops.h#L74-L102)与 [C 解码](../../../tools/tinynpu/v1/tn_model.c#L40-L59)采用下列位域，核大小按实际权重点数计。

| 参数 | 描述符位域 | 值 |
| --- | --- | --- |
| 纵向步长 `Sy` | D0[17:16] | 直接填 1 或 2 |
| 核宽、核高 | D11[19:16]、D11[23:20] | `Kw−1`、`Kh−1` |
| 横向步长 | D11[24] | `Sx−1` |
| 横向、纵向膨胀率 | D11[25]、D11[26] | `Dx−1`、`Dy−1` |
| 保留 | D11[31:27] | 必须为 0 |

`Sy,Sx,Dy,Dx` 分别取 1 或 2。按每个轴的核长 `k`、膨胀率 `d` 和步长 `s` 计算有效长度 `E=1+(k−1)×d`。前后补边分别取 0–7，且都小于 `E`。输出长度 `1+floor((in+before+after−E)/s)` 必须在 1–224。采样坐标是 `(oy×Sy+ky×Dy−top, ox×Sx+kx×Dx−left)`。越界样本按 `zx` 处理，权重按原核紧凑排列，无需为膨胀间隙存零。

- **DENSE3** 允许两轴各 1–16，要求 `Kh×Kw×Ci≤2044`。这个限制仅适用于显式窗口。固定 3×3 的宽通道路径保留。
- **DW** 允许两轴各 1–8，要求 `Ci=Co`，纵向有效长度超过 8 时还要求 `win≤114`。
- 两者输入、输出通道都须 4 对齐。RGB 专用 CONV3 和固定 DW5 保留原规则。窗口可与合法的通道视图组合，详见[配置示例](npu_config_zh.md#61-窗口补边)。

## 4. 按 C 模型复算结果

下面的 `sat8` 和 `sat32` 分别饱和到有符号 8 位和 32 位范围。`round` 表示取最近整数，正负半值都向远离零的方向取整。[`scale`](../../../tools/tinynpu/v1/tn_model.c#L253-L260) 用于 MAC、ADD、MUL 和 EW 的缩放路径，`m` 在 `0..0x7fffffff`，`sft` 在 `0..31`。

```text
scale(v, m, sft) = sat32(round(signed32(v) × m / 2^sft))
```

`signed32` 取低 32 位并按补码解释。因此点积加偏置后先按 32 位回绕，再做 64 位乘法。**除六条 MAC 指令和 ADD、LUT、MUL、SOFTMAX、EW 外，模型均要求 `zx=zy`**。尺度由软件维护，描述符只存零点和整数变换参数。

### MAC、裁剪与 SiLU

CONV3、PW、DW、FC、DENSE3、DW5 共用 [`mac`](../../../tools/tinynpu/v1/tn_model.c#L333-L408)。D4 指向零点为 0 的 INT8 权重，长度 `K×C4(Co)` 字节。每四个输出通道组成一组 OC4，存放顺序是 `[组][ky][kx][输入通道][组内通道]`，最右维连续。DW 和 DW5 每路只使用对应输入通道，省去输入通道这一维。

D5 指向 `C4(Co)` 条 [`tn_qparam`](../../../sdk/include/tiny_npu_ops.h#L116-L119)，每条按顺序存放 `int32_t bias`、`uint32_t mul`、`uint32_t shift`，共 12 字节。FC 的物理补位也要分配权重和有效量化记录。每个有效输出通道按以下顺序计算。

```text
acc = bias + Σ((x - zx) × weight)
v   = scale(acc, mul, shift) + zm
mid = sat8(v)
```

- 无融合时写 `mid`。这里使用 `zm`，模型允许它与 `zy` 不同。通常应设 `zm=zy`，让后续指令按正确零点读取。
- `TN_F_ADD` 将已饱和的 `mid` 作为左操作数，再按下节计算残差，先把加法结果饱和到 INT8。
- `TN_F_RELU6` 将残差结果或未加残差的 `mid` 限制到 `[clip_min, clip_max]`。独立 `TN_RELU6` 对输入字节直接应用这个区间。
- `TN_F_SILU` 使用前一步的 INT8 值，独立 `TN_SILU` 直接使用输入。二者都将整数 `q` 解释为 `q/16`，输出码等价于 `round(q / (1 + exp(-q/16)))`。模型用整数分段实现，[测试](../../../dv/tb_tn_model.c#L78-L85)遍历全部 256 个输入。FC 尾部补位始终写 `zy`，不参与激活。

### ADD 与 MUL

独立 ADD 取 `L=X`，要求 `zx=zm`。卷积融合 ADD 取 `L=mid`。两种情况均调用 [`scaled_sum`](../../../tools/tinynpu/v1/tn_model.c#L281-L286)，两路分别舍入，再用 64 位整数相加。

```text
ADD   y = sat8(scale(L - zm, D12, D13) + scale(rhs - zr, D14, D15) + zy)
MUL   y = sat8(scale((x - zx) × (rhs - zr), D12, D13) + zy)
```

`ADD`、`MUL`、`EW` 还可以把饱和结果交给 [`activate`](../../../tools/tinynpu/v1/tn_model.c#L275-L279)，按相同顺序裁剪和执行 SiLU。

MUL 的 D15 必须为 0。按扁平字节下标 `i` 读取 X 时，D14 决定 RHS 的取值方式。

| D14 | 模式 | RHS 取值 | `sizes.rhs` 字节数 |
| ---: | --- | --- | --- |
| 0 | `TN_ELEMENTWISE` | `rhs[i]` | `sizes.x` |
| 1 | `TN_CHANNEL` | `rhs[i % Ci]` | `Ci` |
| 2 | `TN_SCALAR` | `rhs[0]` | 4 |

### EW 运算与广播

`TN_EW` 同时描述运算和 RHS 布局。`[bh,bw,bc]` 分别取 D9 的第 3、4、5 位，逻辑尺寸为 1 的轴重复使用同一个值。`D9[31:6]` 必须为 0，步长为 1。每个像素的通道数据按 NHWC4 存放。下表和公式对应 [`elementwise`](../../../tools/tinynpu/v1/tn_model.c#L294-L312)。

| D9[2:0] | 模式 | 计算和字段约束 |
| ---: | --- | --- |
| 0 | `TN_EW_ADD` | 与独立 ADD 相同，要求 `zx=zm`，D12/D13 和 D14/D15 分别缩放左、右路 |
| 1 | `TN_EW_SUB` | 与 ADD 的缩放和零点要求相同。两路分别舍入和饱和至 INT32，再做左减右，加 `zy` 并饱和到 INT8 |
| 2 | `TN_EW_MUL` | 乘积按独立 MUL 规则使用 D12/D13 缩放。D14、D15 必须均为 0 |
| 3、4 | `TN_EW_MIN`、`TN_EW_MAX` | 比较有符号输入字节。要求 `zx=zr=zy`、尺度相同，D12–D15 依次为 1、0、0、0 |

```text
Hrhs = bh ? 1 : hin
Wrhs = bw ? 1 : win
Crhs = bc ? 4 : Ci
sizes.rhs = Hrhs × Wrhs × Crhs
rhs(h,w,c) = D2 + ((bh ? 0 : h) × Wrhs + (bw ? 0 : w)) × Crhs + (bc ? 0 : c)
```

上式的 `rhs(h,w,c)` 为字节地址。H/W 同时广播得到逐通道系数，C 单独广播得到逐像素掩码，H/W/C 同时广播得到标量。C 广播时只使用每个 RHS 像素的最低字节，DMA 按输出像素分块，每块最多 32 通道，读一个 RHS 字。例如 `32×32×32` 输入配逐像素掩码时，D9 为 `TN_EW_MUL | TN_EW_BCAST_C = 0x22`，RHS 占 4096 字节。

### 均值与双线性插值

[`mean(sum,n)`](../../../tools/tinynpu/v1/tn_model.c#L262-L265) 对 `sum/n` 做最近整数舍入。GAP 计算 `mean(Σ(x-zx), n) + zy`，AVGPOOL 计算 `mean(Σx, n)`，后者的 `n` 只统计窗口内的有效像素。[主机测试](../../../dv/tb_tn_model.c#L70-L77)给出了能区分两者的输入。某通道有两个值 `[0,1]`，`zx=zy=1`，GAP 得到 `round(-0.5)+1=0`，AVGPOOL 得到 `round(0.5)=1`。

BILINEAR2 使用非对称坐标。对每个输出轴坐标 `i`，取 `floor(i/2)` 和 `ceil(i/2)`，超过末端时夹到最后一个输入位置。两轴组合成四个采样点，重复点也计入。四个原始 INT8 值相加后调用一次 `mean(sum,4)`，中间不做水平或垂直舍入。

### LUT 与 Softmax

两者都要求 `D4=D5`。`tn_model_layout` 仅把表长计入 `sizes.weights`，`sizes.qparams=0`。

- **LUT** 以 `(uint8_t)x` 作下标，例如 `-1` 查第 255 号表项。D12 为 0 时所有通道共享 256 字节。D12 为 16 时要求 `Ci=Co=16` ，按 `[通道][256]` 排列，共 4096 字节。查得的 INT8 值直接写回。
- **Softmax** 读取 256 个小端 `uint32_t` Q20 指数值，共 1024 字节。软件通常按 `round(exp(-delta × 输入尺度 × beta) × 2^20)` 建表。只在有效通道内取最大值 `M`，计算 `e[c] = min(table[M-x[c]], 2^20)`，令 `sum = Σe[c]`。若 `sum>0`，写 `min(255, round(256×e[c]/sum)) - 128`，输出尺度为 `1/256`。总和为 0 时所有通道写 `-128`，尾部补位始终写 `-128`。

## 5. 执行顺序与错误定位

[`tn_model_step`](../../../tools/tinynpu/v1/tn_model.c#L587-L591) 直接接收主机描述符，索引为 0。[`tn_model_run`](../../../tools/tinynpu/v1/tn_model.c#L593-L608) 从镜像中逐条复制描述符，每条成功后调用可选的 `trace` 回调。两者都经 `execute` 先校验再运算。下表按检查顺序排列。

| 返回值 | `status` | 检查位置与常见原因 |
| --- | --- | --- |
| 1 `TN_MODEL_LIST` | `0x104` | 仅 `run` 检查指令表，基址、对齐、条数或末地址非法 |
| 2 `TN_MODEL_HEADER` | `0x204` | ABI、D0 保留位、操作码、步长或融合条件非法 |
| 3 `TN_MODEL_ADDRESS` | `0x304` | 必需的基址未按 4 字节对齐或在 SDRAM 之外 |
| 4 `TN_MODEL_EXEC` | `0x404` | 形状、槽首地址、跨度、补边、专用字段或量化记录非法 |
| 0 `TN_MODEL_OK` | `0x002` | 成功，整表完成时 `index=count-1` |

未设置视图标志时，`x=TN_A+1` 返回 3，`x=TN_A+4` 虽然对齐，却没有指向槽首，返回 4。若同时设置 D0 保留位，则优先返回 2。`tn_model_check` 和 `tn_model_layout` 不读 SDRAM，无法预检量化记录的内容。执行时 `mac` 按 OC4 检查每条记录，连 FC 补位的非法移位量也会触发错误 4。`index` 停在出错指令，已经写出的数据保留。

以上是 C 模型的检查规则。[ONNX 后端的 `validate_step`](../../../tools/tinynpu/v1/validation.py) 还会检查张量尺度、输出像素数等条件。例如，未融合 ADD 的 MAC 在编译时要求 `zm=zy`，直接调用 C 模型时允许二者不同。

[`TN_MODEL_INVALID=-1`、`TN_MODEL_TRACE_ERROR=-2`](../../../tools/tinynpu/v1/tn_model.h#L22-L25) 分别表示主机参数错误和回调中止。`read_words`、`write_words` 以 32 位字统计执行阶段的 DMA，排除描述符取指。周期数需从 RTL 或实板读取。

## 6. 可运行示例 · PW 融合残差

下面复现 [`dv/tb_tn_model.c` 的算术测试](../../../dv/tb_tn_model.c#L28-L43)。把 16 个原始字直接装入指令表，令 `tn_model_run` 从 `TN_LIST` 取指。D0 为 `TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_F_ADD | TN_PW`。X 和 RHS 各占一个字，四个零点均为 0。

```c
#include "tn_model.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    static uint8_t ram[TN_MODEL_BYTES];
    const tn_model model = {ram, sizeof ram};
    const uint32_t words[16] = {
        0x01010202, 0x30390000, 0x30610000, 0x304d0000,  // D0–D3
        0x30000000, 0x30000080, 0x00010001, 0x00040004,  // D4–D7
        0x00010001, 0, 0, 0,                            // D8–D11
        1, 1, 1, 1                                      // D12–D15
    };
    const int8_t x[4] = {1, -1, 3, -3};
    const tn_qparam q[4] = {{0,1,1}, {0,1,1}, {0,1,1}, {0,1,1}};
    for (int i = 0; i < 4; ++i) ram[5*i] = 1;  // 4×4 单位矩阵
    memcpy(ram + 128, q, sizeof q);
    memcpy(ram + (TN_A - TN_MODEL_BASE), x, sizeof x);
    memcpy(ram + (TN_C - TN_MODEL_BASE), x, sizeof x);
    memcpy(ram + (TN_LIST - TN_MODEL_BASE), words, sizeof words);

    tn_model_result r;
    int rc = tn_model_run(&model, TN_LIST, 1, &r, NULL, NULL);
    if (rc) return rc;
    const int8_t *y = (const int8_t *)ram + (TN_B - TN_MODEL_BASE);
    printf("%d %d %d %d\n", y[0], y[1], y[2], y[3]);
    printf("status=%u index=%u read=%u write=%u\n",
           r.status, r.index, r.read_words, r.write_words);
    return 0;
}
```

将代码保存为 `/tmp/tn_pw_add.c`，在仓库根目录的 Linux 或 WSL 终端运行。

```bash
cc -std=c11 -O2 -iquote sdk/include -iquote tools/tinynpu/v1 \
   /tmp/tn_pw_add.c tools/tinynpu/v1/tn_model.c -o /tmp/tn_pw_add
/tmp/tn_pw_add
# 2 -2 3 -3
# status=2 index=0 read=18 write=1
```

1. PW 的权重为单位矩阵，四条量化记录都将点积除以 2，舍入后 `mid=[1,-1,2,-2]`。
2. D12–D15 都为 1，左右分支各除以 2 并独立舍入，分别得到 `[1,-1,1,-1]` 和 `[1,-1,2,-2]`。相加得到 `[2,-2,3,-3]`。
3. 读取 X、权重、量化记录、RHS 分别用 1、4、12、1 个字，共 18 个字。写回 Y 用 1 个字。

在仓库根目录运行基础 C 测试及 RTL 差分。测试程序生成在 `work/tn_model_p7/reference_runner`，基础向量和逐条输出位于 `work/p1/tn_model_p7/`。扩展回归覆盖 EW、通道视图、显式窗口和融合组合，环境准备见[验证指南](npu_verification_zh.md)。

```bash
bash dv/run_tn_model.sh --rtl
bash dv/run_p6.sh
bash dv/run_p7.sh
```

## 7. Arm Ethos-U55 指令对照

**两套指令集不能 1∶1 对应，也不能互相执行对方的二进制。** TinyNPU 把一次张量运算的参数放在一条 64 字节描述符中。U55 先用 `NPU_SET_*` 设置可复用的状态，再用 `NPU_OP_*` 启动计算、发起 DMA 或同步。一个算子可以分多次启动，同一种启动命令也能通过配置实现不同算子。例如 `TN_CONV3`、`TN_PW`、`TN_DENSE3` 和 `TN_FC` 都能用 U55 的卷积命令实现。

### 7.1 U55 的计算命令

下表给出 [Arm Ethos-U55 TRM 第 4.6 节](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18?token=#page=81)中的四类计算启动命令。编码是 U55 的 `cmd0` 命令号，模式由参数指定。`cmd0` 占一个 32 位字，`cmd1` 还带一个 32 位数据字。命令条数、字数和计算启动次数要分别统计。

| U55 命令 | 命令号 | 下表简写和常用模式 |
| --- | --- | --- |
| `NPU_OP_CONV` | `0x002` | `CONV`，普通卷积、逐点卷积和全连接等 |
| `NPU_OP_DEPTHWISE` | `0x003` | `DEPTHWISE`，逐通道卷积 |
| `NPU_OP_POOL` | `0x005` | `POOL.MAX` 为 0，`POOL.AVG` 为 1，`POOL.REDUCE_SUM` 为 2 |
| `NPU_OP_ELEMENTWISE` | `0x006` | `ELEMENTWISE.MUL` 为 0，`ELEMENTWISE.ADD` 为 1，还可选择减法、移位等 |

例如 TinyNPU 的操作码 2 是 PW，U55 的 `0x002` 可以启动多种卷积。TinyNPU 的操作码 4 是 ADD，U55 的加法则用 `0x006` 配参数 1。即使操作码碰巧相等，字段布局、权重编码和量化记录也要按目标重新生成。

### 7.2 逐条对照

下表使用 [Vela 5.3.0](https://pypi.org/project/ethos-u-vela/5.3.0/) 编译 INT8 样例，目标为 `ethos-u55-32`、High End、Shared SRAM、Performance。前 21 行的 21 个样例有 17 个只需一次计算启动，另外 4 个分别是 PW、CONCAT、SiLU 和 Softmax。形状、量化参数和分块方式都会影响结果。样例名对应[命令流明细 CSV](../../../evaluation/npu/reports/npu_isa_u55_32.csv)，未在 U55 芯片上执行。

**启动 / 总命令** 的前一项只数四类计算启动，后一项还包括状态设置、DMA、等待和停止。例如 `add` 的 `1 / 61` 表示 1 次计算启动，整个命令流有 61 条命令。

| 编号 | TinyNPU | U55 计算路径 | 启动 / 总命令 | 样例与对应条件 |
| ---: | --- | --- | ---: | --- |
| 1 | `TN_CONV3` | `CONV` | 1 / 56 | `rgb3_s2`，RGB 输入，3×3，步长 2 |
| 2 | `TN_PW` | `CONV` × 2 | 2 / 72 | `pw`，1×1，16→32 通道，Vela 将输出拆成两组各 16 通道 |
| 3 | `TN_DW` | `DEPTHWISE` | 1 / 63 | `dw3`，3×3，通道倍率 1 |
| 4 | `TN_ADD` | `ELEMENTWISE.ADD` | 1 / 61 | `add`，同形输入，分支缩放和舍入须另行核对 |
| 5 | `TN_RELU6` | `POOL.AVG` 1×1 ＋ 裁剪 | 1 / 51 | `relu6`，单独执行时用 1×1 传递输入，输出上下限设为 0 和 96 |
| 6 | `TN_GAP` | `POOL.AVG` 16×16 | 1 / 51 | `gap` 用全窗口平均池化。同形状的 `MEAN` 编译路径见下文 |
| 7 | `TN_FC` | `CONV` | 1 / 56 | `fc`，256→10 的全连接复用卷积命令 |
| 8 | `TN_UP2` | 最近邻放大 ＋ `POOL.AVG` 1×1 | 1 / 51 | `nearest2`，通过 `NPU_SET_IFM_UPSCALE` 配置输入放大 |
| 9 | `TN_CONCAT` | `POOL.AVG` 1×1 × 2 | 2 / 55 | `concat`，两个输入分别写入输出的不同通道区间 |
| 10 | `TN_SLICE` | 输入地址偏移 ＋ `POOL.AVG` 1×1 | 1 / 51 | `slice`，从 16 通道中取 `[4,12)`，将结果写入独立输出 |
| 11 | `TN_MAX5` | `POOL.MAX` 5×5 | 1 / 51 | `max5`，步长 1，SAME 补边 |
| 12 | `TN_IM2COL3` | 人工构造的 `CONV` | 1 / 56 | `im2col`，用选择权重显式展开窗口，U55 无专用 IM2COL 命令 |
| 13 | `TN_SILU` | `POOL.AVG` 1×1 ＋ Sigmoid 查表 → `ELEMENTWISE.MUL` | 2 / 83 | `silu`，按 `x × sigmoid(x)` 构图，中间量化会改变部分输出 |
| 14 | `TN_DENSE3` | `CONV` | 1 / 56 | `dense3_c64`，普通 3×3，64→64 通道 |
| 15 | `TN_MAXPOOL` | `POOL.MAX` 3×3 | 1 / 51 | `max3_s2`，步长 2，VALID |
| 16 | `TN_AVGPOOL` | `POOL.AVG` 2×2 | 1 / 51 | `avg2_s2`，步长 2，VALID。带补边时还需核对有效样本数和舍入 |
| 17 | `TN_DW5` | `DEPTHWISE` | 1 / 63 | `dw5`，与 DW 共用同类命令，窗口改为 5×5 |
| 18 | `TN_LUT` | DMA 装表，`POOL.AVG` 1×1 ＋ LUT 激活 | 1 / 58 | `hard_swish`，验证共享表。`D12=16` 的逐通道表不能直接套用 |
| 19 | `TN_MUL` | `ELEMENTWISE.MUL` | 1 / 59 | `mul_channel`，第二输入为 1×1×16，按通道广播 |
| 20 | `TN_SOFTMAX` | `POOL.MAX` → 减法与查表 → 移位 → `POOL.REDUCE_SUM` → 定点归一化 | 27 / 339 | `softmax`，10 类，2 次池化类启动和 25 次逐元素启动 |
| 21 | `TN_BILINEAR2` | 最近邻放大 ＋ `POOL.AVG` 2×2 | 1 / 51 | `bilinear2`，非对称坐标，右、下各补 1。放大和池化在同一次启动中完成 |
| 22 | `TN_EW` | `ELEMENTWISE`，参数 1、2、0、3、4 | — | 依次对应 ADD、SUB、MUL、MIN、MAX。模式与广播位详见 [EW 运算与广播](#ew-运算与广播) |

第 22 行按功能映射，未计入前 21 组命令统计。TinyNPU 的三轴广播位可组合成八种 RHS 布局，标量来自内存。U55 的[计算模式](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18?token=#page=82)和[第二输入控制](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18?token=#page=86)另含移位、ABS、CLZ、操作数次序和立即数等选项。

下表另按[卷积窗口明细](../../../evaluation/npu/reports/npu_p6_windows.csv)比较 16×16×16 输入、16 输出通道的 48 组小图。P6 统计 ONNX 编译得到的描述符数量，U55 统计 Vela 生成的计算启动次数。

| 类型 | 测试范围 | P6 编译结果 | U55-32 编译结果 |
| --- | --- | --- | --- |
| 普通卷积 | 1×1、3×3、5×5、7×7、1×3、3×1，合计 28 组 | 28 组各 1 条 PW 或 DENSE3 | 28 组各 1 次 `CONV` |
| 逐通道卷积 | 3×3、5×5、7×7、3×1，合计 20 组 | 20 组各 1 条 DW 或 DW5 | 20 组各 1 次 `DEPTHWISE` |

这组测试包含 SAME、VALID、两轴步长不同和膨胀率 2。原编译路径直接接受 8 组，P6 接受全部 48 组，其中 41 组启用显式窗口。结论限于这些形状。P6 仍受内积长度、DW 行宽、通道对齐和槽容量约束。明细中的显式窗口 RTL 周期来自专用向量，Vela 周期为估算值。显式窗口与 LiteRT 参考输出的最大绝对差为 1 个量化单位。P7 对超出单条指令范围的窗口还可尝试[软件改写](../../../tools/tinynpu/v1/optimizations/window_rewrite.py)，另见[边界案例](../../../evaluation/npu/reports/npu_p7_boundaries.csv)。

### 7.3 融合、改写与数值差异

以下 [7×7 残差样例](../../../evaluation/npu/reports/npu_p6_fusion.csv)分别统计 P6 可表达的描述符数和 Vela 5.3.0 生成的命令。六张图都生成一个 NPU 分区，无 CPU 算子。一个分区内仍可能启动多次计算。

| 子图 | P6 描述符 | U55-32 计算路径 | 启动 / 总命令 |
| --- | ---: | --- | ---: |
| 普通卷积 | 1 | `CONV` | 1 / 56 |
| 普通卷积 + ADD | 1 | `CONV` → `ELEMENTWISE.ADD` | 2 / 83 |
| 普通卷积 + ADD + ReLU | 1 | `CONV` → `ELEMENTWISE.ADD` 带裁剪 | 2 / 84 |
| 逐通道卷积 | 1 | `DEPTHWISE` | 1 / 63 |
| 逐通道卷积 + ADD | 1 | `DEPTHWISE` → `ELEMENTWISE.ADD` | 2 / 92 |
| 逐通道卷积 + ADD + ReLU | 1 | `DEPTHWISE` → `ELEMENTWISE.ADD` 带裁剪 | 2 / 93 |

融合 ADD 要求同形残差和兼容的量化参数，不能与视图共用。上表只比较命令表达方式。[残差调度器](../../../tools/tinynpu/v1/optimizations/residual_fusion.py)会评估失去权重预取的开销，可能保留独立 ADD。核权重、激活范围、张量分块和片上缓存会影响实际开销，不能从启动次数直接推算性能。

- **融合标志会改变命令序列。** `TN_F_RELU6` 可用 U55 的[激活上下限](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18?token=#page=85)表示。P6 的五类卷积都能合入同形残差，并继续裁剪或执行 SiLU。原有 `pw_add` 样例在 U55 上生成两次 `CONV` 和一次 `ELEMENTWISE.ADD`。对其他形状需重新查看 Vela 输出。`TN_F_SILU` 要保留中间 Q4.4 饱和语义，应核对查表内容或拆分后的量化结果。
- **相同数学运算有多种写法。** 对同一个 16×16×16 输入，`gap` 用 `AVERAGE_POOL_2D` 生成一次 `POOL.AVG`，`gap_mean` 沿 H、W 运行 `MEAN` 则生成 `DEPTHWISE` 和 `ELEMENTWISE.MUL`。反过来，步长 2 的 1×1 卷积在 TinyNPU 上对通道对齐的输入输出可用一条 `DENSE3 + TN_F_WINDOW`。U55 的 `pw_s2` 直接给卷积配置步长，再按输出通道分两次启动。
- **显式展开窗口有额外成本。** `im2col` 用 5×6×4 输入，3×3 SAME 卷积生成 36 通道。每个输出通道只选一个 `[ky,kx,ic]`，权重实值为 1，其他权重和偏置为 0。输入输出零点均为 −5。此例的 LiteRT 参考输出与 `tn_model_step` 的 1080 字节一致。若展开结果仅供下一层卷积使用，可先判断能否直接使用原卷积，省去展开张量。
- **SiLU 有可复算的反例。** `silu` 的输入输出均为 Q4.4，`LOGISTIC` 中间张量的尺度为 `1/256`、零点为 −128，再与输入做 `MUL`。用 LiteRT 2.1.2 的 `BUILTIN_REF` 遍历全部 256 个 INT8 码，`−82、−46、46、82` 四个输入与 [C 模型 `silu`](../../../tools/tinynpu/v1/tn_model.c#L267-L273) 相差 1。例如输入码 46，TinyNPU 输出 44，分两步量化得到 43。该差异来自两个软件参考路径，不能据此推断 U55 芯片输出。

### 7.4 如何核对命令数

[明细 CSV](../../../evaluation/npu/reports/npu_isa_u55_32.csv) 的 `probes.py` 行来自[原有 20 组构图用例](../../../evaluation/npu/u55/probes.py)，输入和编译产物的 SHA-256 均与[归档](../../../evaluation/npu/reports/npu_u55_32_probes.csv)一致。`supplement` 行是补充构图，覆盖 `slice`、`max5`、`im2col`、`silu`、`gap_mean`、`avg_pad` 和 `pw_add`。其中 `avg_pad` 使用 3×3、步长 1、SAME 均值池化。`tiny_mapping` 表示对应的 TinyNPU 运算，`compute_sequence` 按实际顺序列出 U55 计算启动。

在安装了仓库 [U55 评估依赖](../../../evaluation/npu/u55/requirements.txt)的环境中，从仓库根目录复现 `softmax` 样例。可将样例名换成任一 `probes.py` 行的 `probe` 值。

```bash
out=$(mktemp -d)
PYTHONPATH=evaluation/npu/u55 python -B - "$out" softmax <<'PY'
from pathlib import Path
from probes import build, cases
import sys
case = next(c for c in cases() if c[0] == sys.argv[2])
Path(sys.argv[1], "probe.tflite").write_bytes(build(case))
PY
vela --config Arm/vela.ini --system-config Ethos_U55_High_End_Embedded \
     --memory-mode Shared_Sram --accelerator-config ethos-u55-32 \
     --optimise Performance --verbose-register-command-stream \
     --output-dir "$out" "$out/probe.tflite" > "$out/commands.txt"
grep -E ' - NPU_OP_(CONV|DEPTHWISE|POOL|ELEMENTWISE)[[:space:]]' "$out/commands.txt" | wc -l
# 27
```

统计时对照了 Vela 日志与编译产物中的 COP1 命令流。`command_count` 逐条计数，`stream_words` 按 32 位字计数。两者都只统计寄存器命令流，排除 COP1 外层头部。性能对比另见 [TinyNPU 与 U55-32 的同模型评估](npu_vs_u55_32_zh.md)。
