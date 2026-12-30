# P5 逐元素运算、广播与通道视图

[指令集与 C 模型](npu_isa_zh.md) · [P4 基线](npu_p4_dense_zh.md) · [43 组 RTL 性能对照](../evaluation/npu/reports/npu_p5_ew_compare.csv) · [实板对照](../evaluation/npu/reports/npu_p5_ew_board_pairs.csv) · [回归脚本](../dv/run_p5.sh)

**P5 保留 64 字节描述符和原 21 个操作码，新增一条二元指令和一个通道视图标志。** 主要收益来自省去显式拼接、切片和减法中间结果。对已经能高效执行的 ADD，减少 RHS 数据量几乎不改变计算周期。本页分别列出完整 SoC 的布局布线、带 BL4 SDRAM 控制器的 RTL 仿真和 Tang Nano 20K 实测。U55 部分仅比较指令能力。

## 1. 资源与时序

Tang Nano 20K，GW2AR-LV18QN88C8/I7，Gowin Education V1.9.11.03，沿用 54 MHz NPU 和 27 MHz CPU 约束。两边均保留 Ibex、32 KiB CPU SRAM、Flash XIP、32 路 MAC 和相同的 SDRAM 地址图。

| 布局布线报告项 | P4 | P5 | 变化 |
| --- | ---: | ---: | ---: |
| Logic | 19,536 | 19,250 | −286 |
| LUT | 15,137 | 14,850 | −287 |
| ALU | 3,919 | 3,926 | +7 |
| Register | 7,054 | 6,890 | −164 |
| CLS | 10,179 | 10,097 | −82 |
| BSRAM | 46 | 46 | 0 |
| SSRAM（RAM16） | 80 | 79 | −1 |
| DSP | 20 | 18.75 | −1.25 |
| NPU 域估算 Fmax | 54.203 MHz | 54.915 MHz | +0.712 MHz |
| 最小 setup / hold 裕量 | +0.070 / +0.288 ns | +0.309 / +0.256 ns | 均通过 |

资源约束以 Gowin 布局布线的整机 Logic、Register、CLS、BSRAM、SSRAM、DSP 总数分别核对。新增地址计算让 Logic 的 ALU 子项多用了 7 个，总 Logic 下降 1.46%。[构建脚本](../sdk/fpga-build.ps1)会在 P5 超过任一总量、引脚错误或时序未通过时报错。BSRAM 仍为 46/46。原有 `clk_27m_d` 通用时钟布线警告 `PR1014` 仍在。

本次正式构建的 `tangnano20k_p2_p5.fs` 的 SHA-256 为 `17eae0c958948a635cb9bae47d375ca1748bf957657f08af261a08dfa417d67a`。

单独查看综合阶段的 `u_npu` 层级，LUT 由 8,768 降到 8,510，ALU 保持 3,356，寄存器由 4,171 降到 4,007，BSRAM 保持 29 块。这组层级统计与布线后整机统计的阶段不同。

- [后处理](../rtl/npu/tn_post.sv)与 [MUL](../rtl/npu/tn_route.sv) 先前各有定点量化器。P5 将旧 MUL 和新 EW 都调度到向量路径，复用卷积后处理的量化器、舍入、饱和及写回。MAC 和向量按描述符串行，不增加并行度。
- [DMA](../rtl/npu/tn_mem_dma.sv)复用已有双缓冲，每半区容纳两个操作数各 8 个 OC4 字。广播靠指针回卷及字内复制完成。[读写计数器](../rtl/npu/apb_tiny_npu.sv)统计物理 DMA 接受的请求字数，不计取指。这里的读写字节不含 SDRAM 引脚突发时被屏蔽的无效数据。
- [调度器](../rtl/npu/tn_engine.sv)提前寄存块宽和路由完成信号。向量数据绕过 MAC 偏置加法器。[GAP](../rtl/npu/tn_gap.sv)用原除法寄存器暂存带符号的和，再取绝对值，每个通道增加一拍。实际周期还会受刷新和写队列排空影响。

## 2. `TN_EW` 和 U55 的对应关系

`cmd = TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_EW`，操作码为 22，禁止其他标志。X 和 Y 都是同形 INT8 NHWC4 张量，C 为 4 的倍数。D9 的低字节为 `top`，第 0–2 位选模式，第 3、4、5 位分别广播右操作数的 H、W、C，其余位必须为 0。量化字段和标志见 [SDK](../sdk/include/tiny_npu_ops.h)，参考计算见 [C 模型](../tools/tinynpu/tn_model.c#L262-L293)。

| 运算 | P5 模式 | U55 ELEMENTWISE 模式 | P5 数值规则 |
| --- | ---: | ---: | --- |
| ADD | 0 | 1 | `zx=zm`，左右用 D12/D13、D14/D15 独立缩放后相加 |
| SUB | 1 | 2 | 同 ADD，缩放后按左减右计算 |
| MUL | 2 | 0 | 两路去零点后相乘，再用 D12/D13 缩放。D14、D15 必须为 0 |
| MIN | 3 | 3 | 比较有符号字节。三者同一量化域，`zx=zr=zy`，D12–D15 为 1、0、0、0 |
| MAX | 4 | 4 | 同 MIN |

ADD 和 SUB 先独立舍入并饱和至 INT32，再用 34 位加减并加输出零点，最后饱和至 INT8。MUL 也在缩放后加输出零点并饱和。MIN、MAX 的量化尺度一致性由生成描述符的软件保证。

| 广播位 | RHS 逻辑形状 | 典型用法 |
| --- | --- | --- |
| 无 | H×W×C | 残差或逐元素运算 |
| H 或 W | 1×W×C 或 H×1×C | 每列或每行重复使用 |
| H、W | 1×1×C | 逐通道缩放 |
| C | H×W×1 | 每个空间位置一个掩码 |
| H、C 或 W、C | 1×W×1 或 H×1×1 | 每列或每行一个系数 |
| H、W、C | 1×1×1 | 标量 |

C 广播时，每个 RHS 像素按 NHWC4 占 4 字节，只使用低字节。每个输出像素按最多 32 个通道分块，每块读取一个 RHS 字。仅广播 H/W 时，地址会回卷，同一组系数仍可能被反复读取。`32×32×32` 的逐像素掩码只需 4 KiB RHS，预先展开需要 32 KiB。

```c
// 已填写 X、RHS、Y 的槽地址、H/W/C 和量化参数。每个像素一个门控系数。
op.cmd = TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_EW;
op.top = TN_EW_MUL | TN_EW_BCAST_C;
op.bottom = op.left = op.right = 0;
op.rhs_mul = op.rhs_shift = 0;
```

[Arm U55 TRM 计算模式](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18?token=#page=82)和[第二输入的广播控制](https://documentation-service.arm.com/static/6305faeffc87ea23a5e0aa18?token=#page=86)给出 U55 的编码。P5 对这里的五种二元运算各支持八种 RHS 形状，涵盖此前测试的六种形状。U55 还支持移位、ABS、CLZ 等模式，以及操作数顺序和立即数控制。P5 仍要求标量存放在内存。两套命令不能直接互换。

## 3. `TN_F_VIEW` 的通道寻址

置 D0 第 11 位。保持 `cin/cout` 为卷积实际处理的逻辑通道数，X、Y 的地址等于父槽首加起始通道的字节偏移。D12、D13 分别保存输入和输出父张量的通道数，D14、D15 为 0。下式以输出为例，单位为字节。

```text
Y(i,j,c) = d.y + (i × wout + j) × D13 + c
```

- PW、DW、DW5 均可同时读写视图。DENSE3 只允许输出视图，X 必须从槽首开始且 D12 等于 `cin`。可融合裁剪或 SiLU，禁止与残差融合同时使用。
- 父通道数为 4 的倍数，最大 1280。地址低 11 位是按 4 字节对齐的通道偏移。偏移加逻辑通道数不能越过父像素，整个父张量必须装入对应槽。输入和输出不能共享父槽。第二常量区启用时，软件仍须限制 C 槽为 128 KiB。
- `tn_model_layout` 和逐层跟踪按完整父张量计，跟踪包含未写通道。DMA 写入字节数只按逻辑通道计。构造多路拼接时，软件必须让父槽从第一路写入一直存活到最后一个消费者，保证各分支的通道区间及量化域相容。
- 两个各输出 16 通道的 DW 可同时指定 D13=32，分别写 `TN_B` 和 `TN_B+16`。后续算子读取整个 B 槽即可。要在 32 通道输入上取 `[4,20)` 做 DW，设置 `x=TN_B+4`、D12=32、`cin=16`。
- DW 复用 DMA 的跨距读。PW 输入有通道空隙时，每个像素单独发起一次连续读，可能损失原来四像素合并读取的收益。这个版本的行距由宽度乘父通道数得到，不支持任意行距、转置、负步距或跨槽布局。

## 4. P4 与 P5 的 RTL 仿真对照

[逐组 CSV](../evaluation/npu/reports/npu_p5_ew_compare.csv)的 `p4_cycles` 为旧程序在 P4 上的周期，`p5_legacy_cycles` 为原程序在 P5 上的周期，`p5_cycles` 为改写程序在 P5 上的周期。最后一列为省下的 DMA 读写字节。指令取指、计算和写队列排空都计入周期，排除模型装载和 CPU 前后处理。每项为一次确定性 RTL 回放，微小差值可能受刷新相位影响。

| 子图 | P4 周期 | P5 周期 | 周期变化 | 减少读写 |
| --- | ---: | ---: | ---: | ---: |
| 16×16×16，两路 DW 后拼接 | 60,297 | 27,174 | −54.93% | 16,384 B |
| 32×32×32，两路 DW 后拼接 | 469,093 | 204,359 | −56.44% | 131,072 B |
| 16×16，PW 16→32 后切 16 通道给 DW | 51,431 | 34,850 | −32.24% | 8,192 B |
| 32×32，PW 32→64 后切 32 通道给 DW | 433,612 | 302,742 | −30.18% | 65,536 B |
| 32×32×32，LUT + ADD 改为 SUB | 361,075 | 163,911 | −54.61% | 65,792 B |
| 32×32×32，逐像素单通道掩码 ADD | 163,911 | 163,904 | −0.004% | 28,672 B |
| 32×32×32，逐像素单通道掩码 MUL | 149,574 | 147,520 | −1.37% | 28,672 B |
| 32×32×32，沿 H 或 W 广播 ADD | 163,911 | 163,911 | 0 | 0 B |

P4 缺少对应广播时，基线事先将 RHS 展开，未计入展开时间。`_native` 行另列旧 MUL 自带的逐通道及标量实现。P5 在 32 通道的掩码 ADD 中减少 43.75% 输入读字节，但两路缩放和逐字写回仍限制吞吐。32×32×32 同形 MIN、MAX 各需 147,527 周期，P4 缺少直接指令，未给加速比。SUB 的 P4 对照使用 `b′=−1−b` 和 `zb′=−1−zb` 做符号反射，再按相同量化参数做 ADD。

### ped035 行人检测

| 程序 | 描述符 | RTL 周期 | 变化依据 |
| --- | ---: | ---: | --- |
| P4 原有程序 | 128 | 11,704,057 | [原始基线](../evaluation/npu/reports/npu_p4_dense_board.csv) |
| P4 融合 29 个 SiLU | 99 | 11,102,999 | 利用 P4 已有能力，较原始程序减少 5.14% |
| P5 执行相同的 99 条指令 | 99 | 11,102,999 | 核对相同程序 |
| P5 再用输出视图替代 4 个拼接 | 95 | 10,988,893 | 比融合后 P4 减少 **1.03%**，省 56,448 B |

[模型重排脚本](../dv/p5_ped.py)保留输入、权重和检测头地址，比较每个保留的逻辑输出，包含三个检测头共 20,580 B。选择原图第 79、94、108、122 条 CONCAT（从 0 起算）。其余路径包含池化、上采样或分支多消费者，不能按同一规则删除。相对原始 P4 的 6.11% 总降幅包含软件融合收益。

### 未改写的分类网络

使用 P4 的 `FudanPed00001` 输入包和相同的指令顺序。四网共 164 个张量、13,986,504 B 与 P4 逐字节一致，DMA 读写字数不变。P5 中 GAP 多一拍准备时间，普通路由完成信号多一级寄存器，原图有小幅回退。

| 模型 | P4 RTL 周期 | P5 RTL 周期 | 周期变化 |
| --- | ---: | ---: | ---: |
| VWW | 945,730 | 945,949 | +0.0232% |
| ResNet8 | 910,423 | 910,473 | +0.0055% |
| MobileNetV2 | 30,914,133 | 30,915,493 | +0.0044% |
| EfficientNet-Lite0 | 33,984,687 | 33,986,763 | +0.0061% |

## 5. Tang Nano 20K 实板测试

本次在同一块 GW2AR-18C 上交替临时加载 P4、P5 位流。NPU 计数器工作在 54 MHz，耗时用 `cycles / 54000` 换算为毫秒，排除 JTAG 配置、UART 上传下载、CPU 前后处理。每个子图和每张检测输入在各配置下测一次。小到几拍的差异可能来自 SDRAM 刷新。

**300 次执行全部通过，累计回读 3,347,924 B。** P5 跑了 103 组旧指令回归、127 组专项程序、12 次检测和 8 次分类，共 250 次。P4 另跑 42 组算子基线与 8 次检测。50 组对照中包含 42 组子图和每个检测输入的两种 P4 基线。串口记录中没有写入 CRC 重试，六个套件都返回 FreeRTOS 心跳。实板只读回仍有效的输出和指定的父张量，逐层跟踪及非法指令拒绝测试在仿真中完成。

[每次执行的计数与输出校验](../evaluation/npu/reports/npu_p5_ew_board.csv) · [P4/P5 同输入对照](../evaluation/npu/reports/npu_p5_ew_board_pairs.csv) · [串口原始记录](../evaluation/npu/reports/npu_p5_ew_board_uart.txt)

### 逐元素运算与通道视图

- 3×5×36 的 40 组用例覆盖 5 种运算和 8 种轴掩码。每组回读 540 B，合计 21,600 B，逐字节匹配独立整数参考。ADD、SUB 为 2,764–2,772 拍，MUL、MIN、MAX 为 2,494–2,508 拍。
- 3 个独立视图用例先把 C 槽的输出父张量填为 `0xa5`，再通过 `C+8` 写入通道。PW、跨块 PW 和步长 2 的 DW5 回读整个父张量共 15,240 B，目标通道正确，两侧保留通道均未改变。输入视图都从 `A+4` 开始。
- 下表的中间列在 P5 执行与 P4 逐字节相同的程序，可分辨硬件改动和指令改写各带来的收益。周期降幅以 P4 为基准，广播对照沿用预先展开的 RHS。

| 子图 | P4 | P5 跑旧程序 | P5 跑新程序 | 周期降幅 | 减少 DMA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16×16×16，两路 DW 拼接 | 60,306 | 60,310 | 27,184 | 54.92% | 16,384 B |
| 32×32×32，两路 DW 拼接 | 469,093 | 469,093 | 204,359 | 56.44% | 131,072 B |
| 16×16，PW 后切片给 DW | 51,427 | 51,429 | 34,854 | 32.23% | 8,192 B |
| 32×32，PW 后切片给 DW | 433,611 | 433,611 | 302,735 | 30.18% | 65,536 B |
| 32×32×32，LUT + ADD 改为 SUB | 361,072 | 361,072 | 163,911 | 54.60% | 65,792 B |
| 32×32×32，单通道掩码 ADD | 163,911 | 163,911 | 163,904 | 0.004% | 28,672 B |
| 32×32×32，单通道掩码 MUL | 149,574 | 147,527 | 147,520 | 1.37% | 28,672 B |

掩码 MUL 的 2,054 拍降幅中，P5 跑旧程序已经省下 2,047 拍。改用广播后再省 7 拍，和掩码 ADD 相同。两者的输入读取量均由 65,536 B 降至 36,864 B，减少 43.75%。32×32×32 同形 MIN、MAX 实测均为 147,527 拍。

同一条 `sub32_base` 在 P5 板上为 361,072 拍，固定顺序 RTL 回归为 363,259 拍。为核对这 0.60% 的差异，在同一次 BL4 仿真中穿插其他短程序，保持权重、输入和指令不变，重复执行 18 次，得到 361,072–363,260 拍，两种结果都可复现。全部输出相同，每次均读 24,640 字、写 16,384 字。执行起始时刻会影响周期，表中单次周期不代表最坏时延。

### ped035 检测实测

使用训练权重、一张固定合成图和三张公开照片（`FudanPed00001`、`FudanPed00006`、`PennPed00002`），按每种配置的四次实测取均值。每次回读三个检测头共 20,580 B，与[原始标量实现](../evaluation/npu/yolo/ped_ref.c)和 [C11 模型](../tools/tinynpu/tn_model.c)逐字节一致。这组测试检验图改写后的数值和性能，未测数据集精度。

| 位流 | 指令数 | 优化 | 平均周期 | NPU 耗时 |
| --- | ---: | --- | ---: | ---: |
| P4 | 128 | 原始 | 11,704,057 | 216.742 ms |
| P5 | 128 | 原始 | 11,704,063 | 216.742 ms |
| P4 | 99 | 融合 29 个 SiLU | 11,103,001.25 | 205.611 ms |
| P5 | 99 | 同一融合程序 | 11,102,999.25 | 205.611 ms |
| P5 | 95 | 再消除 4 个 CONCAT | 10,988,887.75 | 203.498 ms |

从 128 条 P4 到 95 条 P5，周期共减少 **6.11%**，每次推理省 297,920 B DMA。P4 已能融合 SiLU，这一步省 11.131 ms。相对 99 条的 P4，视图再省 **2.113 ms（1.03%）** 和 56,448 B。P5 直接执行原有检测图时，耗时几乎不变。

### 分类网络兼容性

四个模型沿用 [P4 测试包](../evaluation/npu/reports/npu_p4_dense_public_board.csv)和 `FudanPed00001`。P4 数据取此前两轮板测，P5 本次各跑两轮。所有输出字节和物理 DMA 字数都与 C 模型相同。表中保留两轮均值的半拍精度。

| 模型 | P4 平均周期 | P5 平均周期 | P5 耗时 | 周期变化 |
| --- | ---: | ---: | ---: | ---: |
| VWW | 945,730 | 945,948 | 17.518 ms | +0.0231% |
| ResNet8 | 910,410 | 910,479.5 | 16.861 ms | +0.0076% |
| MobileNetV2 | 30,914,139.5 | 30,915,494.5 | 572.509 ms | +0.0044% |
| EfficientNet-Lite0 | 33,984,691.5 | 33,986,762.5 | 629.384 ms | +0.0061% |

## 6. 使用和验证

本阶段通过 SDK 描述符、`TN_MODEL_P5`、RTL 和离线模型重排使用新指令。通用 ONNX 编译器没有自动生成 P5 指令，TNHY 混合计划仍沿用旧校验规则。旧硬件拒绝新操作码和视图标志。编译部署时需明确匹配目标位流。

在仓库根目录的 Linux 或 WSL 环境中运行下列命令。需要 C11、Python 3.10 以上、Icarus Verilog 和 Verilator。详细环境见[验证说明](npu_verification_zh.md)。

```bash
bash dv/run_p5.sh
diff -u evaluation/npu/reports/npu_p5_ew_compare.csv work/p5/compare.csv
```

- 先在 P4 运行 43 组对照，再在 P5 分别使用可变延迟存储器和 BL4 SDRAM 模型。103 组旧回归覆盖原 21 个操作码。
- [127 组测试程序](../dv/p5_vectors.py)的 141 个跟踪张量与独立整数参考逐字节比较，共 2,027,496 B。覆盖 5 种运算和 8 种轴掩码、跨 8 字边界的 36 通道、带偏移的 PW 跨块读取、DW5 下采样、两路拼接和切片。另测非法模式、未对齐或越界、同槽别名等描述符拒绝路径。
- 四个分类网络另按 [P4 复现步骤](npu_p4_dense_zh.md)准备 `work/p4/vision`，按下列步骤在独立目录回放，避免覆盖旧统计。

```bash
mkdir -p work/p5/vision
cp work/p4/vision/*.cmd work/p4/vision/*.cmd.params* work/p4/vision/*.cmd.rgbx work/p5/vision/
(
  export TN_P2=p5 TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
  export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1
  export TN_P1=full TN_PACKED=1 TN_DUMP_TENSORS=1 TN_DUMP_SDRAM=0 TN_HYBRID=0
  bash dv/run_npu.sh work/p5/vision/{vww,resnet8,mbv2,lite0}__FudanPed00001.cmd
)
for path in work/p5/vision/*.cmd.tensors; do
  cmp "$path" "work/p4/vision/${path##*/}"
done
```

### 实板复现

在 WSL 中先完成上述 `dv/run_p5.sh`，再用[板测脚本](../dv/p5_board.py)生成 P4 和 P5 的测试包。`--photos` 使用[公开模型脚本](../sdk/app/u55_models/tools/public_board.py)准备的 `work/ped/*.rgbx`。仅用合成输入复测时，准备和核对阶段均去掉 `--photos`。分类回归沿用 [P4 复现步骤](npu_p4_dense_zh.md)的 `work/p1/p4_first`，可同时省略该套件和末尾的 `--vision`。

```bash
python3 -B -m dv.p5_board --prepare --photos
```

在 PowerShell 中执行，串口按实际板卡替换。如已有对应位流，可给前两条构建命令增加 `-CheckOnly`。每次运行 [yolo-board.ps1](../sdk/yolo-board.ps1) 都会校验 JTAG 芯片 ID、临时配置 FPGA SRAM、加载测试固件并覆盖 SDRAM 测试区。Flash 保持不变。

```powershell
.\sdk\fpga-build.ps1 -P2 p4
.\sdk\fpga-build.ps1 -P2 p5
.\sdk\yolo-board.ps1 -P2 p5 -Port COM27 -Suite tn_model_p5
.\sdk\yolo-board.ps1 -P2 p5 -Port COM27 -Suite p4_first -Repeat 2
.\sdk\yolo-board.ps1 -P2 p4 -Port COM27 -Suite p5_ew_p4
.\sdk\yolo-board.ps1 -P2 p4 -Port COM27 -Suite p5_ped_p4
.\sdk\yolo-board.ps1 -P2 p5 -Port COM27 -Suite p5_ew_p5
.\sdk\yolo-board.ps1 -P2 p5 -Port COM27 -Suite p5_ped_p5
```

回到 WSL，核对位流和固件指纹、上下行 CRC、保存的原始字节、执行状态、54 MHz 频率、DMA 字数和 `cycles = fetch + exec + 指令数`。检测和分类还会用独立进程执行 C11 模型。结果保存在 `work/p5/board/{runs.csv,pairs.csv,uart.txt}`。独立板测的 SDRAM 刷新相位会影响周期数。

```bash
TN_P2=p5 python3 -B -m dv.tn_model_vectors --board
python3 -B -m dv.p5_board --photos --vision
```
