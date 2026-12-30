# TinyNPU C11 参考模型

[文档总览](npu_index_zh.md) · [TinyNPU v1 指令集](npu_isa_zh.md) · [描述符和定点约定](npu_config_zh.md) · [P6 卷积窗口与融合](npu_p6_windows_zh.md) · [验证指南](npu_verification_zh.md)

[tn_model.c](../tools/tinynpu/tn_model.c) 和 [tn_model.h](../tools/tinynpu/tn_model.h) 提供 TinyNPU v1 指令级功能模型。它直接使用 SDK 的 [tn_op_desc 和 tn_qparam](../sdk/include/tiny_npu_ops.h)。主机只需小端 C11 编译器和标准库。核心计算不使用浮点、文件、全局可变状态或动态内存，多个实例各自持有 SDRAM 镜像。

模型返回逐字节输出、STATUS、INDEX 和执行期间的 DMA 读写字数。APB 逐拍握手、缓存时序、SDRAM 刷新、时钟周期和性能由 RTL 或实板测量。TNHY 计划中的 CPU 算子仍使用 SDK 的 [混合执行器](../sdk/bsp/tiny_npu_hybrid.c)。

## 1. 在主机开发算子

下面的完整程序用一条描述符裁剪四个有符号通道。保存在仓库根目录的 `test.c` 后，在 WSL 或 Linux 运行下方命令。

```c
#include "tn_model.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    static uint8_t memory[TN_MODEL_BYTES];
    tn_model m = {memory, sizeof memory, TN_MODEL_FULL_PIPE};
    tn_model_result r;
    tn_op_desc d = {
        .cmd = TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_RELU6,
        .x = TN_A, .y = TN_B, .hin = 1, .win = 1, .cin = 4,
        .hout = 1, .wout = 1, .cout = 4, .clip_min = -3, .clip_max = 21
    };
    const int8_t input[4] = {-128, -1, 20, 127};
    memcpy(memory + (TN_A - TN_MODEL_BASE), input, sizeof input);
    int rc = tn_model_step(&m, &d, &r);
    if (rc) return 1;
    const int8_t *y = (const int8_t *)memory + (TN_B - TN_MODEL_BASE);
    printf("%d %d %d %d\n", y[0], y[1], y[2], y[3]);
    return 0;
}
```

```bash
cc -std=c11 -O2 -iquote sdk/include -iquote tools/tinynpu \
   test.c tools/tinynpu/tn_model.c -o /tmp/test_tn
/tmp/test_tn
# -3 -1 20 21
```

使用 `-iquote sdk/include` 仅搜索项目的引号头文件，保留主机标准库的尖括号头文件。描述符中填写 SoC 字节地址，主机地址换算为 `memory + (addr - TN_MODEL_BASE)`。每个实例由调用方分配 8 MiB，请放在堆或静态存储区。

| 接口 | 用法 |
| --- | --- |
| `tn_model_check(profile, &d)` | 不访问内存，按 RTL 优先级检查指令头、基址与几何约束 |
| `tn_model_layout(profile, &d, &sizes)` | 校验后给出 X、RHS、Y、权重和量化参数分别占用的字节数，含物理尾通道 |
| `tn_model_step(&m, &d, &r)` | 从主机结构体直接运行单算子，不需要先写入指令表 |
| `tn_model_run(&m, TN_LIST, count, &r, trace, user)` | 从镜像内连续读取 64 字节指令，按序运行。无需观察中间张量时末两项传 `NULL, NULL` |

把描述符数组 `ops` 复制到 `memory + (TN_LIST - TN_MODEL_BASE)` 后即可调用 `tn_model_run`。每条成功指令在下一条开始前调用一次 `trace(user, index, desc, output, bytes)`。回调中的描述符指针只在本次调用中有效，输出槽可能被后续指令覆盖。如需保存各层数据，请在回调中复制。

返回值 0 表示成功，1、2、3、4 分别对应指令表、指令头、地址和执行器错误。成功时 `status=2`，硬件错误时 `status=(error<<8)|4`，`index` 为最后执行或出错的零基序号。出错后不回滚已完成的写入，包括当前指令中已经完成的 OC4 输出组。负值表示主机参数错误或观察回调中止，不表示硬件状态。读写计数以 32 位字为单位，不含取指。

## 2. 配置和数值边界

默认测试使用 `TN_MODEL_FULL_PIPE`。[配置枚举](../tools/tinynpu/tn_model.h#L13-L20)按硬件能力排列。基础 16/32 路使用 `TN_MODEL_BASELINE`，YOLO 至 P1 使用对应枚举，P2 timing 使用 `TN_MODEL_P1_FULL`，dense 和 reuse 分别使用 `TN_MODEL_P2_DENSE`、`TN_MODEL_P2_REUSE`，P2 full、full_timed、full_pipe 使用 `TN_MODEL_FULL_PIPE`。只改变节拍的选项共用功能配置。

[P0 构建](npu_p0_zh.md)启用 `TN_P0_TILE` 时选择 `TN_MODEL_P0_TILE`。同一条描述符的分块、DMA 读字数和量化参数错误时已写出的范围可能随配置改变。运行 `TN_P2=p0 bash dv/run_tn_model.sh --rtl` 会自动匹配 C 与 RTL 的配置，并增加 8 组边界用例。

[P1 访存构建](npu_p1_memory_zh.md)沿用 `TN_MODEL_P0_TILE`。突发调度和双缓冲保留有效 DMA 字数及错误返回时的已写范围。运行 `TN_P2=p1 bash dv/run_tn_model.sh --rtl` 可对照全部 47 组用例。

[P2 窗口优化](npu_p2_window_zh.md)选择 `TN_MODEL_P2_WINDOW`，新增 `TN_BILINEAR2`，池化快速路径统计窗口覆盖区域的实际读取字数。`TN_P2=p2 bash dv/run_tn_model.sh --rtl` 核对该配置的 21 个操作码。

| 功能 | 覆盖内容 |
| --- | --- |
| 卷积与分类 | CONV3、PW、DW、DW5、DENSE3、FC。NHWC4 数据、OC4 权重、SAME_UPPER、每通道量化及融合裁剪、残差和 SiLU。P6 支持参数化窗口与顺序组合 |
| 逐点 | ADD、RELU6、SILU、LUT、MUL。共享或 16 通道查表，逐元素、逐通道和标量广播。P5 起可用 EW 的五种二元运算和 H/W/C 广播 |
| 池化与归约 | GAP、MAX5、MAXPOOL、AVGPOOL、SOFTMAX。局部池化排除补边，Softmax 只处理有效通道，Q20 表项限幅 |
| 数据重排与放大 | UP2、CONCAT、SLICE、IM2COL3 保留原始字节，IM2COL3 窗口越界用输入零点补齐。BILINEAR2 对四个采样值求和后一次舍入 |

加偏置后的结果按 32 位回绕，乘法使用 64 位中间值，半值远离零舍入并饱和到 INT32。残差两支分别舍入后用宽位相加。GAP 在去零点后求均值，AVGPOOL 直接对原始 INT8 求均值。FC 尾通道写 `zy`，Softmax 尾通道写 -128。所有物理量化记录都会检查，权重和量化记录可以分开放置。

[P3 五算子优化](npu_p3_stream_zh.md)使用 `TN_MODEL_P3_STREAM`。最近邻放大在输入行距不超过 2,047 字时只读取一遍输入，超过时按输出字数计读。其余四个优化算子的逻辑读写字数不变。`TN_P2=p3 bash dv/run_tn_model.sh --rtl` 可同时核对输出和 DMA 计数。

[P4 普通 3×3 卷积](npu_p4_dense_zh.md)使用 `TN_MODEL_P4_DENSE`。当 DENSE3 按空间分块且行距不超过 128 字时，模型按已经到达的输入行计数，跨分块保留行进度。遇到非法量化参数时仅计出错前已经装入的行。长行的请求合并和宽卷积的权重预取不改变 DMA 总字数。

[P5 逐元素运算、广播和通道视图](npu_p5_ew_zh.md)使用 `TN_MODEL_P5`。`tn_model_layout` 对视图返回父张量的完整大小，回调指针指向父张量槽首，未写通道保留原值。实际写入字节数按逻辑通道计算。使用 `bash dv/run_p5.sh` 核对 22 个操作码和通道视图。

[P6 卷积窗口与融合](npu_p6_windows_zh.md)使用 `TN_MODEL_P6`，枚举值为 16。操作码上限仍为 22。直接调用库时在 `tn_model.profile` 里选择此配置。编译 [reference_runner.c](../tools/tinynpu/reference_runner.c#L9-L24) 时用 `-DTN_P6`。P5 和更早的模型会按原规则拒绝新的窗口标志和多阶段融合。

| P6 检查或执行阶段 | C 模型行为 |
| --- | --- |
| [指令头](../tools/tinynpu/tn_model.c#L105-L121) | 仅 DW、DENSE3 可设置 `TN_F_WINDOW`。融合 ADD 与视图冲突，SiLU 零点不合法等均返回 2 |
| [窗口几何](../tools/tinynpu/tn_model.c#L136-L141) | 解码 D11，复用 SDK 的 [`tn_window_config`](../sdk/include/tiny_npu_ops.h#L74-L102) 复算核长、步长、膨胀率、补边和输出尺寸。D11 高半字编码或输出尺寸不匹配返回 4 |
| [参数长度](../tools/tinynpu/tn_model.c#L237-L261) | 显式窗口下，DENSE3 的 `K=Kh×Kw×Cin`，DW 的 `K=Kh×Kw`。权重字节数为 `K×Cout`，每通道量化记录仍为 12 字节。融合 ADD 的 RHS 字节数等于逻辑输出字节数 |
| [采样与 DMA](../tools/tinynpu/tn_model.c#L335-L402) | 显式 DENSE3 按实际有效采样点计读，固定 3×3 仍可走 P4 行缓存。显式 DW 每个 OC4 读入 `min(hin,(hout−1)×Sy+1+(Kh−1)×Dy−top)` 个完整输入行。末个窗口未用到的尾行不计入 |
| [MAC](../tools/tinynpu/tn_model.c#L403-L421) 与 [激活](../tools/tinynpu/tn_model.c#L291-L308) | 先以 `zm` 饱和到 INT8，若有残差再按两路独立缩放求和、加 `zy` 并饱和。之后可裁剪再做 SiLU。FC、ADD、MUL、EW 也能选裁剪和 SiLU，FC 补位绕过激活 |

用 [2×4 卷积示例](npu_config_zh.md#61-窗口补边)可同时检查矩形核、非对称补边、独立步长与膨胀率、残差、裁剪和 SiLU。此例 `zm=-7`，残差之后 `zy=0`，由软件保证加法输出和 SiLU 使用 Q4.4。

**跨度保护**　P2 窗口版本至 P6 根据输入像素数与通道组数校验两种放大的完整输出跨度。旧版 RTL 的 `tn_geometry.opix` 宽度是 16 位。UP2 输出超过 65,535 像素时，硬件的跨度预检可能低估真实长度。C 端始终使用完整长度，越槽时返回错误 4，避免损坏相邻槽。跨指令的张量存活期、第二常量区与 C 槽的复用，以及量化域一致性仍由调用方管理。

## 3. 复跑 C、RTL 和实板

在仓库根目录用 WSL 运行。第一条只需 C 编译器、Python 3 标准库和仓库中的测试数据。独立测试使用数学库生成 SiLU 期望值，核心库无需链接数学库。

```bash
bash dv/run_tn_model.sh
# 可选的地址与未定义行为检查
SANITIZE=1 bash dv/run_tn_model.sh
# 自动先跑 C，再以 Verilator 和流式 SDRAM 进行差分
bash dv/run_tn_model.sh --rtl
# 也可以改用带请求停顿和可变延迟的 DMA 测试台
TN_STREAM=0 bash dv/run_tn_model.sh --rtl
```

[主机测试](../dv/tb_tn_model.c) 使用手算结果验证舍入、饱和、错误优先级和部分写入，并遍历全部 256 个 SiLU 输入。[向量脚本](../dv/tn_model_vectors.py) 生成输入和描述符，调用 C 计算期望结果，输出到 `work/p1/tn_model/`。RTL 使用独立的 SDRAM 镜像。[仿真驱动](../dv/tb_npu.cpp) 逐条比对输出，同时检查整幅最终内存、状态、索引和 DMA 计数。旧版 [reference.c](../evaluation/npu/operators/reference.c) 继续服务于历史合成向量和独立的检测头交叉检查。

也可单独运行打包模型。参数顺序为 `CMD PARAMS PARAMS2 INPUT TRACE [RHS]`。未使用的参数区可用 `-` 代替。第一条指令需要独立右输入时传入 RHS。标准输出为最终 SDRAM 镜像，TRACE 为按执行顺序连续排列的 NHWC4 输出。设置 `TN_MODEL_STATS=1` 可在标准错误流读取状态、索引、读字数和写字数。

```bash
p=work/p1/tn_model/pw_add.cmd
TN_MODEL_STATS=1 work/tn_model/reference_runner "$p" "$p.params" - "$p.rgbx" \
    work/tn_model/pw_add.tensors "$p.rhs" >work/tn_model/pw_add.sdram
```

要单独复算 P6 的 `edge_dense_rect`，在已安装 NumPy 的环境中从仓库根目录执行下列命令。第一步编译主机程序并运行基础回归，第二步生成 [P6 专用输入](../dv/p6_vectors.py)。此例的 X、RHS、Y、权重、量化记录分别为 864、320、320、768、96 字节。成功时读取 881 字、写入 80 字。

```bash
TN_P2=p6 bash dv/run_tn_model.sh
python -B -m dv.p6_vectors
p=work/p6/vectors/edge_dense_rect.cmd
TN_MODEL_STATS=1 work/tn_model_p6/reference_runner "$p" "$p.params" - "$p.rgbx" \
    work/tn_model_p6/rect.tensors "$p.rhs" >work/tn_model_p6/rect.sdram
```

完整差分回归用 `bash dv/run_p6.sh`，包括双 DMA 测试环境、P5 兼容回放、P6 专用向量和 ONNX 窗口测试。依赖及模型准备见 [P6 复现说明](npu_p6_windows_zh.md)。

完成默认 `full_pipe` 的 `--rtl` 后，在 PowerShell 中构建位流并运行板测。根据实际端口调整 COM27。该流程临时重配置 FPGA 的 SRAM，覆盖 SDRAM 测试数据，不写 Flash。若需保留旧的同名板测运行，请先保存 `board-p2_full_pipe/`。

```powershell
.\sdk\fpga-build.ps1 -P2 full_pipe
.\sdk\yolo-board.ps1 -P2 full_pipe -Suite tn_model -Port COM27
wsl.exe -d Ubuntu2204 -- python3 -B -m dv.tn_model_vectors --board
```

最后一条命令复核板端原始数据、指令状态和计数，生成 `work/p1/tn_model/results.csv`。RTL 与硬件的起始刷新相位可能不同，周期数分别记录。

## 4. 验证记录与算子扩展

2026-12-29 的 P2 full_pipe 回归通过 34 组指令表，包含 20 个操作码、三类融合、双常量区、宽卷积复用与重载，以及 128 条指令的 `ped035` 图。C 与流式 SDRAM RTL 的 164 个输出张量共 3,180,540 字节全部一致。Tang Nano 20K 实板回读 26,116 字节，全部一致，34 组 DMA 读写字数均匹配。

`ped035` 采用仓库已有的训练参数及固定合成 RGBX 输入，验证数值一致性，不评估检测精度。RTL 比对每层，实板仅回读仍然有效的三个检测头，共 20,580 字节。Gowin 的建立、保持、引脚与 DSP 检查通过，保留 PR1014 警告，`clk_27m_d` 使用通用布线，需关注时钟偏斜。[逐例计数与周期](../evaluation/npu/reports/npu_c_model.csv) · [UART 原始记录及位流、固件指纹](../evaluation/npu/reports/npu_c_model_uart.txt)。

新增算子时，先定义 SDK 描述符字段，在 `tn_model_check`、`tn_model_layout` 和 `execute` 添加约束、长度和计算语义。给 `dv/tb_tn_model.c` 添加可手算的边界输入，再在 `dv/tn_model_vectors.py` 增加打包场景并更新操作码覆盖检查。通过 C 测试后修改对应 RTL，复跑 `--rtl`，最后更新位流并回读板上输出。
