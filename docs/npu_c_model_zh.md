# TinyNPU C11 参考模型

[文档总览](npu_index_zh.md) · [TinyNPU v1 指令集](npu_isa_zh.md) · [描述符和定点约定](npu_config_zh.md) · [RTL 设计](npu_design_zh.md) · [验证指南](npu_verification_zh.md)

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
    tn_model m = {memory, sizeof memory, TN_MODEL_P6};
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

## 2. 硬件对应关系与数值边界

当前 RTL 和 P7 编译的指令表都使用 [`TN_MODEL_P6`](../tools/tinynpu/tn_model.h)。主机侧运行 [`reference_runner.c`](../tools/tinynpu/reference_runner.c) 即可复算。直接调用库时请像上例一样显式初始化 `tn_model.profile`，零初始化会选到历史模型。旧枚举仅用于复算历史版本的功能和 DMA 数据。

| 功能 | C 模型检查或执行方式 |
| --- | --- |
| [指令头和地址](../tools/tinynpu/tn_model.c#L87-L124) | 操作码 1–22。仅 DW、DENSE3 支持 `TN_F_WINDOW`。视图与残差冲突、SiLU 零点非法等返回 2，基址未按字对齐或越出 SDRAM 返回 3 |
| [几何检查](../tools/tinynpu/tn_model.c#L126-L235) | 用 SDK 的 `tn_window_config` 复算显式窗口。核长、步长、膨胀率、补边、输出尺寸、父槽跨度或专用字段不合规返回 4 |
| [参数长度](../tools/tinynpu/tn_model.c#L237-L261) | 显式 DENSE3 的 `K=Kh×Kw×Cin`，显式 DW 的 `K=Kh×Kw`。权重字节数为 `K×C4(Cout)`，每物理输出通道另有 12 字节量化记录。融合 ADD 的 RHS 与输出同形 |
| [卷积与 FC](../tools/tinynpu/tn_model.c#L349-L426) | 按实际输出组访问顺序检查量化记录，保留出错前写回的内容。固定 3×3 可复用行缓存。显式窗口按真实采样位置取数，越界等效补 `zx` |
| [逐点与广播](../tools/tinynpu/tn_model.c#L291-L328) | ADD、MUL、EW 共用缩放与激活语义。EW 逐轴广播 RHS，支持加、减、乘、最小和最大。独立 MUL 的广播在 D14，EW 的广播在 D9 |
| [池化与插值](../tools/tinynpu/tn_model.c#L443-L490) | 局部池化排除越界点，AVGPOOL 对原始 INT8 值求均值，GAP 在去零点后求均值。BILINEAR2 先对四个采样值求和再舍入一次 |
| [路由与查表](../tools/tinynpu/tn_model.c#L492-L593) | UP2、CONCAT、SLICE、IM2COL3 复制量化字节，IM2COL3 越界填 `zx`。LUT 按原始字节查表。Softmax 只处理有效通道，Q20 表项限幅到 `2^20` |

[`scale`](../tools/tinynpu/tn_model.c#L267-L276) 先按 32 位补码取值，使用 64 位中间乘积，半值远离零舍入并饱和到 INT32。软件应保证点积加偏置不会溢出。MAC 的缩放结果加 `zm` 并饱和到 INT8。融合残差时，两路独立缩放和舍入后以宽位相加，再加 `zy` 并饱和。之后可裁剪，再做 SiLU。FC 尾通道写 `zy`，Softmax 尾通道写 −128。用 [2×4 卷积示例](npu_config_zh.md#61-窗口补边)可同时核对矩形核、非对称补边、独立步长、膨胀率和全部三个后处理阶段。

### 检查物理跨度与 DMA 流量

`tn_model_layout` 返回需要分配的字节数，`read_words` 和 `write_words` 返回执行期间的 DMA 字数。两者的差异对检查 P7 生成的程序尤其重要。

- **通道视图**的 X、Y 长度覆盖整个父张量，起点由 `tn_tensor_base` 去掉地址低 11 位取得。`trace` 指向父输出槽首，未写通道保留原值。实际 DMA 只写逻辑输出通道，此时跟踪文件长度可大于 `4 × write_words`。
- **EW 广播**按压缩后的 RHS 形状分配。若广播 C，RHS 每输出像素每 32 通道读 1 字，不足 32 也读 1 字。仅广播 H/W 时，RHS 的读取次数仍等于输出字数。独立 MUL 始终按输出字数的两倍计读。
- **卷积与重采样**按 RTL 路径计读。显式 DENSE3 只计有效 tap。显式 DW 每个 OC4 读 `min(hin,(hout−1)×Sy+1+(Kh−1)×Dy−top)` 个完整输入行。固定 DENSE3 的短行缓存在分块间保留已装入的行。UP2 输入行距不超过 2047 字时只读一遍输入，更长时按输出字数计读。两种 2 倍放大都检查完整输出跨度。
- **单通道输入打包**发生在编译器和调用方。`manifest.json` 的 `input.layout.format` 为 `mono2x2` 时要先按[布局说明](../tools/tinynpu/p7_input.py)打包，或直接使用编译器输出的 `sample_*.cmd.rgbx`。C 模型读取的是描述符规定的物理输入。

跨指令的张量存活期、第二常量区与 C 槽的复用以及量化尺度兼容性仍由调用方管理。完整约束见[配置手册](npu_config_zh.md)。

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

[主机测试](../dv/tb_tn_model.c) 使用手算结果验证舍入、饱和、EW 广播、错误优先级和部分写入，并遍历全部 256 个 SiLU 输入。[向量脚本](../dv/tn_model_vectors.py) 生成输入和描述符，调用 C 计算期望结果，输出到 `work/p1/tn_model_p6/`。RTL 使用独立的 SDRAM 镜像。[仿真驱动](../dv/tb_npu.cpp) 逐条比对输出，同时检查整幅最终内存、状态、索引和 DMA 计数。基础打包向量覆盖操作码 1–21，操作码 22 和通道视图的批量回放由 [EW 专项](../dv/p5_vectors.py) 补充。`ped035` 的三个检测头还与独立的[标量参考](../evaluation/npu/yolo/ped_ref.c)交叉检查。

也可单独运行打包模型。参数顺序为 `CMD PARAMS PARAMS2 INPUT TRACE [RHS]`。未使用的参数区可用 `-` 代替。第一条指令需要独立右输入时传入 RHS。标准输出为最终 SDRAM 镜像，TRACE 为按执行顺序连续排列的 NHWC4 输出，视图保留整个父张量。设置 `TN_MODEL_STATS=1` 可在标准错误流读取状态、索引、读字数和写字数。

```bash
p=work/p1/tn_model_p6/pw_add.cmd
TN_MODEL_STATS=1 work/tn_model_p6/reference_runner "$p" "$p.params" - "$p.rgbx" \
    work/tn_model_p6/pw_add.tensors "$p.rhs" >work/tn_model_p6/pw_add.sdram
```

跑过上述 C 测试后，可在已安装 NumPy 的环境中生成[窗口专用输入](../dv/p6_vectors.py)，再单独复算 `edge_dense_rect`。此例的 X、RHS、Y、权重、量化记录分别为 864、320、320、768、96 字节。成功时读取 881 字、写入 80 字。

```bash
python3 -B -m dv.p6_vectors
p=work/p6/vectors/edge_dense_rect.cmd
TN_MODEL_STATS=1 work/tn_model_p6/reference_runner "$p" "$p.params" - "$p.rgbx" \
    work/tn_model_p6/rect.tensors "$p.rhs" >work/tn_model_p6/rect.sdram
```

扩展回归用 `bash dv/run_p6.sh` 检查双 DMA 环境、通道视图、参数化卷积与激活组合，`bash dv/run_p7.sh` 检查软件改写、广播和融合决策。所需的 ONNX 和 NumPy 环境见[验证指南](npu_verification_zh.md)。

完成 `bash dv/run_tn_model.sh --rtl` 后，在仓库根目录的 PowerShell 中构建位流并运行同组基础板测。根据实际端口调整 COM27。该流程临时重配置 FPGA 的 SRAM，覆盖 SDRAM 测试数据，不写 Flash。若需保留旧的同名测试结果，请先保存 `work/p1/tn_model_p6/board-npu/`。

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\yolo-board.ps1 -Npu -Suite tn_model_p6 -Port COM27
wsl.exe -d Ubuntu2204 -- python3 -B -m dv.tn_model_vectors --board
```

最后一条命令校验板端回读、状态和 DMA 计数，生成 `work/p1/tn_model_p6/results.csv`。`ped035` 在 RTL 逐层对照，板端只回读仍有效的三个检测头。RTL 与硬件的刷新相位可能不同，周期数分别记录。完整的历史板测数据见[评估报告目录](../evaluation/npu/reports/README.md)。

## 4. 新增算子时的检查顺序

先定义 SDK 描述符字段，在 `tn_model_check`、`tn_model_layout` 和 `execute` 添加约束、长度和计算语义。给 `dv/tb_tn_model.c` 添加可手算的边界输入，再在 `dv/tn_model_vectors.py` 增加打包场景并更新操作码覆盖检查。通过 C 测试后修改对应 RTL，复跑 `--rtl`，最后更新位流并回读板上输出。
