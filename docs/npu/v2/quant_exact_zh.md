# TinyNPU v2 量化、舍入与逐张量核验

[指令字段](isa_zh.md) · [编译入口](codegen_zh.md) · [C 模型](c_model_zh.md)

## 卷积和 FC

[tn_quant](../../../rtl/npu/v2/compute/tn_quant.sv) 实现五级缩放流水线，[tn_post](../../../rtl/npu/v2/compute/tn_post.sv) 选择乘数、零点、残差和激活。[v2 C 模型](../../../tools/tinynpu/v2/cmodel/tn2_model.c) 的 `product32`、`q31_product`、`post_scale` 与[共享整数模型](../../../tools/tinynpu/v1/tn_model.c) 的 `scale`、`scaled_sum` 可逐项对照。

D5 依输出通道顺序存放小端 `(int32 bias, uint32 mul, uint32 shift)`，每条 12 B。每四通道读取 12 字，尾组也须补齐。普通乘数范围 0～2³¹−1，shift 仅允许最低六位。PReLU 的符号扩展见 [D15 扩展](isa_zh.md#5-d15-扩展)。

1. 对每个输出通道累加 `Σ((x−zx) × w)`。填充取 zx，权重为有符号 INT8。加 bias 后按 INT32 补码回绕，乘 mul 得 64 位有符号乘积 p。
2. 令 s 为 shift[4:0]，R 表示舍入到最近整数，半值远离零。shift[5]=0 时计算 `R(p / 2^s)`。置位时先算 `h=floor((p+2^30)/2^31)`，再算 `R(h / 2^s)`。两种结果均饱和到 INT32。
3. 加 **zm** 并饱和到 INT8。若融合残差，用此码作左支。最后按需执行 D11 裁剪和 Q4.4 SiLU。融合 LUT 在量化、裁剪后按原始字节查表。

Q31 第一次舍入的半值向正无穷。例如累加值 −1、乘数 2³⁰，shift=32 时 h=0，结果为 0。相同比例的单舍入 shift=31 得 −1。两条路径不能直接互换。

## 残差与平均池化

ADD、EW ADD 和融合 F_ADD 使用 D12～D15。设 `S(v,m,s)=sat32(R(v×m / 2^s))`。左右支的移位各取低五位。

```text
L = S(lhs − zm, D12, D13[4:0])
RHS = S(rhs − zr, D14, D15[4:0])
sum = L + RHS
y = sat8((D15[5] ? R(sum / 65536) : sum) + zy)
```

D15[5] 选用 Q16 系数，两个 INT32 结果先在 34 位通路相加，合并后再舍入。EW SUB 使用宽位减法，不允许此标志。D15 作为扩展标记时按操作码解释。

[ADD16 编译器](../../../tools/tinynpu/v2/graph/add16.py)先将尺度存成 binary32，再用 binary64 计算比例。每组系数枚举全部 65,536 对有序 INT8 输入与参考公式比较。最近系数不符合时尝试固定单侧、求另一侧乘数区间，重新全量验证。若仍有差异则拒绝生成。例如零点均为 0、尺度 (0.15, 0.2, 0.1) 时，直接按双精度小数搜索可让 (57, −89) 得到 −93，LiteRT 为 −92。

普通 [GAP](../../../rtl/npu/v2/compute/tn_gap.sv) 计算 `R(Σ(x−zx)/N)+zy`，要求 zx=zy。局部 AVGPOOL 只对有效位置的原始码取平均。对于已确认同量化域的全局 `AVERAGE_POOL_2D`，可用 `raw_gap` 将本条 GAP 的局部零点设为 0，后继指令继续使用真实零点。例如 (0,1) 在零点 1 时普通 GAP 得 0，原码舍入得 1。跨量化域或 `MEAN` 需另行核对。

## 回归范围

[逐条报告](../../../evaluation/npu/v2/reports/v2_quant_exact.csv)使用 P7 融合顺序及原始权重、偏置，显式开启卷积 Q31、残差 Q16 和同域 GAP 原码舍入，保留 FC 与 Softmax 原算法。LiteRT 2.1.2 使用 `BUILTIN_REF`。下表的实板数据来自 **54 MHz 紧凑版历史位流 `c3192d48…`**，整网与边界项为各次执行的平均周期。

| 用例 | C 与物理参考一致 | 与 LiteRT 一致 | LiteRT 有效字节 | 实板周期 |
| --- | ---: | ---: | ---: | ---: |
| EfficientNet-Lite0 × 3 | 177/177 | 177/177 | 20,533,392 | 25,863,717 |
| ResNet8 × 3 | 42/42 | 36/36 | 258,300 | 703,579 |
| 12 组独立 ADD | 12/12 | 12/12 | 786,432 | [逐例](../../../evaluation/npu/v2/reports/v2_add16.csv) |
| 半值与 INT32 饱和 | 2/2 | 有理数参考 | — | 172 |

[NumPy 重放](../../../evaluation/npu/v2/design/rounding.py)覆盖 219 个整网物理输出，包括补齐通道。ResNet8 每张图多两次采样，故仅 213 项能与原图对照。融合项核对相加后的张量。Lite0 的 UINT8 边界与内部 INT8 相差 128 个码。[DV 和实板记录](../../../evaluation/npu/v2/reports/v2_exact.csv)区分逐层比对字节与板上最终读回字节。六份分类向量一致，结论限于这三张图片和两份模型。

## 主机复跑

从仓库根目录在 Linux 或 WSL 运行，需要 `cc`、[Python 依赖](../../../sdk/app/u55_models/tools/requirements.txt)、原始 TFLite 模型、`work/p7/models` 和 `work/p1/p7_{resnet8,lite0}` 的[归档数据](../v1/npu_verification_zh.md)。已生成的测试包可跳过相应生成命令。第一条 Python 自测无需模型归档。

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m tools.tinynpu.v2.graph.add16_selftest
python -B -m dv.npu.v2.q31 v2_exact --gap-raw --add16
python -B -m dv.npu.v2.q31 v2_add16 --all-pairs
python -B -m dv.npu.v2.q31 --verify-exact
```

[核验脚本](../../../dv/npu/v2/q31.py)在临时目录重建参考，检查计划和数据摘要，再由 `tn2_model_run` 逐次复制输出，防止地址复用覆盖中间结果。成功后更新 `v2_quant_exact.csv`。此命令只复跑主机核验。
