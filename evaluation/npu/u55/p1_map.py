"""Inventory against the installed Vela report. This counts names, never conformance."""
import re
from collections import Counter
from audit import DEST, save
from p1_unary import KINDS


def coverage():
    report=(DEST/'SUPPORTED_OPS.md').read_text()
    section=report.split('## Ethos-U55 and Ethos-U65 TFLite Summary Table')[1].split('## Ethos-U85')[0]
    operators=re.findall(r'^\| ([A-Z0-9_]+) \|',section,re.M)
    assert len(operators)==len(set(operators))==55
    mapping={}
    def add(names,status,path,limit):
        for k in names.split():
            assert k in operators and k not in mapping, k
            mapping[k]=dict(operator=k,evidence=status,path=path,scope=limit)
    for k in KINDS:
        restriction={'PRELU':'固定标量斜率 1/8','LEAKY_RELU':'斜率 1/8',
                     'LOG':'非负域，零点取 LiteRT 输出','RSQRT':'非负域，零点取 LiteRT 输出',
                     'GELU':'Approximate=false','QUANTIZE':'固定 INT8 至 INT8'}.get(k,'固定输入和输出量化参数')
        add(k,'单算子实测','LUT',restriction+'，穷举 256 个编码')
    for k,path,limit in [
        ('ADD','ADD / PW+ADD','同形状，独立定点缩放'),
        ('MUL','MUL','同形状、通道向量或标量，不支持任意多轴广播'),
        ('AVERAGE_POOL_2D MAX_POOL_2D','局部池化','核 1..5，步长 1 或 2，补边 0..2'),
        ('CONV_2D','RGB3 / PW / DENSE3','PW s2 由 DW 采样，DENSE3 输入通道至多 140'),
        ('DEPTHWISE_CONV_2D','DW / DW5','3×3 或 5×5，深度乘数与 dilation 均为 1'),
        ('FULLY_CONNECTED','FC','1×1，输入 4 对齐，支持输出尾通道'),
        ('CONCATENATION','CONCAT','两个同空间、同量化域的通道拼接'),
        ('RESIZE_NEAREST_NEIGHBOR','UP2','2 倍，输入输出同量化域'),
        ('RESIZE_BILINEAR','UP2 + AVGPOOL','2 倍，align_corners=false，half_pixel_centers=false')]:
        add(k,'单算子实测',path,limit)
    add('MEAN','图内验证','GAP + 可选重缩放','仅同时归约 H、W，可能出现二次舍入')
    add('SUM','图内验证','SUM × 面积倒数 → GAP','仅识别固定全局平均子图，无独立 SUM')
    add('RESHAPE','图内验证','编译期别名','静态 1×1×C 与向量，布局不变')
    add('PAD','图内验证','吸收进窗口','只吸收符合卷积窗口的空间零补边')
    add('SLICE','既有路径','SLICE','4 对齐连续通道段，本轮未做单项回归')
    add('SPLIT SPLIT_V STRIDED_SLICE','待验证','多条 SLICE','仅考虑通道连续、4 对齐、步长 1')
    add('EXPAND_DIMS SQUEEZE','待验证','编译期别名','须先验证布局和对齐')
    add('ELU','待验证','LUT','尚未对照该 INT8 参考内核')
    add('SOFTMAX ARG_MAX TRANSPOSE','主机侧','CPU','类别排序、概率转换或输入布局转换')
    for k in operators:
        if k not in mapping:
            add(k,'未实现','—','缺少独立映射或通用图转换')
    return [mapping[k] for k in operators]


if __name__=='__main__':
    rows=coverage()
    print(Counter(r['evidence'] for r in rows))
    save('npu_p1_u55_ops.csv',rows)
