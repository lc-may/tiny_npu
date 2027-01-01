"""Static batch-one INT8 transposed convolution using v2.0 instructions.

    stream, params = compile_transpose_conv(
        (8, 8, 3), weights_iohw, (1/16, -5), (1/8, 7), stride=2,
        weight_scales=1/32,
    )

Load the NHWC4 input at A and params at BASE. Read NHWC4 output at B.
Only the stride-two program also uses C and one 64 KiB scratch slot.
"""

from numbers import Integral, Real

import numpy as np

from ...v1.abi import B, C, CONCAT, DENSE3, DESC_FIELDS, SCRATCH, SCRATCH_BYTES, align4, npu_header
from ..isa import decode, encode
from .activations import _domain
from .algebra import Program, _descriptor, _shape, compile_batch_matmul


def compile_transpose_conv(
    shape,
    weights,
    input_domain,
    output_domain,
    *,
    stride=1,
    padding="SAME",
    weight_scales=1.0,
    bias=None,
    groups=1,
    dilation=1,
    output_padding=0,
):
    """Compile a 3x3 stride-one SAME or a 2x2 stride-two SAME/VALID kernel.

    shape is logical HWC. Supply a signed INT8 IOHW kernel (zero point 0),
    one or O positive scales, and optional O INT32 biases in accumulator
    units. The output has shape (H*stride,W*stride,O). Ignore input padding
    lanes. The output's padded lanes hold the output zero point.

    For 3x3, 9*align4(I) must fit the shared 1280-wide matrix packer.
    For 2x2, 4*W*align4(O) must fit 1280 channels and 2*H*W*align4(O)
    must fit 64 KiB. Both logical images must fit the main tensor slots.
    """
    h, w, inputs = _shape(shape)
    options = stride, groups, dilation, output_padding
    if any(not isinstance(i, Integral) or isinstance(i, bool) for i in options):
        raise ValueError("Expected scalar integer convolution options")
    stride = int(stride)
    if (groups, dilation, output_padding) != (1, 1, 0):
        raise ValueError("Only group 1, dilation 1 and zero output padding are supported")
    kernel = np.asarray(weights)
    if kernel.ndim != 4 or kernel.shape[0] != inputs:
        raise ValueError("Expected weights in [input,output,ky,kx] order")
    _, outputs, kh, kw = kernel.shape
    if (stride, kh, kw, padding) not in ((1, 3, 3, "SAME"), (2, 2, 2, "SAME"), (2, 2, 2, "VALID")):
        raise ValueError("Expected 3x3 stride-one SAME or 2x2 stride-two SAME/VALID")
    _shape((h * stride, w * stride, outputs))
    if kernel.dtype.kind not in "iu" or kernel.min() < -128 or kernel.max() > 127:
        raise ValueError("Expected signed INT8 kernel values")
    ci, co = align4(inputs), align4(outputs)
    if stride == 1 and 9 * ci > 1280:
        raise ValueError("3x3 kernel exceeds the matrix packing limit")
    if stride == 2 and (4 * w * co > 1280 or 2 * h * w * co > SCRATCH_BYTES):
        raise ValueError("Output rows exceed the channel or scratch limit")
    src, dst = _domain(input_domain), _domain(output_domain)
    scales = (weight_scales,) * outputs if isinstance(weight_scales, Real) else tuple(weight_scales)
    offsets = (0,) * outputs if bias is None else tuple(bias)
    if len(scales) != outputs or len(offsets) != outputs:
        raise ValueError("Expected one bias and weight scale per output channel")
    kernel = np.pad(kernel.astype(np.int8), ((0, ci - inputs), (0, co - outputs), (0, 0), (0, 0)))

    if stride == 1:
        # A scatter to (iy+ky-1,ix+kx-1) reads input (oy+1-ky,ox+1-kx).
        # DENSE3 uses cross-correlation, hence reverse both spatial axes.
        rhs = kernel[:, :outputs, ::-1, ::-1].transpose(2, 3, 0, 1).reshape(9 * ci, outputs)
        packed = compile_batch_matmul((1, 9 * ci), rhs, src, dst, weight_scales=scales, bias=offsets)
        d = list(DESC_FIELDS.unpack(decode(packed.stream)))
        d[0] = npu_header(DENSE3)
        d[6:12] = h, w, ci, co, h, w
        d[12:16] = 1, 1, 1, 1
        return Program(encode(DESC_FIELDS.pack(*d)), packed.params)

    # A 2x2 kernel at stride two partitions the output into disjoint pixels.
    # Both dx positions are consecutive OC groups in each dy pass.
    scales = (scales + (1.0,) * (co - outputs)) * 2
    offsets = (offsets + (0,) * (co - outputs)) * 2
    desc, params = bytearray(), bytearray()
    for dy, slot in enumerate((C, SCRATCH)):
        rhs = kernel[:, :, dy, :].transpose(0, 2, 1).reshape(ci, 2 * co)
        packed = compile_batch_matmul((h, w, ci), rhs, src, dst, weight_scales=scales, bias=offsets)
        d = list(DESC_FIELDS.unpack(decode(packed.stream)))
        d[3] = slot
        d[4] += len(params)
        d[5] += len(params)
        desc.extend(DESC_FIELDS.pack(*d))
        params.extend(packed.params)

    # Reinterpret each complete row as one pixel. Concatenating the even
    # and odd rows per input y yields contiguous [2H,2W,OC4] bytes.
    row = 2 * w * co
    desc.extend(_descriptor(CONCAT, (h, 1, row), 2 * row, (C, SCRATCH, B, 0, 0), (dst[1],) * 4))
    return Program(encode(desc), bytes(params))
