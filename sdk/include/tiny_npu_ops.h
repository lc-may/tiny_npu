#pragma once
/* The optional -Npu SoC provides this APB device. Little endian. */
#define TN_BASE 0x40005000u
#define TN_LIST 0x30750000u
#define TN_A    0x30390000u
#define TN_B    0x304d0000u
#define TN_C    0x30610000u
/* P1 mul bitstream. With a second constant bank the allocator must
 * limit all tensors in C to 128 KiB for the entire command list. */
#define TN_PARAM2 (TN_C+0x20000u)
#include <stdint.h>
#include <stddef.h>

enum tn_opcode {
    TN_CONV3 = 1, TN_PW, TN_DW, TN_ADD, TN_RELU6, TN_GAP, TN_FC,
    /* -Yolo extension. SLICE uses lhs_mul as the first channel. */
    TN_UP2, TN_CONCAT, TN_SLICE, TN_MAX5, TN_IM2COL3, TN_SILU, TN_DENSE3,
    /* P1 local pool. D12 low bytes = Kw, Kh. Exclude all padded samples. */
    TN_MAXPOOL, TN_AVGPOOL, TN_DW5,
    TN_LUT,  /* weights == qparams, 256 bytes indexed by (uint8_t)x.
              * P1 full: lhs_mul=16 selects 16 channel-major tables for C=16. */
    TN_MUL,  /* lhs_mul / 2^lhs_shift, rhs_mul = tn_broadcast, rhs_shift = 0 */
    TN_SOFTMAX, /* P2 full. 1x1xC, output scale 1/256, zy=-128.
                * D4=D5: 256 uint32_t Q20 exp(-delta*scale*beta) entries. */
    TN_BILINEAR2, /* TN_WINDOW_FAST only. Asymmetric 2x, clamp edges, same INT8 domain.
                   * Step=1, no pads, D12..D15=0. Input row <= 2047 NHWC4 words. */
    TN_EW /* P5 binary INT8. D9 low byte (top) selects mode and RHS broadcast axes. */
};
enum tn_broadcast { TN_ELEMENTWISE, TN_CHANNEL, TN_SCALAR };
/* TN_EW ADD/SUB use ADD scales, MUL uses D12/D13 with D14/D15 zero.
 * MIN/MAX use a shared quantization domain and D12..D15 = 1,0,0,0.
 * Each broadcast dimension has logical size 1. C still occupies one
 * NHWC4 word per RHS pixel and only its low byte is used. */
enum tn_ew_mode { TN_EW_ADD, TN_EW_SUB, TN_EW_MUL, TN_EW_MIN, TN_EW_MAX };
enum {
    TN_EW_MODE_MASK = 7, TN_EW_BCAST_H = 1u << 3,
    TN_EW_BCAST_W = 1u << 4, TN_EW_BCAST_C = 1u << 5
};
#define TN_VIEW_OFFSET_MASK 0x7ffu
#define TN_YOLO_SCRATCH 0x30760000u
#define TN_YOLO_SLOT_BYTES 0x10000u
/* P6 applies optional ADD, then clip, then SiLU to the quantized INT8
 * result of CONV3/PW/DW/DW5/DENSE3. FC/ADD/MUL/EW allow clip and SiLU.
 * SiLU requires Q4.4 at its input and output, with zero point 0. */
enum {
    TN_F_RELU6 = 1u << 8, TN_F_ADD = 1u << 9,
    TN_F_SILU = 1u << 10,
    TN_F_VIEW = 1u << 11,  /* P5 PW/DW/DW5 or DENSE3 output, no residual. D12/D13 give
                              parent input/output channel counts, D14/D15 zero.
                              X and Y include a word-aligned byte offset. DENSE3 requires compact X. */
    TN_F_WINDOW = 1u << 12, /* P6 explicit kernel, stride, dilation and padding on DENSE3/DW. */
    TN_STEP_SHIFT = 16, TN_ABI_V1 = 1u << 24, TN_LIST_ALIGN = 64
};
typedef struct {
    uint32_t cmd, x, rhs, y, weights, qparams;
    uint16_t hin, win, cin, cout, hout, wout;
    /* D9: for 3x3 use 1/1, for DW5 or MAX5 use 2/2. SAME_UPPER
     * subtracts one leading sample on each even axis at stride 2.
     * Local pools take explicit pads 0..2, each less than kernel length.
     * TN_F_WINDOW takes pads 0..7, each less than the dilated kernel length. */
    uint8_t top, bottom, left, right;
    int8_t zx, zm, zr, zy;
    int8_t clip_min, clip_max;
    uint16_t reserved; /* TN_F_WINDOW: Kw-1 [3:0], Kh-1 [7:4], Sx-1 [8],
                          Dx-1 [9], Dy-1 [10]. Sy is in cmd[17:16]. */
    uint32_t lhs_mul, lhs_shift, rhs_mul, rhs_shift;
} tn_op_desc;

/* The low 11 address bits of a view select a channel in the parent slot. */
static inline uint32_t tn_tensor_base(const tn_op_desc *d, uint32_t address) {
    return (d->cmd & TN_F_VIEW) ? address & ~TN_VIEW_OFFSET_MASK : address;
}

/* Set cmd, hin/win/cin and the four pads first. Returns 0 on success
 * or -1 without modifying the descriptor for invalid window geometry.
 * Kernel taps are packed in row-major order without dilation holes. */
static inline int tn_window_config(tn_op_desc *d, unsigned kh, unsigned kw,
                                   unsigned sy, unsigned sx, unsigned dy, unsigned dx) {
    if (!d || !d->hin || d->hin > 224 || !d->win || d->win > 224 ||
        !d->cin || d->cin > 1280 || d->cin % 4 ||
        !kh || kh > 16 || !kw || kw > 16 ||
        !sy || sy > 2 || !sx || sx > 2 || !dy || dy > 2 || !dx || dx > 2)
        return -1;
    unsigned op = d->cmd & 255u;
    unsigned eh = (kh - 1) * dy + 1, ew = (kw - 1) * dx + 1;
    unsigned h = d->hin + d->top + d->bottom, w = d->win + d->left + d->right;
    if (op == TN_DENSE3) {
        if (kh * kw * d->cin > 2044) return -1;
    } else if (op == TN_DW) {
        if (kh > 8 || kw > 8 || (eh > 8 && d->win > 114)) return -1;
    } else return -1;
    if (d->top > 7 || d->bottom > 7 || d->left > 7 || d->right > 7 ||
        d->top >= eh || d->bottom >= eh || d->left >= ew || d->right >= ew ||
        h < eh || w < ew || (h - eh) / sy >= 224 || (w - ew) / sx >= 224)
        return -1;
    d->cmd = (d->cmd & ~(3u << TN_STEP_SHIFT)) | TN_F_WINDOW | (sy << TN_STEP_SHIFT);
    d->reserved = (uint16_t)((kw - 1) | ((kh - 1) << 4) | ((sx - 1) << 8) |
                             ((dx - 1) << 9) | ((dy - 1) << 10));
    d->hout = (uint16_t)(1 + (h - eh) / sy);
    d->wout = (uint16_t)(1 + (w - ew) / sx);
    return 0;
}

/* Call only for CONV3/DW/DENSE3/IM2COL3, after setting cmd and hin/win.
 * A legacy descriptor with four ones keeps its original window origin. */
static inline void tn_same_upper3(tn_op_desc *op) {
    const int s2 = ((op->cmd >> TN_STEP_SHIFT) & 3u) == 2;
    op->top = !s2 || (op->hin & 1u);
    op->left = !s2 || (op->win & 1u);
    op->bottom = op->right = 1;
}
static inline void tn_same_upper5(tn_op_desc *op) {
    tn_same_upper3(op);
    ++op->top; ++op->left; op->bottom = op->right = 2;
}
typedef struct {
    int32_t bias;
    uint32_t mul, shift;
} tn_qparam;

#if defined(__cplusplus)
#define TN_ABI_ASSERT static_assert
#else
#define TN_ABI_ASSERT _Static_assert
#endif
TN_ABI_ASSERT(sizeof(tn_op_desc)==64 && offsetof(tn_op_desc,lhs_mul)==48 &&
              offsetof(tn_op_desc,reserved)==46 &&
              offsetof(tn_op_desc,zx)==40 && offsetof(tn_op_desc,hin)==24,
              "descriptor must match the Tiny NPU v1 wire layout");
TN_ABI_ASSERT(sizeof(tn_qparam)==12, "quantization record must be 12 bytes");
#undef TN_ABI_ASSERT
