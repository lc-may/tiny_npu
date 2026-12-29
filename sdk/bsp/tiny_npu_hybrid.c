#include "tiny_npu_hybrid.h"

/* All addressing in the wire format is in SDRAM byte addresses. CPU kernels
 * use NHWC4 even when the logical permutation is expressed in NCHW axes. */
#define SDRAM_END (TN_HYBRID_SDRAM_BASE + TN_HYBRID_SDRAM_SIZE)
#define SLOT_BYTES (TN_B - TN_A)
#define PLAN_BYTES (TN_YOLO_SCRATCH - TN_LIST)
#define RECORD_BYTES 64u

static uint16_t read16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read32(const uint8_t *p) {
    return (uint32_t)read16(p) | ((uint32_t)read16(p + 2) << 16);
}

static int8_t signed_byte(uint8_t value) {
    return (int8_t)(value < 128u ? (int)value : (int)value - 256);
}

static const uint8_t *plan_data(const uint8_t *sdram) {
    return sdram + (TN_LIST - TN_HYBRID_SDRAM_BASE);
}

static tn_hybrid_header load_header(const uint8_t *plan) {
    tn_hybrid_header h = {0};
    h.magic = read32(plan);
    h.version = read32(plan + 4);
    h.stage_count = read32(plan + 8);
    h.npu_count = read32(plan + 12);
    h.desc_offset = read32(plan + 16);
    h.total_bytes = read32(plan + 20);
    h.flags = read32(plan + 24);
    for (unsigned i = 0; i < 9; i++) h.reserved[i] = read32(plan + 28 + 4u * i);
    return h;
}

static tn_op_desc load_record(const uint8_t *p) {
    tn_op_desc d = {0};
    d.cmd = read32(p);
    d.x = read32(p + 4);
    d.rhs = read32(p + 8);
    d.y = read32(p + 12);
    d.weights = read32(p + 16);
    d.qparams = read32(p + 20);
    d.hin = read16(p + 24);
    d.win = read16(p + 26);
    d.cin = read16(p + 28);
    d.cout = read16(p + 30);
    d.hout = read16(p + 32);
    d.wout = read16(p + 34);
    d.top = p[36];
    d.bottom = p[37];
    d.left = p[38];
    d.right = p[39];
    d.zx = signed_byte(p[40]);
    d.zm = signed_byte(p[41]);
    d.zr = signed_byte(p[42]);
    d.zy = signed_byte(p[43]);
    d.clip_min = signed_byte(p[44]);
    d.clip_max = signed_byte(p[45]);
    d.reserved = read16(p + 46);
    d.lhs_mul = read32(p + 48);
    d.lhs_shift = read32(p + 52);
    d.rhs_mul = read32(p + 56);
    d.rhs_shift = read32(p + 60);
    return d;
}

static uint32_t aligned_channels(uint32_t c) { return (c + 3u) & ~3u; }

static uint64_t tensor_bytes(uint32_t h, uint32_t w, uint32_t c) {
    return (uint64_t)h * w * aligned_channels(c);
}

static uint32_t slot_capacity(uint32_t address, uint32_t flags) {
    if (address == TN_A || address == TN_B) return SLOT_BYTES;
    if (address == TN_C) return (flags & TN_HYBRID_F_PARAMS2) ? TN_PARAM2 - TN_C : SLOT_BYTES;
    if (address >= TN_YOLO_SCRATCH && address < SDRAM_END &&
        (address - TN_YOLO_SCRATCH) % TN_YOLO_SLOT_BYTES == 0)
        return TN_YOLO_SLOT_BYTES;
    return 0;
}

static int tensor_fits(uint32_t address, uint64_t bytes, uint32_t flags) {
    return bytes && bytes <= slot_capacity(address, flags);
}

static int shape_and_slots(const tn_op_desc *d, uint32_t flags) {
    return d->x != d->y &&
           tensor_fits(d->x, tensor_bytes(d->hin, d->win, d->cin), flags) &&
           tensor_fits(d->y, tensor_bytes(d->hout, d->wout, d->cout), flags);
}

static int no_padding(const tn_op_desc *d) {
    return !(d->top || d->bottom || d->left || d->right);
}

static int same_shape(const tn_op_desc *d) {
    return d->hin == d->hout && d->win == d->wout && d->cin == d->cout;
}

static int multiplier_valid(uint32_t mul, uint32_t shift) {
    return mul <= INT32_MAX && shift <= 31u;
}

static unsigned permutation_axis(uint32_t packed, unsigned position) {
    return (packed >> (8u * position)) & 255u;
}

static int valid_permutation(const tn_op_desc *d) {
    if (permutation_axis(d->lhs_mul, 0) != 0) return 0;
    unsigned seen = 1;
    const unsigned in[4] = {1, d->cin, d->hin, d->win};
    const unsigned out[4] = {1, d->cout, d->hout, d->wout};
    for (unsigned i = 1; i < 4; i++) {
        unsigned axis = permutation_axis(d->lhs_mul, i);
        if (!axis || axis > 3 || (seen & (1u << axis)) || out[i] != in[axis]) return 0;
        seen |= 1u << axis;
    }
    return 1;
}

static int pool_shape(uint32_t input, uint32_t output, uint32_t before,
                      uint32_t after, uint32_t kernel, uint32_t stride) {
    uint32_t span = input + before + after;
    return kernel && stride && before < kernel && after < kernel && span >= kernel &&
           output == (span - kernel) / stride + 1u;
}

static int im2col_shape(uint32_t input, uint32_t output, uint32_t before,
                        uint32_t after, uint32_t kernel, uint32_t stride) {
    uint32_t span = input + before + after;
    return kernel && stride && span >= kernel && output == (span-kernel)/stride+1u;
}

static int valid_cpu(const tn_op_desc *d, uint32_t flags) {
    if (d->weights || d->qparams || d->reserved || !shape_and_slots(d, flags)) return 0;
    if (d->cmd != TN_HYBRID_SUB && (d->rhs || d->zx != d->zy)) return 0;
    switch (d->cmd) {
    case TN_HYBRID_RESIZE_LINEAR:
    case TN_HYBRID_RESIZE_NEAREST:
        return d->cin == d->cout && no_padding(d) &&
               d->lhs_mul <= TN_HYBRID_PYTORCH_HALF_PIXEL &&
               (d->cmd == TN_HYBRID_RESIZE_LINEAR ? d->lhs_shift == 0 :
                d->lhs_shift <= TN_HYBRID_ROUND_PREFER_CEIL) && !d->rhs_mul && !d->rhs_shift;
    case TN_HYBRID_PAD_CONSTANT:
        return d->cin == d->cout && d->hout == (uint32_t)d->hin + d->top + d->bottom &&
               d->wout == (uint32_t)d->win + d->left + d->right &&
               !(d->lhs_mul || d->lhs_shift || d->rhs_mul || d->rhs_shift);
    case TN_HYBRID_SUB:
        return same_shape(d) && no_padding(d) && d->rhs != d->y &&
               tensor_fits(d->rhs, tensor_bytes(d->hin, d->win, d->cin), flags) &&
               multiplier_valid(d->lhs_mul, d->lhs_shift) &&
               multiplier_valid(d->rhs_mul, d->rhs_shift);
    case TN_HYBRID_TRANSPOSE:
        return no_padding(d) && valid_permutation(d) &&
               !(d->lhs_shift || d->rhs_mul || d->rhs_shift);
    case TN_HYBRID_MAXPOOL:
    case TN_HYBRID_AVGPOOL:
        return d->cin == d->cout && !(d->lhs_mul >> 16) && !(d->lhs_shift >> 16) &&
               pool_shape(d->hin, d->hout, d->top, d->bottom, d->lhs_mul >> 8, d->lhs_shift >> 8) &&
               pool_shape(d->win, d->wout, d->left, d->right, d->lhs_mul & 255u, d->lhs_shift & 255u) &&
               !d->rhs_mul && (d->cmd == TN_HYBRID_AVGPOOL ? d->rhs_shift <= 1u : !d->rhs_shift);
    case TN_HYBRID_IM2COL: {
        uint32_t kh = d->lhs_mul >> 8, kw = d->lhs_mul & 255u;
        return !(d->lhs_mul >> 16) && !(d->lhs_shift >> 16) &&
               im2col_shape(d->hin, d->hout, d->top, d->bottom, kh, d->lhs_shift >> 8) &&
               im2col_shape(d->win, d->wout, d->left, d->right, kw, d->lhs_shift & 255u) &&
               (uint64_t)kh * kw * d->cin == d->cout && !d->rhs_mul && !d->rhs_shift;
    }
    default:
        return 0;
    }
}

static int in_region(uint32_t address, uint64_t bytes, uint32_t begin, uint32_t end) {
    return !(address & 3u) && address >= begin && bytes && (uint64_t)address + bytes <= end;
}

static int valid_params(const tn_op_desc *d, uint32_t flags) {
    uint32_t op = d->cmd & 255u;
    uint32_t k;
    switch (op) {
    case TN_CONV3: k = 27; break;
    case TN_PW: case TN_FC: k = d->cin; break;
    case TN_DW: k = 9; break;
    case TN_DENSE3: k = 9u * d->cin; break;
    case TN_DW5: k = 25; break;
    case TN_LUT:
        return d->qparams == d->weights &&
               (d->lhs_mul == 0 || (d->lhs_mul == 16 && d->cin == 16 && d->cout == 16)) &&
               in_region(d->weights, d->lhs_mul == 16 ? 4096u : 256u,
                         TN_HYBRID_SDRAM_BASE, TN_A);
    case TN_SOFTMAX:
        return d->qparams == d->weights &&
               in_region(d->weights, 1024, TN_HYBRID_SDRAM_BASE, TN_A);
    default:
        return !d->weights && !d->qparams;
    }
    uint64_t wsize = (uint64_t)k * aligned_channels(d->cout);
    uint64_t qsize = 12u * aligned_channels(d->cout);
    if ((uint64_t)d->weights + wsize > d->qparams &&
        (uint64_t)d->qparams + qsize > d->weights) return 0;
    if (in_region(d->weights, wsize, TN_HYBRID_SDRAM_BASE, TN_A) &&
        in_region(d->qparams, qsize, TN_HYBRID_SDRAM_BASE, TN_A)) return 1;
    return (flags & TN_HYBRID_F_PARAMS2) &&
           in_region(d->weights, wsize, TN_PARAM2, TN_LIST) &&
           in_region(d->qparams, qsize, TN_PARAM2, TN_LIST);
}

/* The NPU itself validates every operation's geometry, flags and parameters;
 * here ensure that no stage accesses the hybrid list, constant banks, or an
 * invalid slot even when an actual output pixel count exceeds 16 bits. */
static int valid_npu(const tn_op_desc *d, uint32_t flags) {
    uint32_t op = d->cmd & 255u;
    uint32_t step = (d->cmd >> TN_STEP_SHIFT) & 3u;
    if ((d->cmd >> 24) != 1 || (d->cmd & 0x00fcf800u) ||
        op < TN_CONV3 || op > TN_BILINEAR2 || (step != 1 && step != 2) ||
        d->hin > 224u || d->win > 224u || d->cin > 1280u || d->cout > 1280u ||
        (uint32_t)d->hout * d->wout > 65535u ||
        d->reserved || !shape_and_slots(d, flags) || !valid_params(d, flags)) return 0;
    if (op == TN_CONV3 ? d->cin != 3u : (op != TN_SOFTMAX && (d->cin & 3u))) return 0;
    if (op != TN_FC && op != TN_SOFTMAX && (d->cout & 3u)) return 0;
    uint64_t rhs_bytes = 0;
    if (op == TN_ADD || (d->cmd & TN_F_ADD)) {
        rhs_bytes = tensor_bytes(d->hout, d->wout, d->cout);
    } else if (op == TN_CONCAT) {
        if (d->cout <= d->cin) return 0;
        rhs_bytes = tensor_bytes(d->hin, d->win, d->cout - d->cin);
    } else if (op == TN_MUL) {
        if (d->rhs_mul > TN_SCALAR) return 0;
        rhs_bytes = d->rhs_mul == TN_ELEMENTWISE ? tensor_bytes(d->hin, d->win, d->cin) :
                    d->rhs_mul == TN_CHANNEL ? aligned_channels(d->cin) : 4u;
    }
    if (rhs_bytes) return d->rhs != d->y && tensor_fits(d->rhs, rhs_bytes, flags);
    return !d->rhs;
}

static int valid_header(const tn_hybrid_header *h) {
    if (h->magic != TN_HYBRID_MAGIC || h->version != TN_HYBRID_VERSION ||
        !h->stage_count || h->stage_count >= PLAN_BYTES / RECORD_BYTES ||
        h->npu_count > PLAN_BYTES / RECORD_BYTES - 1u - h->stage_count ||
        h->desc_offset != RECORD_BYTES * (1u + h->stage_count) ||
        h->total_bytes != h->desc_offset + RECORD_BYTES * h->npu_count ||
        (h->flags & ~TN_HYBRID_F_PARAMS2)) return 0;
    for (unsigned i = 0; i < 9; i++) if (h->reserved[i]) return 0;
    return 1;
}

int tn_hybrid_validate(const uint8_t *sdram) {
    if (!sdram) return TN_INVALID;
    const uint8_t *plan = plan_data(sdram);
    tn_hybrid_header h = load_header(plan);
    if (!valid_header(&h)) return h.magic == TN_HYBRID_MAGIC && h.version != TN_HYBRID_VERSION ? TN_VERSION : TN_INVALID;
    uint32_t next = 0;
    for (uint32_t i = 0; i < h.stage_count; i++) {
        const uint8_t *record = plan + RECORD_BYTES * (i + 1u);
        tn_op_desc d = load_record(record);
        if (d.cmd == TN_HYBRID_NPU) {
            if (d.x != next || !d.rhs || d.rhs > h.npu_count - next) return TN_INVALID;
            for (unsigned j = 12; j < RECORD_BYTES; j++) if (record[j]) return TN_INVALID;
            next += d.rhs;
        } else if (!valid_cpu(&d, h.flags)) return TN_INVALID;
    }
    if (next != h.npu_count) return TN_INVALID;
    for (uint32_t i = 0; i < h.npu_count; i++) {
        tn_op_desc d = load_record(plan + h.desc_offset + RECORD_BYTES * i);
        if (!valid_npu(&d, h.flags)) return TN_INVALID;
    }
    return TN_OK;
}

static int8_t *tensor(uint8_t *sdram, uint32_t address) {
    return (int8_t *)(sdram + (address - TN_HYBRID_SDRAM_BASE));
}

static uint32_t pixel_offset(uint32_t row, uint32_t col, uint32_t width, uint32_t channels) {
    return (row * width + col) * channels;
}

static int8_t clamp_byte(int64_t value) {
    if (value < -128) return -128;
    if (value > 127) return 127;
    return (int8_t)value;
}

static int64_t div_nearest(int64_t value, uint64_t divisor) {
    uint64_t magnitude = (uint64_t)(value < 0 ? -value : value);
    uint64_t rounded = magnitude + divisor / 2u;
    /* Ordinary image and pooling sizes fit a native RV32 division. Reserve
     * the 64-bit division for the large but valid uint16_t geometry cases. */
    int64_t result = rounded <= UINT32_MAX && divisor <= UINT32_MAX ?
                     (int64_t)((uint32_t)rounded / (uint32_t)divisor) :
                     (int64_t)(rounded / divisor);
    return value < 0 ? -result : result;
}

static int32_t scale(int value, uint32_t mul, uint32_t shift) {
    int64_t product = (int64_t)value * mul;
    uint64_t magnitude = (uint64_t)(product < 0 ? -product : product);
    if (shift) magnitude = (magnitude + ((uint64_t)1u << (shift - 1u))) >> shift;
    int64_t result = product < 0 ? -(int64_t)magnitude : (int64_t)magnitude;
    if (result < INT32_MIN) return INT32_MIN;
    if (result > INT32_MAX) return INT32_MAX;
    return (int32_t)result;
}

typedef struct { uint32_t index, remainder, denominator; } coordinate;

/* Exact rational source coordinates: clamp to the first/last input sample
 * before interpolation. Both dimensions may be uint16_t, so the numerator
 * and the bilinear denominator need 64-bit arithmetic. */
static coordinate source_coordinate(uint32_t out_index, uint32_t input,
                                    uint32_t output, uint32_t mode) {
    int64_t numerator;
    uint32_t denominator;
    if (mode == TN_HYBRID_ALIGN_CORNERS) {
        numerator = output > 1u ? (int64_t)out_index * (input - 1u) : 0;
        denominator = output > 1u ? output - 1u : 1u;
    } else if (mode == TN_HYBRID_ASYMMETRIC) {
        numerator = (int64_t)out_index * input;
        denominator = output;
    } else {
        numerator = mode == TN_HYBRID_PYTORCH_HALF_PIXEL && output == 1u ? 0 :
                    (int64_t)(2u * out_index + 1u) * input - output;
        denominator = 2u * output;
    }
    coordinate coord = {0, 0, denominator};
    if (numerator <= 0) return coord;
    if ((uint64_t)numerator >= (uint64_t)(input - 1u) * denominator) {
        coord.index = input - 1u;
        return coord;
    }
    if ((uint64_t)numerator <= UINT32_MAX) {
        coord.index = (uint32_t)numerator / denominator;
        coord.remainder = (uint32_t)numerator % denominator;
    } else {
        coord.index = (uint32_t)((uint64_t)numerator / denominator);
        coord.remainder = (uint32_t)((uint64_t)numerator % denominator);
    }
    return coord;
}

static unsigned nearest_index(coordinate c, uint32_t mode) {
    if (mode == TN_HYBRID_CEIL) return c.index + (c.remainder != 0);
    if (mode == TN_HYBRID_ROUND_PREFER_FLOOR) return c.index + (2u * c.remainder > c.denominator);
    if (mode == TN_HYBRID_ROUND_PREFER_CEIL) return c.index + (2u * c.remainder >= c.denominator);
    return c.index;
}

static void fill_tail(int8_t *pixel, uint32_t channels, uint32_t pitch, int8_t zero) {
    for (uint32_t c = channels; c < pitch; c++) pixel[c] = zero;
}

static void resize(uint8_t *sdram, const tn_op_desc *d) {
    const int8_t *input = tensor(sdram, d->x);
    int8_t *output = tensor(sdram, d->y);
    uint32_t pitch = aligned_channels(d->cin);
    for (uint32_t y = 0; y < d->hout; y++) {
        coordinate cy = source_coordinate(y, d->hin, d->hout, d->lhs_mul);
        for (uint32_t x = 0; x < d->wout; x++) {
            coordinate cx = source_coordinate(x, d->win, d->wout, d->lhs_mul);
            int8_t *dst = output + pixel_offset(y, x, d->wout, pitch);
            if (d->cmd == TN_HYBRID_RESIZE_NEAREST || (!cy.remainder && !cx.remainder)) {
                unsigned row = d->cmd == TN_HYBRID_RESIZE_NEAREST ? nearest_index(cy, d->lhs_shift) : cy.index;
                unsigned col = d->cmd == TN_HYBRID_RESIZE_NEAREST ? nearest_index(cx, d->lhs_shift) : cx.index;
                const int8_t *src = input + pixel_offset(row, col, d->win, pitch);
                for (uint32_t c = 0; c < d->cin; c++) dst[c] = src[c];
            } else {
                unsigned y1 = cy.index + (cy.remainder != 0);
                unsigned x1 = cx.index + (cx.remainder != 0);
                const int8_t *top_left = input + pixel_offset(cy.index, cx.index, d->win, pitch);
                const int8_t *top_right = input + pixel_offset(cy.index, x1, d->win, pitch);
                const int8_t *bottom_left = input + pixel_offset(y1, cx.index, d->win, pitch);
                const int8_t *bottom_right = input + pixel_offset(y1, x1, d->win, pitch);
                uint64_t denominator = (uint64_t)cx.denominator * cy.denominator;
                for (unsigned channel = 0; channel < d->cin; channel++) {
                    int32_t upper = (top_left[channel] - d->zx) * (int32_t)(cx.denominator - cx.remainder) +
                                    (top_right[channel] - d->zx) * (int32_t)cx.remainder;
                    int32_t lower = (bottom_left[channel] - d->zx) * (int32_t)(cx.denominator - cx.remainder) +
                                    (bottom_right[channel] - d->zx) * (int32_t)cx.remainder;
                    int64_t numerator = (int64_t)upper * (cy.denominator - cy.remainder) +
                                        (int64_t)lower * cy.remainder;
                    dst[channel] = clamp_byte(div_nearest(numerator, denominator) + d->zy);
                }
            }
            fill_tail(dst, d->cout, pitch, d->zy);
        }
    }
}

static void pad(uint8_t *sdram, const tn_op_desc *d) {
    const int8_t *input = tensor(sdram, d->x);
    int8_t *output = tensor(sdram, d->y);
    uint32_t pitch = aligned_channels(d->cin);
    for (uint32_t y = 0; y < d->hout; y++) {
        for (uint32_t x = 0; x < d->wout; x++) {
            int8_t *dst = output + pixel_offset(y, x, d->wout, pitch);
            if (y < d->top || y >= (uint32_t)d->top + d->hin ||
                x < d->left || x >= (uint32_t)d->left + d->win) {
                for (unsigned c = 0; c < d->cout; c++) dst[c] = d->clip_min;
            } else {
                const int8_t *src = input + pixel_offset(y - d->top, x - d->left, d->win, pitch);
                for (unsigned c = 0; c < d->cout; c++) dst[c] = src[c];
            }
            fill_tail(dst, d->cout, pitch, d->zy);
        }
    }
}

static void sub(uint8_t *sdram, const tn_op_desc *d) {
    const int8_t *lhs = tensor(sdram, d->x);
    const int8_t *rhs = tensor(sdram, d->rhs);
    int8_t *output = tensor(sdram, d->y);
    uint32_t pitch = aligned_channels(d->cin);
    uint32_t pixels = (uint32_t)d->hin * d->win;
    for (uint32_t p = 0; p < pixels; p++) {
        uint32_t offset = p * pitch;
        for (unsigned c = 0; c < d->cin; c++) {
            uint32_t i = offset + c;
            int32_t a = scale(lhs[i] - d->zx, d->lhs_mul, d->lhs_shift);
            int32_t b = scale(rhs[i] - d->zr, d->rhs_mul, d->rhs_shift);
            output[i] = clamp_byte((int64_t)a - b + d->zy);
        }
        fill_tail(output + offset, d->cout, pitch, d->zy);
    }
}

static void transpose(uint8_t *sdram, const tn_op_desc *d) {
    const int8_t *input = tensor(sdram, d->x);
    int8_t *output = tensor(sdram, d->y);
    uint32_t xi = aligned_channels(d->cin), yo = aligned_channels(d->cout);
    unsigned axis_c = permutation_axis(d->lhs_mul, 1);
    unsigned axis_h = permutation_axis(d->lhs_mul, 2);
    unsigned axis_w = permutation_axis(d->lhs_mul, 3);
    for (uint32_t y = 0; y < d->hout; y++) {
        for (uint32_t x = 0; x < d->wout; x++) {
            int8_t *dst = output + pixel_offset(y, x, d->wout, yo);
            unsigned source[4] = {0};
            source[axis_h] = y;
            source[axis_w] = x;
            for (unsigned c = 0; c < d->cout; c++) {
                source[axis_c] = c;
                dst[c] = input[pixel_offset(source[2], source[3], d->win, xi) + source[1]];
            }
            fill_tail(dst, d->cout, yo, d->zy);
        }
    }
}

static void pool(uint8_t *sdram, const tn_op_desc *d) {
    const int8_t *input = tensor(sdram, d->x);
    int8_t *output = tensor(sdram, d->y);
    uint32_t pitch = aligned_channels(d->cin);
    int kh = (int)(d->lhs_mul >> 8), kw = (int)(d->lhs_mul & 255u);
    int sh = (int)(d->lhs_shift >> 8), sw = (int)(d->lhs_shift & 255u);
    for (uint32_t y = 0; y < d->hout; y++) {
        int row = (int)y * sh - d->top;
        int first_row = row < 0 ? 0 : row;
        int end_row = row + kh > d->hin ? d->hin : row + kh;
        for (uint32_t x = 0; x < d->wout; x++) {
            int col = (int)x * sw - d->left;
            int first_col = col < 0 ? 0 : col;
            int end_col = col + kw > d->win ? d->win : col + kw;
            unsigned valid = (unsigned)((end_row - first_row) * (end_col - first_col));
            /* pool_shape guarantees a nonempty intersection for every window. */
            int8_t *dst = output + pixel_offset(y, x, d->wout, pitch);
            for (unsigned c = 0; c < d->cin; c++) {
                int sum = 0, maximum = -128;
                for (int h = first_row; h < end_row; h++) {
                    for (int w = first_col; w < end_col; w++) {
                        int value = input[pixel_offset((unsigned)h, (unsigned)w, d->win, pitch) + c];
                        sum += value;
                        if (value > maximum) maximum = value;
                    }
                }
                if (d->cmd == TN_HYBRID_MAXPOOL) dst[c] = (int8_t)maximum;
                else {
                    unsigned divisor = valid;
                    if (d->rhs_shift) {
                        divisor = (unsigned)(kh * kw);
                        sum += ((int)divisor - (int)valid) * d->zx;
                    }
                    dst[c] = clamp_byte(div_nearest(sum, divisor));
                }
            }
            fill_tail(dst, d->cout, pitch, d->zy);
        }
    }
}

static void im2col(uint8_t *sdram, const tn_op_desc *d) {
    const int8_t *input = tensor(sdram, d->x);
    int8_t *output = tensor(sdram, d->y);
    uint32_t xi = aligned_channels(d->cin), yo = aligned_channels(d->cout);
    int kh = (int)(d->lhs_mul >> 8), kw = (int)(d->lhs_mul & 255u);
    int sh = (int)(d->lhs_shift >> 8), sw = (int)(d->lhs_shift & 255u);
    for (uint32_t y = 0; y < d->hout; y++) {
        int row = (int)y * sh - d->top;
        for (uint32_t x = 0; x < d->wout; x++) {
            int col = (int)x * sw - d->left;
            int8_t *dst = output + pixel_offset(y, x, d->wout, yo);
            uint32_t offset = 0;
            for (int ky = 0; ky < kh; ky++) {
                for (int kx = 0; kx < kw; kx++) {
                    int iy = row + ky, ix = col + kx;
                    if (iy < 0 || ix < 0 || iy >= d->hin || ix >= d->win) {
                        for (unsigned c = 0; c < d->cin; c++) dst[offset++] = d->zx;
                    } else {
                        const int8_t *src = input + pixel_offset(iy, ix, d->win, xi);
                        for (unsigned c = 0; c < d->cin; c++) dst[offset++] = src[c];
                    }
                }
            }
            fill_tail(dst, d->cout, yo, d->zy);
        }
    }
}

static void run_cpu(uint8_t *sdram, const tn_op_desc *d) {
    switch (d->cmd) {
    case TN_HYBRID_RESIZE_LINEAR: case TN_HYBRID_RESIZE_NEAREST: resize(sdram, d); break;
    case TN_HYBRID_PAD_CONSTANT: pad(sdram, d); break;
    case TN_HYBRID_SUB: sub(sdram, d); break;
    case TN_HYBRID_TRANSPOSE: transpose(sdram, d); break;
    case TN_HYBRID_MAXPOOL: case TN_HYBRID_AVGPOOL: pool(sdram, d); break;
    case TN_HYBRID_IM2COL: im2col(sdram, d); break;
    }
}

static uint32_t ticks(const tn_hybrid_backend *backend) {
    return backend->ticks ? backend->ticks(backend->context) : 0u;
}

static void fence(const tn_hybrid_backend *backend) {
    if (backend->fence) backend->fence(backend->context);
}

static int accumulate_npu(tn_report *total, const tn_report *part, uint32_t first, uint32_t count) {
    total->status = part->status;
    total->index = first + (part->index < count ? part->index : count - 1u);
    if (total->clock_hz && part->clock_hz && total->clock_hz != part->clock_hz) return TN_FAILED;
    if (part->clock_hz) total->clock_hz = part->clock_hz;
    if (UINT32_MAX - total->clocks < part->clocks ||
        UINT32_MAX - total->fetch_clocks < part->fetch_clocks ||
        UINT32_MAX - total->exec_clocks < part->exec_clocks ||
        UINT32_MAX - total->read_words < part->read_words ||
        UINT32_MAX - total->write_words < part->write_words) return TN_FAILED;
    total->clocks += part->clocks;
    total->fetch_clocks += part->fetch_clocks;
    total->exec_clocks += part->exec_clocks;
    total->read_words += part->read_words;
    total->write_words += part->write_words;
    return TN_OK;
}

int tn_hybrid_execute(uint8_t *sdram, const tn_hybrid_backend *backend,
                      uint32_t timeout_ticks, tn_hybrid_report *report) {
    tn_hybrid_report total = {0};
    if (report) *report = total;
    if (!backend || !timeout_ticks) return TN_INVALID;
    int rc = tn_hybrid_validate(sdram);
    if (rc) return rc;
    const uint8_t *plan = plan_data(sdram);
    tn_hybrid_header h = load_header(plan);
    if (h.npu_count && !backend->run_npu) return TN_INVALID;
    uint32_t started = ticks(backend);
    for (uint32_t i = 0; i < h.stage_count; i++) {
        total.stage_index = i;
        const tn_op_desc stage = load_record(plan + RECORD_BYTES * (i + 1u));
        uint32_t elapsed = ticks(backend) - started;
        if (elapsed >= timeout_ticks) { rc = TN_TIMEOUT; break; }
        if (stage.cmd == TN_HYBRID_NPU) {
            tn_report part = {0};
            uint32_t addr = TN_LIST + h.desc_offset + RECORD_BYTES * stage.x;
            fence(backend);
            rc = backend->run_npu(backend->context, addr, stage.rhs, timeout_ticks - elapsed, &part);
            int aggregate = accumulate_npu(&total.npu, &part, stage.x, stage.rhs);
            if (rc) break;
            if (aggregate) { rc = aggregate; break; }
            fence(backend);
            total.npu_commands += stage.rhs;
        } else {
            fence(backend);
            uint32_t begin = ticks(backend);
            run_cpu(sdram, &stage);
            uint32_t kernel = ticks(backend) - begin;
            if (UINT32_MAX - total.cpu_kernel_ticks < kernel) { rc = TN_FAILED; break; }
            total.cpu_kernel_ticks += kernel;
            fence(backend);
            if (backend->observe) {
                rc = backend->observe(backend->context, &stage, sdram);
                if (rc) break;
            }
            total.cpu_stages++;
        }
        total.stages_completed++;
        if (ticks(backend) - started >= timeout_ticks) { rc = TN_TIMEOUT; break; }
    }
    total.total_ticks = ticks(backend) - started;
    if (report) *report = total;
    return rc;
}
