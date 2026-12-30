/* Scalar TinyNPU v1. See rtl/npu/{op_dispatch,tn_geometry,tn_engine}.sv.
 * Keep tensor arithmetic independent of the MAC pipeline and the testbench. */
#include "tn_model.h"
#include <stdbool.h>
#include <string.h>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error TinyNPU descriptor and parameter records require a little-endian host
#endif

static unsigned align4(unsigned n) { return (n + 3u) & ~3u; }
static unsigned stride(const tn_op_desc *d) { return (d->cmd >> TN_STEP_SHIFT) & 3u; }
static unsigned input_pitch(const tn_op_desc *d) {
    return (d->cmd & TN_F_VIEW) ? d->lhs_mul : align4(d->cin);
}
static unsigned output_pitch(const tn_op_desc *d) {
    return (d->cmd & TN_F_VIEW) ? d->lhs_shift : align4(d->cout);
}
static uint32_t input_bytes(const tn_op_desc *d) {
    return (uint32_t)d->hin * d->win * input_pitch(d);
}
static uint32_t output_bytes(const tn_op_desc *d) {
    return (uint32_t)d->hout * d->wout * output_pitch(d);
}

static uint32_t ew_rhs_bytes(const tn_op_desc *d) {
    unsigned h = (d->top & TN_EW_BCAST_H) ? 1 : d->hin;
    unsigned w = (d->top & TN_EW_BCAST_W) ? 1 : d->win;
    return h * w * ((d->top & TN_EW_BCAST_C) ? 4 : d->cin);
}

static unsigned kernel_size(unsigned op) {
    switch (op) {
    case TN_DW5: case TN_MAX5: return 5;
    case TN_CONV3: case TN_DW: case TN_DENSE3: case TN_IM2COL3: return 3;
    default: return 1;
    }
}

static unsigned kernel_h(const tn_op_desc *d) {
    return d->cmd & TN_F_WINDOW ? 1 + ((d->reserved >> 4) & 15u) : kernel_size(d->cmd & 255);
}
static unsigned kernel_w(const tn_op_desc *d) {
    return d->cmd & TN_F_WINDOW ? 1 + (d->reserved & 15u) : kernel_size(d->cmd & 255);
}
static unsigned stride_x(const tn_op_desc *d) {
    return d->cmd & TN_F_WINDOW ? 1 + ((d->reserved >> 8) & 1u) : stride(d);
}
static unsigned dilation_x(const tn_op_desc *d) {
    return 1 + ((d->cmd & TN_F_WINDOW) && (d->reserved & (1u << 9)));
}
static unsigned dilation_y(const tn_op_desc *d) {
    return 1 + ((d->cmd & TN_F_WINDOW) && (d->reserved & (1u << 10)));
}

static unsigned dot_length(const tn_op_desc *d) {
    unsigned op = d->cmd & 255;
    return kernel_h(d) * kernel_w(d) * ((op == TN_DW || op == TN_DW5) ? 1 : d->cin);
}

static bool word_address(uint32_t addr) {
    return addr >= TN_MODEL_BASE && addr < TN_MODEL_BASE + TN_MODEL_BYTES && !(addr & 3);
}

static bool fits(tn_model_profile profile, uint32_t addr, uint32_t bytes) {
    if (addr == TN_A || addr == TN_B || addr == TN_C) return bytes <= TN_B - TN_A;
    return profile >= TN_MODEL_YOLO && addr >= TN_YOLO_SCRATCH &&
           addr < TN_MODEL_BASE + TN_MODEL_BYTES && !(addr % TN_YOLO_SLOT_BYTES) &&
           bytes <= TN_YOLO_SLOT_BYTES;
}

static bool same_axis(unsigned n, unsigned before, unsigned after, unsigned radius, unsigned s) {
    return after == radius && (before == radius ||
           (radius && s == 2 && !(n & 1) && before + 1 == radius));
}

static bool pool_axis(int n, int out, int before, int after, int k, int s) {
    int available = n + before + after - k;
    return k >= 1 && k <= 5 && before <= 2 && after <= 2 && before < k && after < k &&
           available >= 0 && out >= 1 && out <= 224 && out == 1 + available / s;
}

static bool valid_scale(uint32_t mul, uint32_t shift) {
    return mul <= INT32_MAX && shift <= 31;
}

int tn_model_check(tn_model_profile profile, const tn_op_desc *d) {
    static const uint8_t last_op[] = {
        TN_FC, TN_DENSE3, TN_DENSE3, TN_AVGPOOL, TN_DW5, TN_LUT, TN_MUL,
        TN_MUL, TN_MUL, TN_MUL, TN_SOFTMAX, TN_SOFTMAX, TN_BILINEAR2, TN_BILINEAR2, TN_BILINEAR2,
        TN_EW, TN_EW
    };
    _Static_assert(sizeof last_op == TN_MODEL_P6 + 1, "Missing model opcode limit");
    if (!d || (unsigned)profile > TN_MODEL_P6) return TN_MODEL_INVALID;
    unsigned op = d->cmd & 255, s = stride(d);
    bool clip = d->cmd & TN_F_RELU6, add = d->cmd & TN_F_ADD, silu = d->cmd & TN_F_SILU;
    bool view = d->cmd & TN_F_VIEW, explicit_window = d->cmd & TN_F_WINDOW;
    bool pool = op == TN_MAXPOOL || op == TN_AVGPOOL;
    bool dw = op == TN_DW || op == TN_DW5;
    bool window = op == TN_CONV3 || dw || op == TN_DENSE3 || op == TN_IM2COL3;
    bool mac = op == TN_CONV3 || dw || op == TN_DENSE3 || op == TN_PW || op == TN_FC;
    bool rhs = op == TN_ADD || add || op == TN_CONCAT || op == TN_MUL || op == TN_EW;

    /* op_dispatch checks the header first, even on a bad address. */
    if ((d->cmd & 0xfffce000u) != TN_ABI_V1 || !op || op > last_op[profile] ||
        (explicit_window && (profile < TN_MODEL_P6 || (op != TN_DENSE3 && op != TN_DW))) ||
        (view && (profile < TN_MODEL_P5 || add || !(op == TN_PW || dw || op == TN_DENSE3))) ||
        (s != 1 && !(s == 2 && (window || pool))))
        return TN_MODEL_HEADER;
    if (profile >= TN_MODEL_P6) {
        bool binary = op == TN_ADD || op == TN_MUL || op == TN_EW;
        if ((add && (!mac || op == TN_FC)) || ((clip || silu) && !mac && !binary) ||
            (silu && (d->zy || (mac && !add && d->zm)))) return TN_MODEL_HEADER;
    } else if (clip + add + silu > 1 ||
               (clip && !(op == TN_CONV3 || op == TN_PW || dw ||
                          (op == TN_DENSE3 && profile >= TN_MODEL_P2_DENSE))) ||
               (add && op != TN_PW) ||
               (silu && (profile < TN_MODEL_SILU || d->zm || d->zy ||
                         !(op == TN_PW || dw || op == TN_DENSE3))))
        return TN_MODEL_HEADER;
    if (!word_address(d->x) || !word_address(d->y) || (rhs && !word_address(d->rhs)) ||
        ((mac || op == TN_LUT || op == TN_SOFTMAX) &&
         (!word_address(d->weights) || !word_address(d->qparams))))
        return TN_MODEL_ADDRESS;

    unsigned ci = d->cin, co = d->cout;
    if (!ci || ci > 1280 || !co || co > 1280 ||
        !d->hin || d->hin > 224 || !d->win || d->win > 224 ||
        (op == TN_CONV3 ? ci != 3 : (op != TN_SOFTMAX && ci % 4)) ||
        (op != TN_FC && op != TN_SOFTMAX && co % 4) ||
        (op == TN_DENSE3 && ci > 140 && profile < TN_MODEL_P2_DENSE) ||
        (op == TN_FC && (d->hin != 1 || d->win != 1)) ||
        ((!mac || dw) && op != TN_CONCAT && op != TN_SLICE && op != TN_IM2COL3 && ci != co))
        return TN_MODEL_EXEC;

    if (explicit_window) {
        tn_op_desc expected = *d;
        if (tn_window_config(&expected, kernel_h(d), kernel_w(d), s, stride_x(d),
                             dilation_y(d), dilation_x(d)) ||
            d->reserved != expected.reserved || d->hout != expected.hout || d->wout != expected.wout)
            return TN_MODEL_EXEC;
    } else if (pool) {
        if (d->lhs_mul >> 16 ||
            !pool_axis(d->hin, d->hout, d->top, d->bottom, d->lhs_mul >> 8, s) ||
            !pool_axis(d->win, d->wout, d->left, d->right, d->lhs_mul & 255, s))
            return TN_MODEL_EXEC;
    } else {
        unsigned radius = kernel_size(op) / 2;
        unsigned h = (d->hin + s - 1) / s, w = (d->win + s - 1) / s;
        if (op == TN_UP2 || op == TN_BILINEAR2) { h *= 2; w *= 2; }
        if (op == TN_BILINEAR2 && (d->win * (ci / 4) > 2047 ||
            d->lhs_mul || d->lhs_shift || d->rhs_mul || d->rhs_shift)) return TN_MODEL_EXEC;
        if (op == TN_GAP) h = w = 1;
        if (d->hout != h || d->wout != w) return TN_MODEL_EXEC;
        if (op == TN_EW) {
            if (d->top >> 6 || d->bottom || d->left || d->right) return TN_MODEL_EXEC;
        } else if (!same_axis(d->hin, d->top, d->bottom, radius, s) ||
                   !same_axis(d->win, d->left, d->right, radius, s))
            return TN_MODEL_EXEC;
    }

    /* View offsets are relative to the parent slot, never to its next pixel. */
    if (view && ((op == TN_DENSE3 && d->lhs_mul != ci) || d->lhs_mul > 1280 || d->lhs_shift > 1280 ||
        d->lhs_mul % 4 || d->lhs_shift % 4 || d->rhs_mul || d->rhs_shift ||
        (d->x & TN_VIEW_OFFSET_MASK) + ci > d->lhs_mul ||
        (d->y & TN_VIEW_OFFSET_MASK) + co > d->lhs_shift)) return TN_MODEL_EXEC;
    /* Both resize outputs can exceed 65535 pixels. Check the full physical span. */
    uint32_t in = input_bytes(d), out = output_bytes(d);
    uint32_t xb = tn_tensor_base(d, d->x), yb = tn_tensor_base(d, d->y);
    if (!fits(profile, xb, in) || !fits(profile, yb, out) || xb == yb ||
        (rhs && d->y == d->rhs) || ((clip || op == TN_RELU6) && d->clip_min > d->clip_max))
        return TN_MODEL_EXEC;
    if ((op == TN_ADD || add) && (!fits(profile, d->rhs, out) ||
        !valid_scale(d->lhs_mul, d->lhs_shift) || !valid_scale(d->rhs_mul, d->rhs_shift) ||
        (op == TN_ADD && d->zx != d->zm))) return TN_MODEL_EXEC;

    if (mac) {
        uint32_t we = d->weights + dot_length(d) * align4(co);
        uint32_t qe = d->qparams + sizeof(tn_qparam) * align4(co);
        if (we <= TN_A && qe <= TN_A) return TN_MODEL_OK;
        if (profile < TN_MODEL_MUL || d->weights < TN_PARAM2 || d->qparams < TN_PARAM2 ||
            we > TN_LIST || qe > TN_LIST ||
            (xb == TN_C && in > TN_PARAM2 - TN_C) ||
            ((yb == TN_C || (add && d->rhs == TN_C)) && out > TN_PARAM2 - TN_C))
            return TN_MODEL_EXEC;
        return TN_MODEL_OK;
    }

    if (op != TN_ADD && op != TN_LUT && op != TN_MUL && op != TN_SOFTMAX && op != TN_EW &&
        d->zx != d->zy) return TN_MODEL_EXEC;
    switch (op) {
    case TN_CONCAT:
        if (co <= ci || d->zr != d->zx || !fits(profile, d->rhs, out - in)) return TN_MODEL_EXEC;
        break;
    case TN_SLICE:
        if (d->lhs_mul % 4 || d->lhs_mul > ci || d->lhs_mul + co > ci) return TN_MODEL_EXEC;
        break;
    case TN_IM2COL3:
        if (co != 9 * ci) return TN_MODEL_EXEC;
        break;
    case TN_SILU:
        if (d->zx) return TN_MODEL_EXEC;
        break;
    case TN_LUT:
        if (d->weights != d->qparams || d->weights > TN_A - (d->lhs_mul ? 4096u : 256u) ||
            (d->lhs_mul && !(profile >= TN_MODEL_P1_FULL && d->lhs_mul == 16 && ci == 16)))
            return TN_MODEL_EXEC;
        break;
    case TN_MUL:
        if (!valid_scale(d->lhs_mul, d->lhs_shift) || d->rhs_mul > TN_SCALAR || d->rhs_shift ||
            !fits(profile, d->rhs, d->rhs_mul == TN_SCALAR ? 4 :
                  d->rhs_mul == TN_CHANNEL ? ci : in)) return TN_MODEL_EXEC;
        break;
    case TN_EW: {
        unsigned mode = d->top & TN_EW_MODE_MASK;
        if (mode > TN_EW_MAX || !fits(profile, d->rhs, ew_rhs_bytes(d)) ||
            !valid_scale(d->lhs_mul, d->lhs_shift)) return TN_MODEL_EXEC;
        if (mode == TN_EW_ADD || mode == TN_EW_SUB) {
            if (d->zx != d->zm || !valid_scale(d->rhs_mul, d->rhs_shift)) return TN_MODEL_EXEC;
        } else {
            if (d->rhs_mul || d->rhs_shift) return TN_MODEL_EXEC;
            if (mode != TN_EW_MUL && (d->zx != d->zr || d->zx != d->zy ||
                d->lhs_mul != 1 || d->lhs_shift)) return TN_MODEL_EXEC;
        }
        break;
    }
    case TN_SOFTMAX:
        if (d->hin != 1 || d->win != 1 || d->zy != -128 || d->weights > TN_A - 1024 ||
            d->weights != d->qparams || d->lhs_mul || d->lhs_shift || d->rhs_mul || d->rhs_shift)
            return TN_MODEL_EXEC;
        break;
    default: break;
    }
    return TN_MODEL_OK;
}

int tn_model_layout(tn_model_profile profile, const tn_op_desc *d, tn_model_sizes *sizes) {
    if (!sizes) return TN_MODEL_INVALID;
    memset(sizes, 0, sizeof *sizes);
    int err = tn_model_check(profile, d);
    if (err) return err;
    sizes->x = input_bytes(d);
    sizes->y = output_bytes(d);
    if (d->cmd & TN_F_ADD) sizes->rhs = sizes->y;
    switch (d->cmd & 255) {
    case TN_CONV3: case TN_PW: case TN_DW: case TN_FC: case TN_DENSE3: case TN_DW5:
        sizes->weights = dot_length(d) * align4(d->cout);
        sizes->qparams = sizeof(tn_qparam) * align4(d->cout);
        break;
    case TN_LUT: sizes->weights = d->lhs_mul ? 4096 : 256; break;
    case TN_SOFTMAX: sizes->weights = 1024; break;
    case TN_ADD: sizes->rhs = sizes->y; break;
    case TN_EW: sizes->rhs = ew_rhs_bytes(d); break;
    case TN_CONCAT: sizes->rhs = sizes->y - sizes->x; break;
    case TN_MUL:
        sizes->rhs = d->rhs_mul == TN_SCALAR ? 4 : d->rhs_mul == TN_CHANNEL ? d->cin : sizes->x;
        break;
    default: break;
    }
    return TN_MODEL_OK;
}

static int32_t clamp(int64_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : v > hi ? hi : (int32_t)v;
}

/* tn_quant: a 32-bit adder precedes the signed multiplier. Express wrap
 * explicitly, including INT32_MIN, without signed C overflow or signed shifts. */
static int32_t scale(int64_t value, uint32_t mul, unsigned shift) {
    uint32_t bits = (uint32_t)value;
    int64_t a = bits <= INT32_MAX ? (int64_t)bits : (int64_t)bits - (INT64_C(1) << 32);
    int64_t p = a * mul;
    int64_t magnitude = p < 0 ? -p : p;
    int64_t rounded = (magnitude + ((INT64_C(1) << shift) / 2)) >> shift;
    return clamp(p < 0 ? -rounded : rounded, INT32_MIN, INT32_MAX);
}

static int mean(int sum, int count) {
    int v = ((sum < 0 ? -sum : sum) + count / 2) / count;
    return sum < 0 ? -v : v;
}

static int silu(int q) {
    /* Q4.4, exact for all 256 inputs. tn_route.sv stores the correction. */
    int a = q < 0 ? -q : q;
    int correction = a < 2 || a >= 82 ? 0 : a < 4 || a >= 59 ? 1 :
                     a < 7 || a >= 46 ? 2 : a < 11 || a >= 36 ? 3 : 4;
    return (q < 0 ? 0 : q) - correction;
}

/* A residual consumes the saturated MAC code, before either activation. */
static int activate(const tn_op_desc *d, int v) {
    if (d->cmd & TN_F_RELU6) v = clamp(v, d->clip_min, d->clip_max);
    return d->cmd & TN_F_SILU ? silu(v) : v;
}

static int scaled_sum(const tn_op_desc *d, int lhs, int rhs, bool subtract) {
    /* Sign-extend both saturated INT32 terms before subtraction and zy. */
    int64_t left = scale(lhs - d->zm, d->lhs_mul, d->lhs_shift);
    int64_t right = scale(rhs - d->zr, d->rhs_mul, d->rhs_shift);
    return clamp((subtract ? left - right : left + right) + d->zy, -128, 127);
}

static int scaled_mul(const tn_op_desc *d, int lhs, int rhs) {
    int product = (lhs - d->zx) * (rhs - d->zr);
    int64_t v = scale(product, d->lhs_mul, d->lhs_shift);
    return clamp(v + d->zy, -128, 127);
}

static void elementwise(const tn_op_desc *d, const int8_t *x, const int8_t *rhs, int8_t *y) {
    unsigned mode = d->top & TN_EW_MODE_MASK;
    bool bh = d->top & TN_EW_BCAST_H, bw = d->top & TN_EW_BCAST_W, bc = d->top & TN_EW_BCAST_C;
    unsigned width = bw ? 1 : d->win, pitch = bc ? 4 : d->cin;
    for (unsigned h = 0; h < d->hin; ++h) {
        for (unsigned w = 0; w < d->win; ++w) {
            unsigned pixel = (bh ? 0 : h) * width + (bw ? 0 : w);
            for (unsigned c = 0; c < d->cin; ++c) {
                int a = *x++, b = rhs[pixel * pitch + (bc ? 0 : c)];
                int v;
                if (mode == TN_EW_ADD || mode == TN_EW_SUB) v = scaled_sum(d, a, b, mode == TN_EW_SUB);
                else if (mode == TN_EW_MUL) v = scaled_mul(d, a, b);
                else if (mode == TN_EW_MIN) v = a < b ? a : b;
                else v = a > b ? a : b;
                *y++ = activate(d, v);
            }
        }
    }
}

static int8_t *at(const tn_model *m, uint32_t address) {
    return (int8_t *)(m->sdram + (address - TN_MODEL_BASE));
}

/* Return the input pixel index for an output window, or -1 for padding. */
static int pixel(const tn_op_desc *d, unsigned p, int ky, int kx) {
    int y = (int)((p / d->wout) * stride(d) + ky * dilation_y(d)) - d->top;
    int x = (int)((p % d->wout) * stride_x(d) + kx * dilation_x(d)) - d->left;
    return y < 0 || y >= d->hin || x < 0 || x >= d->win ? -1 : y * d->win + x;
}

static unsigned patch_reads(const tn_op_desc *d, unsigned first, unsigned end) {
    unsigned valid = 0, kh = kernel_h(d), kw = kernel_w(d);
    for (unsigned p = first; p < end; ++p)
        for (unsigned tap = 0; tap < kh * kw; ++tap)
            valid += pixel(d, p, tap / kw, tap % kw) >= 0;
    return valid * (d->cin / 4);
}

static int mac(const tn_model *m, const tn_op_desc *d, tn_model_result *r) {
    const int8_t *x = at(m, d->x), *weights = at(m, d->weights);
    const int8_t *rhs = (d->cmd & TN_F_ADD) ? at(m, d->rhs) : NULL;
    int8_t *y = at(m, d->y);
    unsigned op = d->cmd & 255, k = dot_length(d), kh = kernel_h(d), kw = kernel_w(d);
    bool dw = op == TN_DW || op == TN_DW5;
    bool expanded = m->profile >= TN_MODEL_P0_TILE;
    bool share = expanded && d->cin <= 452 && d->cout >= 8;
    bool legacy_dense = op == TN_DENSE3 && !(d->cmd & TN_F_WINDOW);
    bool wide = legacy_dense && d->cin > 140 && !share;
    bool spatial = dw || op == TN_CONV3;
    unsigned depth = dw ? 1 : d->cin, xi = align4(d->cin), yo = align4(d->cout);
    unsigned xstep = input_pitch(d), ystep = output_pitch(d);
    unsigned pixels = (unsigned)d->hout * d->wout;

    /* Match the order of OC4 parameter checks and partial writes on error.
     * PW, FC and tiled DENSE3 stripe pixels over four cache banks.
     * Other paths process the full map for one OC4 before the next group. */
    unsigned bank_words = expanded && k > 4 ? 2048 : 1024;
    unsigned tile = spatial || wide ? pixels : 4 * (bank_words / (k / 4));
    unsigned pitch = d->win * (xi / 4), loaded = 0;
    bool cached = m->profile >= TN_MODEL_P4_DENSE && legacy_dense && !wide && pitch <= 128;
    /* A depthwise sweep fetches complete rows through the last window.
     * A valid stride-two window can leave the last input row untouched. */
    unsigned rows = d->hin;
    if (dw && (d->cmd & TN_F_WINDOW)) {
        unsigned need = (d->hout - 1) * stride(d) + (kh - 1) * dilation_y(d) + 1 - d->top;
        if (need < rows) rows = need;
    }
    unsigned wide_reads = wide ? patch_reads(d, 0, pixels) : 0;
    bool reuse = m->profile >= TN_MODEL_P2_REUSE && d->cin <= 452;
    for (unsigned first = 0; first < pixels; first += tile) {
        unsigned end = first + tile < pixels ? first + tile : pixels;
        if (cached) {
            /* The cache persists across OC4 sweeps. Charge only lines reached
             * before this tile's first qparam check, including on error. */
            unsigned need = ((end - 1) / d->wout) * stride(d) + 3 - d->top;
            if (need > d->hin) need = d->hin;
            r->read_words += (need - loaded) * pitch;
            loaded = need;
        } else if (!spatial && !wide)
            r->read_words += op == TN_DENSE3 ? patch_reads(d, first, end) : (end - first) * xi / 4;
        for (unsigned oc = 0; oc < yo; oc += 4) {
            tn_qparam q[4];
            memcpy(q, at(m, d->qparams) + oc * sizeof *q, sizeof q);
            r->read_words += 12 + (wide ? 0 : k);
            for (unsigned i = 0; i < 4; ++i)
                if (!valid_scale(q[i].mul, q[i].shift)) return TN_MODEL_EXEC;
            if (spatial) r->read_words += rows * d->win;
            if (wide) {
                unsigned blocks = (unsigned)d->hout * ((d->wout + 3) / 4);
                r->read_words += wide_reads + k * (reuse ? 1 : blocks);
            }
            if (rhs) r->read_words += end - first;
            for (unsigned p = first; p < end; ++p) {
                int64_t acc[4] = {q[0].bias, q[1].bias, q[2].bias, q[3].bias};
                for (unsigned tap = 0; tap < kh * kw; ++tap) {
                    int ip = pixel(d, p, tap / kw, tap % kw);
                    if (ip < 0) continue; /* padding equals zx */
                    const int8_t *a = x + ip * xstep + (dw ? oc : 0);
                    const int8_t *w = weights + oc * k + tap * depth * 4;
                    for (unsigned j = 0; j < depth; ++j)
                        for (unsigned i = 0; i < 4; ++i)
                            acc[i] += (a[dw ? i : j] - d->zx) * w[4 * j + i];
                }
                for (unsigned i = 0; i < 4; ++i) {
                    unsigned pos = p * ystep + oc + i;
                    if (oc + i >= d->cout) { y[pos] = d->zy; continue; }
                    int64_t v = scale(acc[i], q[i].mul, q[i].shift);
                    int mid = clamp(v + d->zm, -128, 127);
                    y[pos] = activate(d, rhs ? scaled_sum(d, mid, rhs[pos], false) : mid);
                }
                ++r->write_words;
            }
        }
    }
    return TN_MODEL_OK;
}

static void softmax(const tn_op_desc *d, const int8_t *x, int8_t *y, const int8_t *table) {
    uint32_t exp[256], sum = 0;
    memcpy(exp, table, sizeof exp);
    for (unsigned i = 0; i < 256; ++i)
        if (exp[i] > (1u << 20)) exp[i] = 1u << 20;
    int max = -128;
    for (unsigned c = 0; c < d->cin; ++c) if (x[c] > max) max = x[c];
    for (unsigned c = 0; c < d->cin; ++c) sum += exp[max - x[c]];
    memset(y, 0x80, align4(d->cout));
    if (sum) for (unsigned c = 0; c < d->cin; ++c) {
        uint32_t prob = (256 * exp[max - x[c]] + sum / 2) / sum;
        y[c] = (prob > 255 ? 255 : (int)prob) - 128;
    }
}

/* Asymmetric 2x. Clamp each of the four original input coordinates.
 * Round once after summing raw INT8 values, including negative half ties. */
static void bilinear2(const tn_op_desc *d, const int8_t *x, int8_t *y) {
    unsigned pitch = d->win * d->cin;
    for (unsigned i = 0; i < d->hout; ++i) {
        unsigned top = i / 2, bottom = (i + 1) / 2;
        if (bottom == d->hin) bottom = top;
        for (unsigned j = 0; j < d->wout; ++j) {
            unsigned left = j / 2, right = (j + 1) / 2;
            if (right == d->win) right = left;
            for (unsigned c = 0; c < d->cin; ++c) {
                unsigned a = left * d->cin + c, b = right * d->cin + c;
                *y++ = mean(x[top * pitch + a] + x[top * pitch + b] +
                            x[bottom * pitch + a] + x[bottom * pitch + b], 4);
            }
        }
    }
}

static void pool(tn_model_profile profile, const tn_op_desc *d, const int8_t *x, int8_t *y, tn_model_result *r) {
    unsigned op = d->cmd & 255;
    unsigned kh = op == TN_MAX5 ? 5 : d->lhs_mul >> 8;
    unsigned kw = op == TN_MAX5 ? 5 : d->lhs_mul & 255;
    bool fast = profile >= TN_MODEL_P2_WINDOW && stride(d) == 2 &&
        !(d->top | d->bottom | d->left | d->right) && d->win * (d->cin / 4) <= 2047 &&
        ((op == TN_AVGPOOL && kh == 2 && kw == 2) || (op == TN_MAXPOOL && kh == 3 && kw == 3));
    if (fast) {
        /* Every covered input word is read once. VALID can omit the trailing row/column. */
        r->read_words += ((d->hout - 1) * 2 + kh) * ((d->wout - 1) * 2 + kw) * (d->cin / 4);
    }
    for (unsigned p = 0; p < (unsigned)d->hout * d->wout; ++p) {
        int taps[25], n = 0;
        for (unsigned ky = 0; ky < kh; ++ky) for (unsigned kx = 0; kx < kw; ++kx) {
            int ip = pixel(d, p, ky, kx);
            if (ip >= 0) taps[n++] = ip * d->cin;
        }
        if (!fast) r->read_words += n * d->cin / 4;
        for (int c = 0; c < d->cin; ++c) {
            int best = -128, sum = 0;
            for (int i = 0; i < n; ++i) {
                int v = x[taps[i] + c];
                if (best < v) best = v;
                sum += v;
            }
            y[p * d->cin + c] = op == TN_AVGPOOL ? mean(sum, n) : best;
        }
    }
}

static int execute(const tn_model *m, const tn_op_desc *d, tn_model_result *r) {
    int err = tn_model_check(m->profile, d);
    if (err) return err;
    const int8_t *x = at(m, d->x);
    int8_t *y = at(m, d->y);
    unsigned op = d->cmd & 255, ci = d->cin, co = d->cout;
    unsigned bytes = output_bytes(d), words = bytes / 4;
    unsigned pixels = (unsigned)d->hout * d->wout;
    switch (op) {
    case TN_CONV3: case TN_PW: case TN_DW: case TN_FC: case TN_DENSE3: case TN_DW5:
        return mac(m, d, r);
    case TN_ADD: {
        const int8_t *rhs = at(m, d->rhs);
        for (unsigned i = 0; i < bytes; ++i) y[i] = activate(d, scaled_sum(d, x[i], rhs[i], false));
        r->read_words += 2 * words;
        break;
    }
    case TN_RELU6:
        for (unsigned i = 0; i < bytes; ++i) y[i] = clamp(x[i], d->clip_min, d->clip_max);
        r->read_words += words;
        break;
    case TN_GAP: {
        /* GAP subtracts zx before rounding. Local AVGPOOL rounds raw bytes. */
        int n = d->hin * d->win;
        for (unsigned c = 0; c < ci; ++c) {
            int sum = 0;
            for (int p = 0; p < n; ++p) sum += x[p * ci + c] - d->zx;
            y[c] = mean(sum, n) + d->zy;
        }
        r->read_words += n * words;
        break;
    }
    case TN_BILINEAR2:
        bilinear2(d, x, y);
        r->read_words += (unsigned)d->hin * d->win * (d->cin / 4);
        break;
    case TN_UP2:
        for (unsigned p = 0; p < pixels; ++p) {
            unsigned ip = (p / d->wout / 2) * d->win + p % d->wout / 2;
            memcpy(y + p * co, x + ip * ci, ci);
        }
        /* P3 replays both output rows and both columns from the X cache. */
        r->read_words += m->profile >= TN_MODEL_P3_STREAM && d->win * (ci / 4) <= 2047
                         ? words / 4 : words;
        break;
    case TN_CONCAT:
        for (unsigned p = 0; p < pixels; ++p) {
            memcpy(y + p * co, x + p * ci, ci);
            memcpy(y + p * co + ci, at(m, d->rhs) + p * (co - ci), co - ci);
        }
        r->read_words += words;
        break;
    case TN_SLICE:
        for (unsigned p = 0; p < pixels; ++p)
            memcpy(y + p * co, x + p * ci + d->lhs_mul, co);
        r->read_words += words;
        break;
    case TN_MAX5: case TN_MAXPOOL: case TN_AVGPOOL:
        pool(m->profile, d, x, y, r);
        break;
    case TN_IM2COL3:
        for (unsigned p = 0; p < pixels; ++p) for (int t = 0; t < 9; ++t) {
            int ip = pixel(d, p, t / 3, t % 3);
            int8_t *out = y + p * co + t * ci;
            if (ip < 0) memset(out, d->zx, ci);
            else { memcpy(out, x + ip * ci, ci); r->read_words += ci / 4; }
        }
        break;
    case TN_SILU:
        for (unsigned i = 0; i < bytes; ++i) y[i] = silu(x[i]);
        r->read_words += words;
        break;
    case TN_LUT: {
        const int8_t *lut = at(m, d->weights);
        for (unsigned i = 0; i < bytes; ++i)
            y[i] = lut[(d->lhs_mul ? 256 * (i % ci) : 0) + (uint8_t)x[i]];
        r->read_words += words + (d->lhs_mul ? 1024 : 64);
        break;
    }
    case TN_MUL: {
        const int8_t *rhs = at(m, d->rhs);
        for (unsigned i = 0; i < bytes; ++i) {
            unsigned j = d->rhs_mul == TN_SCALAR ? 0 : d->rhs_mul == TN_CHANNEL ? i % ci : i;
            y[i] = activate(d, scaled_mul(d, x[i], rhs[j]));
        }
        r->read_words += 2 * words;
        break;
    }
    case TN_EW:
        elementwise(d, x, at(m, d->rhs), y);
        /* A C-broadcast word is reused within each eight-OC4 chunk. */
        r->read_words += words + ((d->top & TN_EW_BCAST_C) ? pixels * ((ci + 31) / 32) : words);
        break;
    case TN_SOFTMAX:
        softmax(d, x, y, at(m, d->weights));
        r->read_words += 256 + 3 * words;
        break;
    default: return TN_MODEL_HEADER;
    }
    r->write_words += words;
    return TN_MODEL_OK;
}

static bool ready(const tn_model *m, tn_model_result *r) {
    if (!r) return false;
    memset(r, 0, sizeof *r);
    return m && m->sdram && m->bytes >= TN_MODEL_BYTES && (unsigned)m->profile <= TN_MODEL_P6;
}

static int finish(tn_model_result *r, int err) {
    r->status = err ? 4u | ((uint32_t)err << 8) : 2u;
    return err;
}

int tn_model_step(const tn_model *m, const tn_op_desc *d, tn_model_result *r) {
    if (!ready(m, r) || !d) return TN_MODEL_INVALID;
    tn_op_desc copy = *d;
    return finish(r, execute(m, &copy, r));
}

int tn_model_run(const tn_model *m, uint32_t list, uint32_t count,
                 tn_model_result *r, tn_model_trace trace, void *user) {
    if (!ready(m, r)) return TN_MODEL_INVALID;
    uint32_t limit = m->profile == TN_MODEL_BASELINE ? TN_MODEL_BASE + TN_MODEL_BYTES : TN_YOLO_SCRATCH;
    if (list < TN_LIST || list >= limit || list % TN_LIST_ALIGN || !count ||
        count > (limit - list) / sizeof(tn_op_desc)) return finish(r, TN_MODEL_LIST);
    for (uint32_t i = 0; i < count; ++i) {
        tn_op_desc d;
        memcpy(&d, at(m, list) + i * sizeof d, sizeof d);
        r->index = i;
        int err = execute(m, &d, r);
        if (err) return finish(r, err);
        if (trace && trace(user, i, &d, at(m, tn_tensor_base(&d, d.y)), output_bytes(&d)))
            return TN_MODEL_TRACE_ERROR;
    }
    return finish(r, TN_MODEL_OK);
}
