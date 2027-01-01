#include "tn2_model.h"

#include <string.h>

typedef int (*launch_fn)(void *context, uint32_t index, const tn_op_desc *desc);

static uint32_t read_word(const uint8_t *stream, uint32_t offset) {
    uint32_t word;
    memcpy(&word, stream + sizeof word * offset, sizeof word);
    return word;
}

/* Both interfaces parse in order so a malformed suffix cannot suppress an
 * earlier launch or take priority over an earlier operand error. */
static int walk(const uint8_t *stream, uint32_t words, launch_fn launch,
                void *context, uint32_t *count) {
    uint32_t state[16] = {0};
    for (uint32_t pc = 0; pc < words;) {
        const uint32_t word = read_word(stream, pc++);
        const uint32_t kind = word >> 28;
        const uint32_t reg = (word >> 24) & 15u;
        const uint32_t payload = word & 0x00ffffffu;
        if (kind == 8 || kind == 9) {
            if (!reg) return TN_MODEL_HEADER;
            if (kind == 8) {
                state[reg] = payload | (reg <= 5 ? TN_MODEL_BASE : 0u);
            } else {
                if (payload || pc == words) return TN_MODEL_HEADER;
                state[reg] = read_word(stream, pc++);
            }
        } else if ((word & 0xfffce000u) == 0x02000000u) {
            unsigned op = word & 255u;
            if (!op || op > TN_EW || *count == TN2_MAX_LAUNCHES) return TN_MODEL_HEADER;
            tn_op_desc desc;
            state[0] = TN_ABI_V1 | payload;
            memcpy(&desc, state, sizeof desc);
            int err = launch(context, *count, &desc);
            if (err) return err;
            ++*count;
        } else if (word == 0xf0000000u && pc == words && *count) {
            return TN_MODEL_OK;
        } else {
            return TN_MODEL_HEADER;
        }
    }
    return TN_MODEL_HEADER;  /* missing END */
}

typedef struct {
    tn_op_desc *out;
    uint32_t capacity;
} decode_context;

static int save_descriptor(void *context, uint32_t index, const tn_op_desc *desc) {
    decode_context *dst = (decode_context *)context;
    if (index >= dst->capacity) return TN_MODEL_LIST;
    dst->out[index] = *desc;
    return TN_MODEL_OK;
}

int tn2_decode(const uint32_t *stream, uint32_t words, tn_op_desc *out,
               uint32_t capacity, uint32_t *count) {
    if (!count) return TN_MODEL_INVALID;
    *count = 0;
    if (!stream || !out) return TN_MODEL_INVALID;
    if (!words || words > TN2_MAX_WORDS) return TN_MODEL_LIST;
    decode_context dst = {out, capacity};
    return walk((const uint8_t *)stream, words, save_descriptor, &dst, count);
}

typedef struct {
    const tn_model *model;
    tn_model_result *result;
    tn_model_trace trace;
    void *user;
} run_context;

/* The bias adder wraps before the signed product, including INT32_MIN. */
static int64_t product32(int64_t acc, int64_t mul) {
    int64_t biased = (uint32_t)acc;
    if (biased > INT32_MAX) biased -= INT64_C(1) << 32;
    return biased * mul;
}

/* The first round is floor((product + 2^30) / 2^31), including for
 * negative ties. Avoid implementation-defined shifts of negative values.
 * Only the second round breaks ties away from zero. */
static int32_t q31_product(int64_t product, unsigned shift) {
    int64_t biased = product + (INT64_C(1) << 30);
    int64_t high = biased >= 0 ? biased >> 31 : -1 - ((-1 - biased) >> 31);
    int64_t magnitude = high < 0 ? -high : high;
    int64_t rounded = (magnitude + ((INT64_C(1) << shift) / 2)) >> shift;
    return (int32_t)(high < 0 ? -rounded : rounded);
}

static int32_t q31(int64_t acc, uint32_t mul, unsigned shift) {
    return q31_product(product32(acc, mul), shift);
}

enum { PW_BANK_WORDS = 1024 };
static const tn_model_config config = {.bank_words = PW_BANK_WORDS, .dense_reuse_cin = 224, .q31 = q31};

static int32_t post_scale(int64_t acc, int64_t mul, unsigned shift) {
    int64_t product = product32(acc, mul);
    if (shift >= 32) return q31_product(product, shift & 31);
    int64_t magnitude = product < 0 ? -product : product;
    int64_t scaled = magnitude >> shift;
    if (shift) scaled += (magnitude >> (shift - 1)) & 1;
    if (product < 0) scaled = -scaled;
    if (scaled < INT32_MIN) scaled = INT32_MIN;
    if (scaled > INT32_MAX) scaled = INT32_MAX;
    return (int32_t)scaled;
}

static int8_t post(int32_t dot, int64_t mul, const tn_qparam *q, const tn_op_desc *d) {
    int64_t code = (int64_t)post_scale((int64_t)dot + q->bias, mul, q->shift) + d->zm;
    int lo = d->cmd & TN_F_RELU6 ? d->clip_min : INT8_MIN;
    int hi = d->cmd & TN_F_RELU6 ? d->clip_max : INT8_MAX;
    return (int8_t)(code < lo ? lo : code > hi ? hi : code);
}

/* V2 extended GAP. Sum in a signed domain, round once after scaling.
 * Hardware uses a restoring divider and one's complements for negatives. */
static int reduction(const tn_model *model, const tn_op_desc *d, tn_model_result *r) {
    int err = tn_model_check(d);
    if (err) return err;
    const int8_t *x = (const int8_t *)(model->sdram + (d->x - TN_MODEL_BASE));
    int8_t *y = (int8_t *)(model->sdram + (d->y - TN_MODEL_BASE));
    const int n = d->hin * d->win;
    const int divisor = d->lhs_mul & 0xffff;
    const int numerator = 1 << ((d->lhs_mul >> 16) & 7);
    const int half_up = (d->lhs_mul >> 19) & 1;
    for (int c = 0; c < d->cin; ++c) {
        int sum = 0;
        for (int i = 0; i < n; ++i) sum += x[i * d->cin + c];
        const int scaled = sum * numerator;  /* abs <= 224*224*128*128 */
        int q = scaled / divisor, rem = scaled % divisor;
        if (rem < 0) { --q; rem += divisor; }
        if (2 * rem > divisor || (2 * rem == divisor && (half_up || q >= d->zx))) ++q;
        y[c] = q < -128 ? -128 : q > 127 ? 127 : (int8_t)q;
    }
    r->read_words += (unsigned)n * (d->cin / 4);
    r->write_words += d->cout / 4;
    return TN_MODEL_OK;
}


/* PReLU is a single 1x1 depthwise sweep. The sign test is on the MAC
 * snapshot before the bias adder. The ordinary DW qparam checks still apply. */
static int prelu(const tn_model *model, const tn_op_desc *d, tn_model_result *r) {
    int err = tn_model_check(d);
    if (err) return err;
    const int8_t *x = (const int8_t *)(model->sdram + (d->x - TN_MODEL_BASE));
    const int8_t *w = (const int8_t *)(model->sdram + (d->weights - TN_MODEL_BASE));
    const uint8_t *params = model->sdram + (d->qparams - TN_MODEL_BASE);
    int8_t *y = (int8_t *)(model->sdram + (d->y - TN_MODEL_BASE));
    const unsigned pixels = (unsigned)d->hin * d->win;
    for (unsigned oc = 0; oc < d->cout; oc += 4) {
        tn_qparam q[4];
        memcpy(q, params + oc * sizeof *q, sizeof q);
        r->read_words += 13;  /* one OC4 weight word and four qparam records */
        for (unsigned i = 0; i < 4; ++i)
            if (q[i].mul > INT32_MAX || q[i].shift > 63) return TN_MODEL_EXEC;
        r->read_words += pixels;
        for (unsigned p = 0; p < pixels; ++p) {
            for (unsigned i = 0; i < 4; ++i) {
                unsigned pos = p * d->cin + oc + i;
                int32_t dot = (x[pos] - d->zx) * w[oc + i];
                int64_t neg = q[i].mul;
                if (neg & (INT64_C(1) << 30)) neg -= INT64_C(1) << 31;
                int64_t mul = dot < 0 ? neg : (d->lhs_mul & INT32_MAX);
                y[pos] = post(dot, mul, &q[i], d);
            }
            ++r->write_words;
        }
    }
    return TN_MODEL_OK;
}

/* Functional schedule, independent of DMA latency. Stripe successive pixels
 * over the four X banks. Each tile fetches all its OC4 groups again. */
static int pointwise(const tn_model *model, const tn_op_desc *d, tn_model_result *r) {
    const uint8_t *x = model->sdram + (d->x - TN_MODEL_BASE);
    const uint8_t *weights = model->sdram + (d->weights - TN_MODEL_BASE);
    const uint8_t *params = model->sdram + (d->qparams - TN_MODEL_BASE);
    int8_t *y = (int8_t *)(model->sdram + (d->y - TN_MODEL_BASE));
    const unsigned ci = d->cin, pixels = (unsigned)d->hout * d->wout;
    const unsigned capacity = 4 * (config.bank_words / (ci / 4));
    int8_t tile[4][PW_BANK_WORDS * 4], w[1280 * 4];
    for (unsigned first = 0; first < pixels; first += capacity) {
        unsigned count = pixels - first < capacity ? pixels - first : capacity;
        for (unsigned i = 0; i < count; ++i)
            memcpy(tile[i % 4] + (i / 4) * ci, x + (first + i) * ci, ci);
        r->read_words += count * (ci / 4);

        for (unsigned oc = 0; oc < d->cout; oc += 4) {
            tn_qparam q[4];
            memcpy(w, weights + oc * ci, ci * 4);
            memcpy(q, params + oc * sizeof *q, sizeof q);
            r->read_words += ci + 12;  /* weights plus four bias/mul/shift records */
            for (unsigned lane = 0; lane < 4; ++lane)
                if (q[lane].mul > INT32_MAX || q[lane].shift > 63) return TN_MODEL_EXEC;

            /* DOT owns one group while POST drains the previous snapshot.
             * Prime and flush at every OC4 boundary, masking the last rows. */
            int32_t sums[2][4][4];
            for (unsigned p = 0, slot = 0; p < count + 4; p += 4, slot ^= 1) {
                if (p < count) {
                    memset(sums[slot], 0, sizeof sums[slot]);
                    for (unsigned k = 0; k < ci; k += 2) {
                        const int8_t *pair = w + k * 4;
                        for (unsigned row = 0; row < 4 && p + row < count; ++row) {
                            const int8_t *a = tile[row] + (p / 4) * ci + k;
                            int x0 = a[0] - d->zx, x1 = a[1] - d->zx;
                            for (unsigned lane = 0; lane < 4; ++lane)
                                sums[slot][row][lane] += x0 * pair[lane] + x1 * pair[4 + lane];
                        }
                    }
                }
                if (!p) continue;
                for (unsigned row = 0; row < 4 && p - 4 + row < count; ++row) {
                    int8_t *dest = y + (first + p - 4 + row) * d->cout + oc;
                    for (unsigned lane = 0; lane < 4; ++lane)
                        dest[lane] = post(sums[slot ^ 1][row][lane], q[lane].mul, &q[lane], d);
                    ++r->write_words;
                }
            }
        }
    }
    return TN_MODEL_OK;
}

/* One Q20 exponent table for all contiguous rows. Q0.7 results round
 * positive half ties up and saturate at 127, including unit probability. */
static void row_softmax(const tn_model *model, const tn_op_desc *d, tn_model_result *r) {
    const int8_t *x = (const int8_t *)(model->sdram + (d->x - TN_MODEL_BASE));
    int8_t *y = (int8_t *)(model->sdram + (d->y - TN_MODEL_BASE));
    uint32_t lut[256];
    memcpy(lut, model->sdram + (d->weights - TN_MODEL_BASE), sizeof lut);
    for (unsigned i = 0; i < 256; ++i)
        if (lut[i] > (1u << 20)) lut[i] = 1u << 20;
    unsigned words = d->win * (d->cin / 4);
    r->read_words += 256 + 3 * words;
    r->write_words += words;
    for (unsigned row = 0; row < d->win; ++row, x += d->cin, y += d->cin) {
        int maximum = -128;
        uint32_t sum = 0;
        for (unsigned i = 0; i < d->cin; ++i)
            if (x[i] > maximum) maximum = x[i];
        for (unsigned i = 0; i < d->cin; ++i) sum += lut[maximum - x[i]];
        for (unsigned i = 0; i < d->cin; ++i) {
            uint32_t code = sum ? (128 * lut[maximum - x[i]] + sum / 2) / sum : 0;
            y[i] = (int8_t)(code > 127 ? 127 : code);
        }
    }
}

static int execute_descriptor(void *context, uint32_t index, const tn_op_desc *desc) {
    run_context *run = (run_context *)context;
    int err;
    /* Only the historical probe compiles the v2 decoder with the P7 engine. */
#ifdef TN2_REPLAY_P7
    const int replay_p7 = 1;
#else
    const int replay_p7 = 0;
#endif
    tn_op_desc layout = *desc;
    unsigned op = desc->cmd & 255u;
    int dynamic_pw = !replay_p7 && op == TN_PW && desc->rhs_shift == 0x4d4d;
    if (dynamic_pw) {
        /* Check K*N against one scratch slot with the existing validator.
         * Preserve malformed-address error priority before substituting D4. */
        if (desc->weights >= TN_MODEL_BASE && desc->weights - TN_MODEL_BASE < TN_MODEL_BYTES &&
            !(desc->weights & 3u))
            layout.weights = TN_A - TN_YOLO_SLOT_BYTES;
        err = tn_model_check(&layout);
        if (err) return err;
        if ((desc->cmd & 0xff00u) || desc->weights < TN_YOLO_SCRATCH ||
            desc->weights % TN_YOLO_SLOT_BYTES || desc->weights == desc->x || desc->weights == desc->y)
            return TN_MODEL_EXEC;
        err = pointwise(run->model, desc, run->result);
    } else if (!replay_p7 && op == TN_SOFTMAX && desc->rhs_shift == 0x534d) {
        layout.cmd = (desc->cmd & ~255u) | TN_LUT;
        err = tn_model_check(&layout);
        if (err) return err;
        if (desc->hin != 1 || desc->zy || desc->weights > TN_A - 1024u ||
            desc->lhs_mul || desc->lhs_shift || desc->rhs_mul)
            return TN_MODEL_EXEC;
        row_softmax(run->model, desc, run->result);
    } else if (!replay_p7 && (op == TN_PW || op == TN_DW) && (desc->cmd & TN_F_SILU) &&
        !(desc->cmd & (TN_F_ADD | TN_F_VIEW)) && desc->rhs_shift == 0x004c5554u) {
        /* Quantize and clip first. The lookup uses the literal int8 bit pattern. */
        tn_op_desc plain = *desc;
        err = tn_model_check(desc);
        if (err) return err;
        if (desc->rhs < TN_MODEL_BASE || desc->rhs > TN_A - 256u || (desc->rhs & 3))
            return TN_MODEL_EXEC;
        plain.cmd &= ~TN_F_SILU;
        if (op == TN_PW) {
            err = pointwise(run->model, &plain, run->result);
        } else {
            tn_model_result step;
            err = tn_model_step_config(run->model, &plain, &step, &config);
            run->result->read_words += step.read_words;
            run->result->write_words += step.write_words;
        }
        if (err) return err;
        const uint8_t *table = run->model->sdram + (desc->rhs - TN_MODEL_BASE);
        uint8_t *y = run->model->sdram + (desc->y - TN_MODEL_BASE);
        for (unsigned i = 0; i < (unsigned)desc->hout * desc->wout * desc->cout; ++i)
            y[i] = table[y[i]];
        run->result->read_words += 64;
    } else if (!replay_p7 && desc->cmd == (TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_F_WINDOW | TN_DW) &&
        desc->reserved == 0 && desc->rhs_shift == 0x0050524cu) {
        err = prelu(run->model, desc, run->result);
    } else if (!replay_p7 && (desc->cmd & 255u) == TN_GAP &&
        desc->rhs_shift == 0x00524544u && (desc->lhs_mul & 0xffffu)) {
        err = reduction(run->model, desc, run->result);
    } else if (!replay_p7 && (desc->cmd & 255u) == TN_PW && !(desc->cmd & (TN_F_ADD | TN_F_VIEW | TN_F_SILU))) {
        err = tn_model_check(desc);
        if (err) return err;
        err = pointwise(run->model, desc, run->result);
    } else {
        tn_model_result step;
        err = replay_p7 ? tn_model_step(run->model, desc, &step) :
                          tn_model_step_config(run->model, desc, &step, &config);
        run->result->read_words += step.read_words;
        run->result->write_words += step.write_words;
    }
    if (err || !run->trace) return err;

    /* A view's trace spans the entire parent, including untouched channels. */
    tn_model_sizes sizes;
    if (!replay_p7) tn_model_add16_layout(&layout);
    err = tn_model_layout(&layout, &sizes);
    if (err) return err;
    uint32_t offset = tn_tensor_base(desc, desc->y) - TN_MODEL_BASE;
    const int8_t *data = (const int8_t *)(run->model->sdram + offset);
    return run->trace(run->user, index, desc, data, sizes.y) ? TN_MODEL_TRACE_ERROR : TN_MODEL_OK;
}

int tn2_model_run(const tn_model *model, uint32_t list, uint32_t words,
                  tn_model_result *result, tn_model_trace trace, void *user) {
    if (!result) return TN_MODEL_INVALID;
    memset(result, 0, sizeof *result);
    if (!model || !model->sdram || model->bytes < TN_MODEL_BYTES) return TN_MODEL_INVALID;

    uint32_t count = 0;
    int err = TN_MODEL_LIST;
    if (list >= TN_LIST && list < TN_YOLO_SCRATCH && !(list % TN_LIST_ALIGN) &&
        words && words <= (TN_YOLO_SCRATCH - list) / sizeof(uint32_t)) {
        run_context run = {model, result, trace, user};
        const uint8_t *stream = model->sdram + (list - TN_MODEL_BASE);
        err = walk(stream, words, execute_descriptor, &run, &count);
    }
    result->index = err ? count : count - 1;
    if (err >= 0) result->status = err ? 4u | ((uint32_t)err << 8) : 2u;
    return err;
}
