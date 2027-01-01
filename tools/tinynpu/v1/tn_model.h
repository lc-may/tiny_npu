#pragma once
/* TinyNPU P7 functional model for the v1 ISA. No MMIO, heap or global state.
 * The caller owns a little-endian 8 MiB SDRAM image for the entire run. */
#include "tiny_npu_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TN_MODEL_BASE  0x30000000u
#define TN_MODEL_BYTES 0x00800000u

typedef struct {
    uint8_t *sdram;
    size_t bytes;
} tn_model;

typedef struct {
    uint32_t status, index, read_words, write_words;
} tn_model_result;

enum tn_model_error {
    TN_MODEL_TRACE_ERROR = -2, TN_MODEL_INVALID = -1, TN_MODEL_OK = 0,
    TN_MODEL_LIST = 1, TN_MODEL_HEADER = 2, TN_MODEL_ADDRESS = 3, TN_MODEL_EXEC = 4
};

/* Called before the next command reuses a slot. Copy output to retain it.
 * For TN_F_VIEW this is the entire parent Y including unchanged channels.
 * A nonzero return stops the host run with TN_MODEL_TRACE_ERROR. */
typedef int (*tn_model_trace)(void *user, uint32_t index, const tn_op_desc *d,
                              const int8_t *output, size_t bytes);

/* Check header, addresses and geometry without reading memory. Qparams are
 * checked at execution, including physical padding lanes of the last OC4. */
int tn_model_check(const tn_op_desc *d);

/* Required byte spans including padding. X and Y spans start at
 * tn_tensor_base(d, address) and cover the whole parent for TN_F_VIEW. */
typedef struct {
    uint32_t x, rhs, y, weights, qparams;
} tn_model_sizes;
int tn_model_layout(const tn_op_desc *d, tn_model_sizes *sizes);

/* Normalize only the optional v2 ADD precision marker for P7 shape checks.
 * The original descriptor is used for arithmetic and passed to traces. */
static inline void tn_model_add16_layout(tn_op_desc *d) {
    unsigned op = d->cmd & 255u;
    if ((d->cmd & TN_F_ADD) || op == TN_ADD ||
        (op == TN_EW && (d->top & TN_EW_MODE_MASK) == TN_EW_ADD))
        d->rhs_shift &= ~32u;
}

/* Return 0 on success, the RTL error code on rejection, or a negative host
 * error. Result is required. Counters exclude descriptor fetch as on FPGA. */
int tn_model_step(const tn_model *model, const tn_op_desc *d, tn_model_result *result);
/* Shared execution core for stream frontends. Only per-channel MAC records
 * may select q31 via shift bit 5. The callback receives the bias-inclusive
 * accumulator before INT32 wrap, multiplier and low five bits of the shift.
 * tn_model_step and tn_model_run always use the original P7 configuration. */
typedef struct {
    unsigned bank_words, dense_reuse_cin;
    int32_t (*q31)(int64_t acc, uint32_t mul, unsigned shift);
} tn_model_config;
int tn_model_step_config(const tn_model *model, const tn_op_desc *d, tn_model_result *result,
                         const tn_model_config *config);
int tn_model_run(const tn_model *model, uint32_t list, uint32_t count,
                 tn_model_result *result, tn_model_trace trace, void *user);

#ifdef __cplusplus
}
#endif
