#pragma once
/* TinyNPU v1 functional model. No MMIO, heap, global state or filesystem.
 * The caller owns a little-endian 8 MiB SDRAM image for the entire run. */
#include "tiny_npu_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TN_MODEL_BASE  0x30000000u
#define TN_MODEL_BYTES 0x00800000u

/* TN_MODEL_P6 matches the current RTL, including P7 compiler output.
 * Earlier profiles describe archived command and DMA behavior for replay. */
typedef enum {
    TN_MODEL_BASELINE, TN_MODEL_YOLO, TN_MODEL_SILU, TN_MODEL_POOL,
    TN_MODEL_DW5, TN_MODEL_LUT, TN_MODEL_MUL, TN_MODEL_P1_FULL,
    TN_MODEL_P2_DENSE, TN_MODEL_P2_REUSE, TN_MODEL_FULL_PIPE, TN_MODEL_P0_TILE,
    TN_MODEL_P2_WINDOW, TN_MODEL_P3_STREAM, TN_MODEL_P4_DENSE, TN_MODEL_P5,
    TN_MODEL_P6
} tn_model_profile;

typedef struct {
    uint8_t *sdram;
    size_t bytes;
    tn_model_profile profile;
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
int tn_model_check(tn_model_profile profile, const tn_op_desc *d);

/* Required byte spans including padding. X and Y spans start at
 * tn_tensor_base(d, address) and cover the whole parent for TN_F_VIEW. */
typedef struct {
    uint32_t x, rhs, y, weights, qparams;
} tn_model_sizes;
int tn_model_layout(tn_model_profile profile, const tn_op_desc *d, tn_model_sizes *sizes);

/* Return 0 on success, the RTL error code on rejection, or a negative host
 * error. Result is required. Counters exclude descriptor fetch as on FPGA. */
int tn_model_step(const tn_model *model, const tn_op_desc *d, tn_model_result *result);
int tn_model_run(const tn_model *model, uint32_t list, uint32_t count,
                 tn_model_result *result, tn_model_trace trace, void *user);

#ifdef __cplusplus
}
#endif
