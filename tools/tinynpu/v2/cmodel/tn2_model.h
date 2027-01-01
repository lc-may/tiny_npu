#pragma once
/* TinyNPU v2.0 command stream on the 1024-word bank configuration.
 * MAC channel qparams accept shift 0..31 (single rounding) and 32..63
 * (Q31 round-high, then divide by 2^(shift & 31) with ties away from zero).
 * Descriptor scales keep their original 0..31 shift range. Little endian. */
#include "tn_model.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    TN2_MAX_WORDS = (TN_YOLO_SCRATCH - TN_LIST) / sizeof(uint32_t),
    TN2_MAX_LAUNCHES = (TN_YOLO_SCRATCH - TN_LIST) / sizeof(tn_op_desc)
};

/* Decode syntax and opcode fields only. Output and input must not overlap.
 * Capacity is measured in descriptors. On any stream or capacity error
 * *count is the number of complete descriptors already written to out. */
int tn2_decode(const uint32_t *stream, uint32_t words, tn_op_desc *out,
               uint32_t capacity, uint32_t *count);

/* Read words from the 64-byte-aligned SDRAM list address. Each LAUNCH
 * executes immediately. A later stream error preserves previous writes.
 * Trace indices count launches. DMA counters exclude stream fetches. */
int tn2_model_run(const tn_model *model, uint32_t list, uint32_t words,
                  tn_model_result *result, tn_model_trace trace, void *user);

#ifdef __cplusplus
}
#endif
