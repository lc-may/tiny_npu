#pragma once

#include "tiny_npu.h"

#define TN_HYBRID_MAGIC       0x59484e54u /* little-endian "TNHY" */
#define TN_HYBRID_VERSION     1u
#define TN_HYBRID_F_PARAMS2   1u
#define TN_HYBRID_SDRAM_BASE  0x30000000u
#define TN_HYBRID_SDRAM_SIZE  0x00800000u

/* The header, CPU/stage records, and NPU descriptors occupy the command
 * slot [TN_LIST, TN_YOLO_SCRATCH). Every record is exactly 64 bytes.
 * NPU stage x/rhs give the first descriptor index and number of descriptors.
 * CPU records reuse the physical tensor fields of tn_op_desc. */
typedef struct {
    uint32_t magic, version, stage_count, npu_count;
    uint32_t desc_offset, total_bytes, flags;
    uint32_t reserved[9];
} tn_hybrid_header;

enum tn_hybrid_opcode {
    TN_HYBRID_NPU = 0,
    TN_HYBRID_RESIZE_LINEAR = 1,
    TN_HYBRID_RESIZE_NEAREST = 2,
    TN_HYBRID_PAD_CONSTANT = 3,
    TN_HYBRID_SUB = 4,
    TN_HYBRID_TRANSPOSE = 5,
    TN_HYBRID_MAXPOOL = 6,
    TN_HYBRID_AVGPOOL = 7,
    /* D12 = Kw | Kh<<8, D13 = Sw | Sh<<8; D9 padding uses zx.
     * Result lane order is [ky,kx,ic], cout=kh*kw*cin. */
    TN_HYBRID_IM2COL = 8
};

enum tn_hybrid_coordinate {
    TN_HYBRID_HALF_PIXEL = 0,
    TN_HYBRID_ALIGN_CORNERS = 1,
    TN_HYBRID_ASYMMETRIC = 2,
    TN_HYBRID_PYTORCH_HALF_PIXEL = 3
};

enum tn_hybrid_nearest {
    TN_HYBRID_FLOOR = 0,
    TN_HYBRID_CEIL = 1,
    TN_HYBRID_ROUND_PREFER_FLOOR = 2,
    TN_HYBRID_ROUND_PREFER_CEIL = 3
};

typedef struct {
    void *context;
    int (*run_npu)(void *, uint32_t addr, uint32_t count, uint32_t timeout_ticks,
                   tn_report *);
    uint32_t (*ticks)(void *);
    void (*fence)(void *);
    /* CPU stages only. The NPU callback owns any intermediate-command trace,
     * since an entire NPU segment may reuse tensor addresses before returning. */
    int (*observe)(void *, const tn_op_desc *, const uint8_t *sdram);
} tn_hybrid_backend;

typedef struct {
    uint32_t stage_index;       /* zero-based last attempted stage */
    uint32_t stages_completed;  /* successful CPU stages and NPU segments */
    uint32_t npu_commands;      /* successful NPU segments' descriptor counts */
    uint32_t cpu_stages;
    uint32_t cpu_kernel_ticks;
    uint32_t total_ticks;
    tn_report npu;             /* aggregate counters; index is the global NPU index */
} tn_hybrid_report;

#if defined(__cplusplus)
extern "C" {
#endif

/* sdram points to an accessible contiguous TN_HYBRID_SDRAM_SIZE byte region.
 * The plan must remain immutable and owned exclusively by the caller from
 * validation through execution, with no other active NPU/DMA user. This
 * preflight checks the on-wire plan and addresses; no tensor or weight data
 * need be loaded yet. */
int tn_hybrid_validate(const uint8_t *sdram);

/* timeout_ticks is the overall budget in backend timer ticks. With no ticks
 * callback, CPU timing is unavailable and timeout is passed to each NPU run.
 * A CPU kernel is checked at its stage boundary. NPU timeout never cancels
 * an in-flight DMA transaction. */
int tn_hybrid_execute(uint8_t *sdram, const tn_hybrid_backend *backend,
                      uint32_t timeout_ticks, tn_hybrid_report *report);

/* Target wrapper using the SDRAM physical window and the Ibex SDK driver. */
int tn_hybrid_run(uint32_t timeout_ticks, tn_hybrid_report *report);

#if defined(__cplusplus)
}
static_assert(sizeof(tn_hybrid_header) == 64, "hybrid header wire size");
#else
_Static_assert(sizeof(tn_hybrid_header) == 64, "hybrid header wire size");
#endif
