#pragma once
#include "tiny_npu_ops.h"

// Single producer. A task owns its list and all tensor buffers until
// completion. Software timeout alone does not revoke DMA ownership.
enum tn_rc { TN_OK=0, TN_PENDING=1, TN_BUSY=-1, TN_INVALID=-2,
             TN_FAILED=-3, TN_TIMEOUT=-4, TN_VERSION=-5 };
typedef struct {
    uint32_t status, index, clocks, fetch_clocks, exec_clocks;
    uint32_t read_words, write_words, clock_hz;
} tn_report;

int tn_submit(uint32_t list_addr, uint32_t count);
int tn_poll(tn_report *report);
// Timeout is in CPU timer ticks. NPU counters run at report->clock_hz.
int tn_wait(uint32_t timeout_clocks, tn_report *report);

/* Spatial halo tiling for 3x3 RGB, DW and DENSE3 (P2 for wide DENSE3).
 * full holds the complete input/output shape and SAME padding. X/Y must
 * lie outside A, B, the descriptor list and both parameter records.
 * A/B are private tile buffers. The caller owns all buffers until return.
 * tile_h/w are output tile sizes. The CPU packs/stitches in SDRAM; the
 * NPU reads shared resident weights. Report counters sum all tile runs.
 * report.index is the zero-based tile index, including a failed tile.
 */
int tn_conv3_tiled(const tn_op_desc *full, unsigned tile_h, unsigned tile_w,
                   uint32_t timeout_clocks, tn_report *report);
