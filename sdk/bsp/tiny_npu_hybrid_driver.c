#include "tiny_npu_hybrid.h"
#include "soc_map.h"

_Static_assert(TN_HYBRID_SDRAM_BASE == SDRAM_BASE && TN_HYBRID_SDRAM_SIZE == SDRAM_SIZE,
               "hybrid runtime SDRAM map must match the SoC");

static uint32_t driver_ticks(void *context) {
    (void)context;
    return *(volatile uint32_t *)TIMER_BASE;
}

static void driver_fence(void *context) {
    (void)context;
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
}

static int driver_run_npu(void *context, uint32_t address, uint32_t count,
                          uint32_t timeout_ticks, tn_report *report) {
    (void)context;
    int rc = tn_submit(address, count);
    if (!rc) rc = tn_wait(timeout_ticks, report);
    if (rc) return rc;
    uint64_t cycles = (uint64_t)report->fetch_clocks + report->exec_clocks + count;
    if (report->status != 2u || report->index != count - 1u ||
        report->clock_hz != 54000000u || cycles != report->clocks) return TN_FAILED;
    return TN_OK;
}

int tn_hybrid_run(uint32_t timeout_ticks, tn_hybrid_report *report) {
    tn_hybrid_report empty = {0};
    if (report) *report = empty;
    if (!timeout_ticks) return TN_INVALID;
    /* A previous timeout can leave the NPU writing SDRAM. The caller may
     * resume only after it becomes idle, even for a CPU-only new plan. */
    if (tn_poll(0) == TN_PENDING) return TN_BUSY;
    const tn_hybrid_backend backend = {
        .context = 0,
        .run_npu = driver_run_npu,
        .ticks = driver_ticks,
        .fence = driver_fence,
        .observe = 0
    };
    driver_fence(0);
    return tn_hybrid_execute((uint8_t *)SDRAM_BASE, &backend, timeout_ticks, report);
}
