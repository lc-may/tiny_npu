#include "tiny_npu.h"
#include "soc_map.h"

#define CSR(offset) (*(volatile uint32_t *)(TN_BASE + (offset)))
#define MTIME_LO (*(volatile uint32_t *)TIMER_BASE)
static inline void tn_fence(void) { __asm__ volatile ("fence iorw, iorw" ::: "memory"); }

int tn_submit(uint32_t addr, uint32_t count) {
    if ((addr & (TN_LIST_ALIGN-1u)) || addr<TN_LIST || addr>=SDRAM_BASE+SDRAM_SIZE ||
        !count || count>(SDRAM_BASE+SDRAM_SIZE-addr)/sizeof(tn_op_desc))
        return TN_INVALID;
    if (CSR(0x2c)!=0x544e0101u) return TN_VERSION;
    if (CSR(4)&1) return TN_BUSY;
    CSR(8)=addr;
    CSR(12)=count;
    tn_fence();
    CSR(0)=1;
    tn_fence();
    return TN_OK;
}

static void snapshot(tn_report *r,uint32_t s) {
    if (!r) return;
    r->status=s; r->index=CSR(16);
    r->clocks=CSR(24); r->fetch_clocks=CSR(28); r->exec_clocks=CSR(32);
    r->read_words=CSR(36); r->write_words=CSR(40);
    r->clock_hz=CSR(48);
    if (!r->clock_hz) r->clock_hz=27000000u; // first, single-clock image
}
int tn_poll(tn_report *r) {
    uint32_t s=CSR(4);
    if (s&1) return TN_PENDING;
    tn_fence();
    snapshot(r,s);
    return (s&4) ? TN_FAILED : (s&2) ? TN_OK : TN_INVALID;
}
int tn_wait(uint32_t timeout_clocks, tn_report *r) {
    uint32_t start=MTIME_LO;
    for (;;) {
        int rc=tn_poll(r);
        if (rc!=TN_PENDING) return rc;
        if ((uint32_t)(MTIME_LO-start)>=timeout_clocks) {
            snapshot(r,CSR(4));
            return TN_TIMEOUT;
        }
    }
}
