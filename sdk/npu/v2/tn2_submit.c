#include "tn2_submit.h"
#include "soc_map.h"

#define CSR(offset) (*(volatile uint32_t *)(TN_BASE + (offset)))

int tn2_submit(uint32_t list, uint32_t words) {
    if (list < TN_LIST || list >= TN_YOLO_SCRATCH || list % TN_LIST_ALIGN ||
        !words || words > (TN_YOLO_SCRATCH - list) / sizeof(uint32_t))
        return TN_INVALID;
    if (CSR(0x2c) != 0x544e0200u) return TN_VERSION;
    if (CSR(4) & 1) return TN_BUSY;
    CSR(8) = list;
    CSR(12) = words;
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
    CSR(0) = 1;
    __asm__ volatile ("fence iorw, iorw" ::: "memory");
    return TN_OK;
}
