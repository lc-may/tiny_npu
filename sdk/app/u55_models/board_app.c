/* U55 model runtime application, using the compatible YOLO1 UART protocol.
 * SRAM-only stop-and-wait binary transfer.
 * Offsets are relative to SDRAM. No flash or peripheral access via packets.
 * The host supplies the image, packed weights and command list only. */
#include "tiny_npu.h"
#include "tiny_npu_hybrid.h"
#ifdef TN_V2
#include "tn2_submit.h"
#define IMAGE_END TN_B  /* Full 1.25 MiB A slot, exclusive of B. */
#else
#define IMAGE_END (TN_A + 224u*224u*4u)
#endif
#include "board.h"
#include "soc_map.h"
#define NOW (*(volatile uint32_t *)TIMER_BASE)
#define DIV (*(volatile uint32_t *)(UART_BASE+12))
#define TX_READY (*(volatile uint32_t *)(UART_BASE+4)&2)
static uint32_t lut[256];

static unsigned receive(void) {
    int c;
    while ((c=uart_getc())<0) {}
    return (unsigned)c;
}
static uint32_t get32(void) {
    uint32_t v=0;
    for (unsigned i=0;i<32;i+=8) v|=receive()<<i;
    return v;
}
static void put32(uint32_t v) {
    for (unsigned i=0;i<32;i+=8) uart_putc((char)(v>>i));
}
static uint32_t crc(volatile uint32_t *p, unsigned words) {
    uint32_t c=~0u;
    while (words--) {
        uint32_t v=*p++;
        for (int i=0;i<4;i++,v>>=8) c=(c>>8)^lut[(c^v)&255];
    }
    return ~c;
}
static void delay(void) {
    unsigned t=NOW;
    while (NOW-t<2700000u) {}
}

void tn_board_test(void) {
    for (unsigned i=0;i<256;i++) {
        unsigned v=i;
        for (int j=0;j<8;j++) v=(v>>1)^((v&1) ? 0xedb88320u : 0u);
        lut[i]=v;
    }
#ifdef TN_V2
    uart_puts("TNV2\n");
#else
    uart_puts("YOLO1\n");
#endif
    unsigned sync=receive();
    if (sync=='F') { DIV=53; delay(); } // 27 MHz / (53+1) = 500 kbaud
    else if (sync!='S') board_panic();
    uart_putc('Y');
    for (;;) {
        unsigned cmd=receive();
        if (cmd=='Q') {
            while (!TX_READY) {}
            DIV=234; delay(); return;
        }
#ifdef TN_V2
        if (cmd=='V') {
            tn_report r={0};
            unsigned words=get32();
            unsigned start=NOW;
            int rc=tn2_submit(TN_LIST,words);
            if (!rc) rc=tn_wait(270000000u,&r);
#else
        if (cmd=='P') {
            // Run the same list one descriptor at a time, retaining all
            // feature slots. UART and CPU waits are outside NPU cycles.
            unsigned count=get32();
            if (!count || count>1024) board_panic();
            for (unsigned i=0; i<count; ++i) {
                tn_report r={0};
                if (tn_submit(TN_LIST+i*sizeof(tn_op_desc),1) ||
                    tn_wait(270000000u,&r) || r.status!=2 || r.index ||
                    r.clock_hz!=54000000u) board_panic();
                put32(i); put32(r.clocks); put32(r.fetch_clocks); put32(r.exec_clocks);
                put32(r.read_words); put32(r.write_words);
            }
            continue;
        }
        if (cmd=='H') {
            // TNHY-v1 plan and its contiguous NPU descriptors occupy TN_LIST.
            unsigned length=get32();
            const volatile tn_hybrid_header *plan=(const volatile tn_hybrid_header *)TN_LIST;
            tn_hybrid_report r={0};
            int rc=TN_INVALID;
            if (length>=sizeof *plan && length<=TN_YOLO_SCRATCH-TN_LIST && plan->total_bytes==length)
                rc=tn_hybrid_run(270000000u,&r);
            put32((uint32_t)rc); put32(r.stages_completed); put32(r.stage_index);
            put32(r.npu_commands); put32(r.cpu_stages); put32(r.npu.status);
            put32(r.npu.clocks); put32(r.npu.fetch_clocks); put32(r.npu.exec_clocks);
            put32(r.npu.read_words); put32(r.npu.write_words); put32(r.npu.clock_hz);
            put32(r.cpu_kernel_ticks); put32(r.total_ticks);
            if (rc) board_panic();
            continue;
        }
        if (cmd=='R' || cmd=='T') {
            tn_report r={0};
            unsigned count=get32();
            unsigned start=NOW;
            int rc;
            if (cmd=='T') {
                unsigned width=get32();
                const tn_op_desc *full=(const tn_op_desc *)TN_LIST;
                rc=tn_conv3_tiled(full,count,width,270000000u,&r);
            } else {
                if (!count || count>1024) board_panic();
                rc=tn_submit(TN_LIST,count);
                if (!rc) rc=tn_wait(270000000u,&r);
            }
#endif
            unsigned ticks=NOW-start;
            put32((uint32_t)rc); put32(r.status); put32(r.index);
            put32(r.clocks); put32(r.fetch_clocks); put32(r.exec_clocks);
            put32(r.read_words); put32(r.write_words); put32(r.clock_hz); put32(ticks);
#ifdef TN_V2
            // A rejected command is observable and leaves the next task usable.
            if (rc && rc!=TN_FAILED) board_panic();
#else
            if (rc) board_panic();
#endif
            continue;
        }
        unsigned off=get32(), len=get32();
        if ((off|len)&3 || !len || len>SDRAM_SIZE || off>SDRAM_SIZE-len) board_panic();
        volatile uint32_t *p=(volatile uint32_t *)(SDRAM_BASE+off);
        unsigned words=len/4;
        if (cmd=='W') {
            if (off+len>IMAGE_END-SDRAM_BASE &&
                !(off==TN_C-SDRAM_BASE && len<=TN_YOLO_SLOT_BYTES) &&
                !(off>=TN_PARAM2-SDRAM_BASE && off+len<=TN_LIST-SDRAM_BASE) &&
                !(off>=TN_LIST-SDRAM_BASE && off+len<=TN_YOLO_SCRATCH-SDRAM_BASE)) board_panic();
            uart_putc('A');
            for (unsigned i=0;i<words;i++) p[i]=get32();
        } else if (cmd=='D') {
            for (unsigned i=0;i<words;i++) put32(p[i]);
        } else if (cmd!='C') board_panic();
        put32(crc(p,words));
    }
}
