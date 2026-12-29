/* Runs entirely from SRAM. Destructive to the full optional 8 MiB SDRAM. */
#include "board.h"
#include "soc_map.h"

static volatile uint32_t *const mem = (volatile uint32_t *)SDRAM_BASE;
#define NOW (*(volatile uint32_t *)TIMER_BASE)
#define WORDS (SDRAM_SIZE / 4u)

static void hex(uint32_t v) {
    for (int shift = 28; shift >= 0; shift -= 4)
        uart_putc("0123456789abcdef"[(v >> shift) & 15]);
}
static void check(uint32_t i, uint32_t expected) {
    uint32_t got = mem[i];
    if (got != expected) {
        uart_puts("FAIL addr="); hex(SDRAM_BASE + 4*i);
        uart_puts(" expected="); hex(expected);
        uart_puts(" got="); hex(got); uart_puts("\r\n");
        board_panic();
    }
}
static void report(const char *name, uint32_t value) {
    uart_puts(name); hex(value); uart_puts("\r\n");
}
int main(void) {
    board_init();
    uart_puts("SDRAM 8 MiB\r\n");
    volatile uint8_t *bytes = (volatile uint8_t *)mem;
    volatile uint16_t *halves = (volatile uint16_t *)mem;
    mem[0] = 0x01234567;
    check(0, 0x01234567);
    for (unsigned i = 0; i < 4; ++i) {
        bytes[i] = 0xf0 + i;
        if (bytes[i] != 0xf0 + i) board_panic();
    }
    check(0, 0xf3f2f1f0);
    halves[1] = 0xcafe;
    check(0, 0xcafef1f0);
    halves[0] = 0xabcd;
    check(0, 0xcafeabcd);
    if (halves[1] != 0xcafe || halves[0] != 0xabcd) board_panic();
    uart_puts("DQM OK\r\n");
    for (unsigned pass = 0; pass < 2; ++pass) {
        const uint32_t seed = pass ? 0x5aa55aa5u : 0xa55aa55au;
        led_write(1u << pass);
        for (uint32_t i = 0; i < WORDS; ++i)
            mem[i] = (i * 0x9e3779b9u) ^ seed;
        uint32_t t = NOW;
        while ((uint32_t)(NOW - t) < 2700000u) {}  /* 100 ms idle */
        for (uint32_t i = 0; i < WORDS; ++i)
            check(i, (i * 0x9e3779b9u) ^ seed);
        uart_puts("PATTERN OK\r\n");
    }
    // MTIME deltas for simple CPU loops, including instruction fetch and loop overhead.
    uint32_t t = NOW;
    for (unsigned i = 0; i < 65536; ++i) mem[i] = i;
    report("WR_256KiB_CYC_HEX=", NOW - t);
    uint32_t sum = 0;
    t = NOW;
    for (unsigned i = 0; i < 65536; ++i) sum += mem[i];
    report("RD_256KiB_CYC_HEX=", NOW - t);
    if (sum != 0x7fff8000u) board_panic();
    led_write(0x15);
    uart_puts("SDRAM PASS\r\n");
    for (;;) {}
}
