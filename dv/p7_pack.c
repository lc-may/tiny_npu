/* Standalone SRAM firmware for the 49x10 INT8 KWS packing comparison.
 * Both paths read 122 aligned words and the final halfword from SDRAM.
 * Each writes all lanes of every output word. P6 fillers and P7 spatial
 * padding use the same quantized zero as the five archived fixtures.
 */
#include <stdint.h>
#include "p7_pack_vectors.h"

#ifdef PACK_HOST
#include <stdio.h>
#include <stdlib.h>
static uint32_t source[123], destination[491];
static void board_init(void) {}
static void board_panic(void) { exit(1); }
static void uart_putc(char c) { putchar(c); }
static void uart_puts(const char *s) { fputs(s, stdout); }
static uint32_t ticks(void) { return 0; }
#else
#include "board.h"
#include "soc_map.h"
#include "tiny_npu_ops.h"
#define source ((volatile uint32_t *)TN_B)
#define destination ((volatile uint32_t *)TN_A)
static inline uint32_t ticks(void) {
    __asm__ volatile("fence iorw, iorw" ::: "memory");
    return *(volatile uint32_t *)TIMER_BASE;
}
#endif

enum { ZERO = 83, TRIALS = 10 };
#define PAD (ZERO * 0x01010101u)

static __attribute__((noinline)) void rgbx(const volatile uint32_t *in, volatile uint32_t *out) {
    const uint32_t fill = PAD & 0xffffff00u;
    for (unsigned j = 0; j < 122; ++j) {
        uint32_t a = in[j];
        out[4*j]   = fill | (uint8_t)a;
        out[4*j+1] = fill | (uint8_t)(a >> 8);
        out[4*j+2] = fill | (uint8_t)(a >> 16);
        out[4*j+3] = fill | (a >> 24);
    }
    uint32_t tail = *(const volatile uint16_t *)(in + 122);
    out[488] = fill | (uint8_t)tail;
    out[489] = fill | (tail >> 8);
}

static inline void blocks(volatile uint32_t *out, uint32_t top, uint32_t bottom) {
    out[0] = (top & 65535u) | (bottom << 16);
    out[1] = (top >> 16) | (bottom & 0xffff0000u);
}

static __attribute__((noinline)) void mono(const volatile uint32_t *in, volatile uint32_t *out) {
    /* A B C D E contain two consecutive 10-byte rows. Pad left and right
     * by one. C straddles the row boundary. Pair adjacent rows and columns
     * in lane order top-left, top-right, bottom-left, bottom-right. */
    for (unsigned y = 0; y < 25; ++y) {
        uint32_t a = in[0], b = in[1], c, d, e;
        if (y < 24) {
            c = in[2];
            d = in[3];
            e = in[4];
            in += 5;
        } else {
            c = *(const volatile uint16_t *)(in + 2) | (PAD & 0xffff0000u);
            d = e = PAD;
        }
        blocks(out, (a << 8) | ZERO, (d << 24) | ((c >> 8) & 0xffff00u) | ZERO);
        blocks(out + 2, (b << 8) | (a >> 24), (e << 24) | (d >> 8));
        blocks(out + 4, (ZERO << 24) | ((c & 65535u) << 8) | (b >> 24),
               (ZERO << 24) | (e >> 8));
        out += 6;
    }
}

static void number(uint32_t x) {
    if (x >= 10) number(x/10);
    uart_putc((char)('0' + x%10));
}

static uint32_t measure(unsigned sample, unsigned p7) {
    const uint8_t *expected = p7 ? compact[sample] : expanded[sample];
    const unsigned bytes = p7 ? 600 : 1960;
    volatile uint8_t *dst = (volatile uint8_t *)destination;
    /* Poison every byte differently from its expected value, so a missing
     * store cannot pass simply because a previous trial had the right data. */
    for (unsigned j = 0; j < bytes; ++j) dst[j] = expected[j] ^ 255u;
    destination[bytes/4] = 0x5a5aa5a5u;
    uint32_t start = ticks();
    if (p7) mono(source, destination);
    else rgbx(source, destination);
    uint32_t elapsed = ticks() - start;
    for (unsigned j = 0; j < bytes; ++j)
        if (dst[j] != expected[j]) {
            uart_puts("PACK FAIL byte="); number(j); uart_puts("\r\n");
            board_panic();
        }
    if (destination[bytes/4] != 0x5a5aa5a5u) board_panic();
    return elapsed;
}

int main(void) {
    board_init();
    uart_puts("PACK1 hz=27000000 samples=5 trials=10\r\n");
    for (unsigned i = 0; i < 5; ++i) {
        volatile uint8_t *src = (volatile uint8_t *)source;
        for (unsigned j = 0; j < 490; ++j) src[j] = expanded[i][4*j];
        for (unsigned t = 0; t < TRIALS; ++t) {
            uint32_t time[2];
            unsigned first = (i + t) & 1;
            time[first] = measure(i, first);
            time[first ^ 1] = measure(i, first ^ 1);
            uart_puts("PACK sample="); number(i);
            uart_puts(" trial="); number(t);
            uart_puts(" first="); number(6 + first);
            uart_puts(" p6_ticks="); number(time[0]);
            uart_puts(" p7_ticks="); number(time[1]);
            uart_puts(" PASS\r\n");
        }
    }
    uart_puts("PACK PASS\r\n");
#ifdef PACK_HOST
    return 0;
#else
    for (;;) {}
#endif
}
