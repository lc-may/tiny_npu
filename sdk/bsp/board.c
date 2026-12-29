#include "board.h"
#include "soc_map.h"
#include "FreeRTOS.h"
#include "task.h"

#define REG(a) (*(volatile uint32_t *)(uintptr_t)(a))
void board_init(void) {
    REG(UART_BASE + 12) = 234;
    REG(UART_BASE + 8) = 3; // polling TX and RX
    REG(GPIO_BASE + 8) = 63;
    REG(TIMER_BASE + 16) = 1; // MTIME runs at the system clock
}
void led_write(unsigned mask) { REG(GPIO_BASE) = ~mask & 63; }
void uart_putc(char c) {
    while (!(REG(UART_BASE + 4) & 2)) {}
    REG(UART_BASE) = (uint8_t)c;
}
void uart_puts(const char *s) { while (*s) uart_putc(*s++); }
int uart_getc(void) {
    if (!(REG(UART_BASE + 4) & 1)) return -1;
    return REG(UART_BASE) & 255;
}
void board_panic(void) {
    __asm__ volatile ("csrci mstatus, 8");
    led_write(63);
    uart_puts("PANIC\r\n");
    for (;;) {}
}
void vApplicationStackOverflowHook(TaskHandle_t t, char *name) {
    (void)t; (void)name;
    board_panic();
}
