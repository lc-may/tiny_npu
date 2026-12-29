#pragma once
#include <stdint.h>
void board_init(void);
void led_write(unsigned mask); /* bit 0..5: 1 = on */
void uart_putc(char c);
void uart_puts(const char *s);
int uart_getc(void); /* -1 when empty */
void board_panic(void) __attribute__((noreturn));
