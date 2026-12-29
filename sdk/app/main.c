#include "board.h"
#include "FreeRTOS.h"
#include "task.h"

static StaticTask_t tasks[2];
static StackType_t stacks[2][256];
static volatile unsigned steps;

static void heartbeat(void *arg) {
    (void)arg;
    unsigned i = 0;
    for (;;) {
        led_write(1U << i);
        i = (i + 1) % 6;
        steps++;
        vTaskDelay(pdMS_TO_TICKS(250));
    }
}

static void console(void *arg) {
    (void)arg;
    uart_puts("FreeRTOS " tskKERNEL_VERSION_NUMBER " " SDK_TARGET "\r\n");
    unsigned last = steps;
    for (;;) {
        int c = uart_getc();
        if (c >= 0) uart_putc((char)c);
        if (steps - last >= 4) {
            last = steps;
            uart_puts("tick\r\n");
        }
    }
}

int main(void) {
    board_init();
#ifdef TN_BOARD_TEST
    extern void tn_board_test(void);
    tn_board_test();
#endif
    if (!xTaskCreateStatic(heartbeat, "LED", 256, NULL, 2, stacks[0], &tasks[0]) ||
        !xTaskCreateStatic(console, "UART", 256, NULL, 1, stacks[1], &tasks[1])) {
        board_panic();
    }
    vTaskStartScheduler();
    board_panic();
}
