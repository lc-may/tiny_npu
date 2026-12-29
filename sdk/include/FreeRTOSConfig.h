#pragma once
#define configCPU_CLOCK_HZ                      27000000UL
#define configTICK_RATE_HZ                      100
#define configUSE_PREEMPTION                    1
#define configMAX_PRIORITIES                    4
#define configMINIMAL_STACK_SIZE                160
#define configISR_STACK_SIZE_WORDS              256
#define configMAX_TASK_NAME_LEN                 12
#define configUSE_16_BIT_TICKS                  0
#define configUSE_IDLE_HOOK                     0
#define configUSE_TICK_HOOK                     0
#define configUSE_TIMERS                        0
#define configSUPPORT_STATIC_ALLOCATION         1
#define configSUPPORT_DYNAMIC_ALLOCATION        0
#define configKERNEL_PROVIDED_STATIC_MEMORY     1
#define configMTIME_BASE_ADDRESS                0x40003000UL
#define configMTIMECMP_BASE_ADDRESS             0x40003008UL
#define configCHECK_FOR_STACK_OVERFLOW          2
#define INCLUDE_vTaskDelay                      1
#define INCLUDE_vTaskSuspend                    1
#define configASSERT(x) do { if (!(x)) board_panic(); } while (0)
#ifndef __ASSEMBLER__
void board_panic(void) __attribute__((noreturn));
#endif
