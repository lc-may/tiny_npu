.section .text.start,"ax"
    .global _start
_start:
    csrci mstatus, 8
    csrw mie, zero
    .option push
    .option norelax
    la gp, __global_pointer$
    .option pop
    la sp, _stack_top
    la t0, vectors
    ori t0,t0,1
    csrw mtvec,t0
    la t0, _sidata
    la t1, _sdata
    la t2, _edata
    beq t0,t1,2f
1:  bgeu t1,t2,2f
    lw t3,0(t0)
    sw t3,0(t1)
    addi t1,t1,4
    addi t0,t0,4
    j 1b
2:  la t1,_sbss
    la t2,_ebss
3:  bgeu t1,t2,4f
    sw zero,0(t1)
    addi t1,t1,4
    j 3b
4:  call main
    j board_panic

    /* Ibex always uses vectored traps. Slot 0 handles ECALL, slot 7 MTIME. */
    .section .app_vectors,"ax"
    .option norvc
    .balign 256
vectors:
    .rept 32
    j freertos_risc_v_trap_handler
    .endr
