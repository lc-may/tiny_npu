# Execute after a real UART download at 0x20000000. Check that the
# v2 NPU registers are visible before faulting on the former XIP window.
.global _start
.option norvc
_start:
    li  t0, 0x40000000
    li  t1, 0x4000502c
    lw  t1, 0(t1)
    li  t2, 0x544e0200
    bne t1, t2, fail
    li  t1, 'R'
    sw  t1, 0(t0)
1:
    lw  t1, 4(t0)
    andi t1, t1, 2
    beqz t1, 1b
    li t1, ADDRESS
#if KIND == 0
    lw t2, 0(t1)
#elif KIND == 1
    sw t2, 0(t1)
#else
    jr t1
#endif
fail:
    li  t1, 'F'
    sw  t1, 0(t0)
2:
    j 2b
