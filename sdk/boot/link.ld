/* ==============================================================================
 * Linker Script for Tang Nano 20K lowRISC Ibex SoC
 * Target: RISC-V RV32I / RV32IMC (Bare-metal)
 * ============================================================================== */

OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    /* Instruction ROM / Flash Bootloader (32 KB) */
    ROM (rx)  : ORIGIN = 0x00000000, LENGTH = 32K

    /* The ROM firmware (and its bootloader) keeps .data, .bss, and the stack in the
     * top 4 KB of SRAM. The lower 28 KB are free for an application the bootloader
     * loads; see docs/memory_map.md, "Tata letak SRAM". */
    RAM (rwx) : ORIGIN = 0x20007000, LENGTH = 4K
}

SECTIONS
{
    /* Code and read-only data stored in ROM */
    .text :
    {
        KEEP(*(.vectors))   /* Trap vectors at 0x00, reset entry at 0x80 */
        KEEP(*(.text.init)) /* _start */
        *(.text)
        *(.text.*)
        . = ALIGN(4);
        _etext = .;
    } > ROM

    .rodata :
    {
        . = ALIGN(4);
        *(.rodata)
        *(.rodata.*)
        *(.srodata)
        *(.srodata.*)
        . = ALIGN(4);
    } > ROM

    /* Initialized data copied from ROM to RAM at startup */
    _sidata = LOADADDR(.data);

    .data :
    {
        . = ALIGN(4);
        _sdata = .;
        *(.data)
        *(.data.*)
        *(.sdata)
        *(.sdata.*)
        . = ALIGN(4);
        _edata = .;
    } > RAM AT > ROM

    /* Zero-initialized BSS section in RAM */
    .bss :
    {
        . = ALIGN(4);
        _sbss = .;
        *(.bss)
        *(.bss.*)
        *(.sbss)
        *(.sbss.*)
        *(COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > RAM

    /* Stack after .bss, inside the 4 KB */
    .stack (NOLOAD) :
    {
        . = ALIGN(8);
        _stack_bottom = .;
        . = . + 2K; /* 2 KB stack size */
        . = ALIGN(8);
        _stack_top = .;
    } > RAM

    /* Global pointer and heap symbols */
    __global_pointer$ = MIN(_sdata + 0x800, MAX(_sdata + 0x800, _ebss - 0x800));
    _end = .;
    PROVIDE(end = .);
}
