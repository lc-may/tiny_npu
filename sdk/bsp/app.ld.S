OUTPUT_ARCH("riscv")
ENTRY(_start)
MEMORY {
    RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 28K
#ifdef XIP
    FLASH (rx) : ORIGIN = 0x10000100, LENGTH = 0x3fff00
#define CODE FLASH
#else
#define CODE RAM
#endif
}
SECTIONS {
    .text : {
        KEEP(*(.text.start))
        . = ALIGN(256);
        KEEP(*(.app_vectors))
        *(.text .text.*)
        *(.rodata .rodata.* .srodata .srodata.*)
        . = ALIGN(4);
    } > CODE
    .data : {
        _sdata = .;
        *(.data .data.* .sdata .sdata.*)
        . = ALIGN(4);
        _edata = .;
    } > RAM
#ifdef XIP
    AT > FLASH
#endif
    _sidata = LOADADDR(.data);
    .bss (NOLOAD) : {
        . = ALIGN(16);
        _sbss = .;
        *(.bss .bss.* .sbss .sbss.* COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > RAM
    _stack_top = ORIGIN(RAM) + LENGTH(RAM);
    __global_pointer$ = _sdata + 0x800;
    ASSERT(_ebss + 1024 <= _stack_top, "No room for main stack")
}
