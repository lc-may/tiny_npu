CROSS ?= riscv64-unknown-elf-
CC := $(CROSS)gcc
K := ../third_party/FreeRTOS-Kernel
PORT := $(K)/portable/GCC/RISC-V
INCLUDE := -Iinclude -I$(K)/include -I$(PORT) -I$(PORT)/chip_specific_extensions/RISCV_MTIME_CLINT_no_extensions
COMMON_FLAGS := -march=rv32imc -mabi=ilp32 -mstrict-align -Os -ffreestanding -fno-builtin -nostdlib -nostartfiles -Wall -Wextra
CFLAGS := $(COMMON_FLAGS) -g -ffunction-sections -fdata-sections
SRC := bsp/start.S bsp/runtime.c bsp/board.c bsp/tiny_npu.c bsp/tiny_npu_tile.c bsp/tiny_npu_hybrid.c bsp/tiny_npu_hybrid_driver.c $(wildcard app/*.c) $(K)/tasks.c $(K)/list.c $(K)/queue.c $(PORT)/port.c $(PORT)/portASM.S
HDR := $(wildcard include/*.h app/*.h $(K)/include/*.h $(PORT)/*.h $(PORT)/chip_specific_extensions/RISCV_MTIME_CLINT_no_extensions/*.h)

.PHONY: all clean boot firmware spi_demo sim-images
all: boot out/sram.frame out/xip.img
out:
	mkdir -p out

# Each ROM configuration has its own ELF, binary and readmemh image.
SIM_ROMS := firmware_sim firmware_trap firmware_rom_fault firmware_spi_demo firmware_unmapped firmware_apb_fault
ROM_ELFS := $(addprefix out/,$(addsuffix .elf,boot boot_uart firmware $(SIM_ROMS)))
boot: out/boot.hex
firmware: out/firmware.hex
spi_demo: out/firmware_spi_demo.hex
sim-images: $(addprefix out/,$(addsuffix .hex,$(SIM_ROMS))) out/sram.hex out/sram.bin

out/boot.elf: ROM_DEFS := -DSDK_BOOT
out/boot_uart.elf: ROM_DEFS := -DSDK_UART_ONLY
out/firmware_sim.elf: ROM_DEFS := -DHEARTBEAT_BIT=12 -DSPI_LOOPBACK
out/firmware_trap.elf: ROM_DEFS := -DFORCE_MISALIGNED_STORE
out/firmware_rom_fault.elf: ROM_DEFS := -DFORCE_ROM_STORE
out/firmware_spi_demo.elf: ROM_DEFS := -DSPI_DEMO
out/firmware_unmapped.elf: ROM_DEFS := -DFORCE_UNMAPPED_STORE
out/firmware_apb_fault.elf: ROM_DEFS := -DFORCE_APB_SLVERR
$(ROM_ELFS): boot/crt0.S boot/main.c boot/link.ld include/soc_map.h Makefile | out
	$(CC) $(COMMON_FLAGS) -Iinclude $(ROM_DEFS) $(CFLAGS_EXTRA) -T boot/link.ld -o $@ boot/crt0.S boot/main.c
	$(CROSS)size $@

out/%.hex: out/%.bin
	od -An -tx4 -v -w4 $< | sed 's/ //g' > $@

# FreeRTOS applications and board tests.
out/xip.ld: DEFS=-DXIP
out/%.ld: bsp/app.ld.S Makefile | out
	$(CC) -E -P -x c $(DEFS) $< -o $@
out/%.elf: out/%.ld $(SRC) $(HDR) Makefile
	$(CC) $(CFLAGS) $(INCLUDE) -DSDK_TARGET='"$*"' -T $< -Wl,--gc-sections,-Map,out/$*.map $(SRC) -lgcc -o $@
	$(CROSS)size $@
out/%.bin: out/%.elf
	$(CROSS)objcopy -O binary $< $@
out/xip.img: out/xip.bin pack.py
	python3 pack.py $< $@
out/memtest.elf: out/memtest.ld tests/sdram.c $(filter-out app/%,$(SRC)) $(HDR) Makefile
	$(CC) $(CFLAGS) $(INCLUDE) -T $< -Wl,--gc-sections,-Map,out/memtest.map tests/sdram.c $(filter-out app/%,$(SRC)) -lgcc -o $@
	$(CROSS)size $@
VEC := ../work/npu_ops/vectors
out/npu_vectors.h: ../dv/npu_vectors.c ../evaluation/npu/operators/reference.c ../evaluation/npu/operators/program.py ../evaluation/npu/model.py include/tiny_npu_ops.h Makefile | out
	python3 -B ../evaluation/npu/operators/program.py
	gcc -std=c11 -O2 -Wall -Wextra -Werror -iquote include $< -lm -o out/npu_vectors
	out/npu_vectors $(VEC)/96_a0.35_c10_fused.cmd $(VEC)/96_a0.35_c10_explicit.cmd $(VEC)/224_a1.00_c1000_fused.cmd >$@.tmp
	mv $@.tmp $@
out/nputest.elf: out/nputest.ld tests/npu.c out/npu_vectors.h $(SRC) $(HDR) Makefile
	$(CC) $(CFLAGS) $(INCLUDE) -Iout -DTN_BOARD_TEST -DSDK_TARGET='"sram+npu"' -T $< -Wl,--gc-sections,-Map,out/nputest.map tests/npu.c $(SRC) -lgcc -o $@
	$(CROSS)size $@
U55_BOARD_APP := app/u55_models/board_app.c
# Both UART model applications use the same implementation and heartbeat ABI.
out/yolotest.elf out/u55_models.elf: out/%.elf: out/%.ld $(U55_BOARD_APP) $(SRC) $(HDR) Makefile
	$(CC) $(CFLAGS) $(INCLUDE) -DTN_BOARD_TEST -DSDK_TARGET='"sram+yolo"' -T $< -Wl,--gc-sections,-Map,out/$*.map $(U55_BOARD_APP) $(SRC) -lgcc -o $@
	$(CROSS)size $@
out/tn2test.elf: out/tn2test.ld $(U55_BOARD_APP) npu/v2/tn2_submit.c npu/v2/tn2_submit.h $(SRC) $(HDR) Makefile
	$(CC) $(CFLAGS) $(INCLUDE) -Inpu/v2 -DTN_BOARD_TEST -DTN_V2 -DSDK_TARGET='"sram+tn2"' -T $< -Wl,--gc-sections,-Map,out/tn2test.map $(U55_BOARD_APP) npu/v2/tn2_submit.c $(SRC) -lgcc -o $@
	$(CROSS)size $@
out/%.frame: out/%.bin tools/boot_send.py
	python3 tools/boot_send.py --dry-run $@ $<
.SECONDARY:
clean:
	rm -f out/*.bin out/*.elf out/*.hex out/*.dis out/*.map out/*.img out/*.ld out/*.frame out/npu_vectors out/npu_vectors.h
