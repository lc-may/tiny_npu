# Additional targets only. Invoke through dv/p7_pack.py from the repository root.
D_PACK := ../work/p7/pack
P_PACK := $(D_PACK)/p7_pack

$(P_PACK).ld: bsp/app.ld.S
	$(CC) -E -P -x c $< -o $@

$(P_PACK).elf: $(P_PACK).ld ../dv/p7_pack.c $(D_PACK)/p7_pack_vectors.h $(filter-out app/%,$(SRC)) $(HDR) Makefile ../dv/p7_pack.mk
	$(CC) $(CFLAGS) $(INCLUDE) -I$(D_PACK) -T $< -Wl,--gc-sections,-Map,$(P_PACK).map ../dv/p7_pack.c $(filter-out app/%,$(SRC)) -lgcc -o $@
	$(CROSS)size $@

$(P_PACK).bin: $(P_PACK).elf
	$(CROSS)objcopy -O binary $< $@

$(P_PACK).frame: $(P_PACK).bin tools/boot_send.py
	python3 -B tools/boot_send.py --dry-run $@ $<
