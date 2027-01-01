#!/usr/bin/env bash
# Run from the repository root with bash dv/npu/v2/uart/uart_boot.sh.
# No Gowin, board, external Flash image, or previously compiled ROM required.
set -eo pipefail
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
export PATH="$HOME/fpga-tools/rv-gcc10/usr/bin:$PATH"
root=$PWD
src=$(realpath "$(dirname "$0")")
ibex=$root/third_party/ibex
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/sdk" "$work/fpga/npu_v2"
cp -r sdk/{boot,include,Makefile,build.sh} "$work/sdk/"
cp fpga/{build,build_npu,build_npu_v2}.tcl "$work/fpga/"
bash "$work/sdk/build.sh" out/boot_uart.hex
cd "$work/fpga/npu_v2"

# Evaluate v2's Tcl source selection with no FPGA tools and a clean SDK.
# Substitute the PLL model below. Omit synthesis-only defines.
export SOC_ROOT="$root"
tclsh >"$work/sources.f" <<'TCL'
proc set_device args {}
proc set_option args {}
proc run args {}
proc add_file path {
    if {[regexp -nocase {flash|xip} $path]} {error "Unexpected Flash dependency: $path"}
    if {[regexp {(\.cst|\.sdc|/npu_pll\.v|/synthesis_defines\.sv)$} $path]} {return}
    if {![regexp {^\.\./\.\./(.+)$} $path -> suffix]} {error "Bad source path $path"}
    puts [file join $::env(SOC_ROOT) $suffix]
}
if {[catch {source ../build_npu_v2.tcl} message]} {puts stderr $message; exit 1}
TCL

# UART-loaded code checks the v2 ID then deliberately faults on the
# retired XIP window. Test a load, a store and an instruction fetch.
targets=(0x10000000 0x103ffffc 0x10000100)
for i in 0 1 2; do
    riscv64-unknown-elf-gcc -march=rv32imc -mabi=ilp32 -nostdlib -nostartfiles \
        -DKIND="$i" -DADDRESS="${targets[$i]}" -Wl,-Ttext,0x20000000 -o "probe$i.elf" "$src/probe.S"
    riscv64-unknown-elf-objcopy -O binary "probe$i.elf" "probe$i.bin"
    python3 -B "$root/sdk/tools/boot_send.py" --dry-run "probe$i.frame" "probe$i.bin"
done

verilator --cc --exe --build -j 1 --top-module tb_no_xip --Mdir "$work/obj" -o sim \
    -Wno-fatal -Wno-lint -Wno-style -Wno-PINMISSING --default-language 1800-2017 \
    "+incdir+$ibex/vendor/lowrisc_ip/ip/prim/rtl" "+incdir+$ibex/rtl" \
    "+incdir+$ibex/vendor/lowrisc_ip/dv/sv/dv_utils" \
    -f "$work/sources.f" "$src/tb_no_xip.sv" "$src/uart.cpp" >"$work/compile.log" 2>&1 ||
    { tail -30 "$work/compile.log"; exit 1; }
"$work/obj/sim"
