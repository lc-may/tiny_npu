#!/usr/bin/env bash
# Compile the exact v2 frontend used by the Gowin build, then replay test suites.
set -e -o pipefail
cd "$(dirname "$0")/../../.."
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
if (($# == 0)); then echo 'usage: bash dv/npu/v2/run.sh SUITE [SUITE...]' >&2; exit 2; fi
obj=$(mktemp -d)
trap 'rm -rf -- "$obj"' EXIT
common=(-iquote "$PWD/sdk/include" -iquote "$PWD/tools/tinynpu/v1" -iquote "$PWD/tools/tinynpu/v2/cmodel")
cc -std=c11 -O2 -Wall -Wextra -Werror "${common[@]}" -c tools/tinynpu/v1/tn_model.c -o "$obj/tn_model.o"
cc -std=c11 -O2 -Wall -Wextra -Werror "${common[@]}" -c tools/tinynpu/v2/cmodel/tn2_model.c -o "$obj/tn2_model.o"
files=()
for p in rtl/npu/v1/*.sv; do
    case "$p" in */op_dispatch.sv|*/apb_tiny_npu.sv) continue;; esac
    if [[ -f "rtl/npu/v2/compute/${p##*/}" ]]; then continue; fi
    files+=("$p")
done
mkdir -p work/npu_v2
verilator -Wno-fatal --cc --exe --build -j 2 --top-module tb_tn_stream -DTANG_NPU -DTN_OVERLAP \
    rtl/memory/ahb_sdram.sv rtl/memory/tn_sdram_bl4.sv dv/tb_tn_stream.sv \
    "${files[@]}" rtl/npu/v2/{frontend,compute,top}/*.sv "$PWD/dv/npu/v2/tb_stream.cpp" \
    --Mdir "$obj" -o sim -CFLAGS "-UNDEBUG -DTN_CHECK_MODEL -DTN_STREAM -DTN_DOT_PROFILE ${common[*]}" \
    -LDFLAGS "$obj/tn_model.o $obj/tn2_model.o" >work/npu_v2/compile.log 2>&1 ||
    { tail -35 work/npu_v2/compile.log; exit 1; }
# Suites have independent work directories. Compile the simulator once and
# allow parallel replays, keeping each suite's log intact for audit.
if [[ ${TN_SIM_JOBS:-1} == 1 ]]; then
    for suite in "$@"; do
        python3 -B -m dv.npu.v2.suite simulate "$suite" --sim "$obj/sim"
    done
else
    [[ ${TN_SIM_JOBS} =~ ^[1-9][0-9]*$ ]] || exit 2
    for suite in "$@"; do [[ $suite =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2; done
    printf '%s\n' "$@" | awk '!seen[$0]++' | xargs -n1 -P "$TN_SIM_JOBS" bash -c '
        log="work/npu_v2/$2.dv.log"
        python3 -B -m dv.npu.v2.suite simulate "$2" --sim "$1" >"$log" 2>&1 ||
            { tail -30 "$log"; exit 1; }
        echo "PASS $2 $(grep -c "^PASS C+DV" "$log") cases"
    ' run "$obj/sim"
fi
