#!/usr/bin/env bash
# C-only by default. --rtl compares each packed list on the current 32-MAC core.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# == 1 && $1 != --rtl ) ]]; then
    echo "usage: bash dv/run_tn_model.sh [--rtl]" >&2
    exit 2
fi
out=work/tn_model_p7
mkdir -p "$out"
flags=(-std=c11 -O2 -Wall -Wextra -Werror -iquote sdk/include -iquote tools/tinynpu/v1)
if [[ ${SANITIZE:-0} == 1 ]]; then
    flags+=(-g -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie)
fi
cc "${flags[@]}" tools/tinynpu/v1/tn_model.c dv/tb_tn_model.c -lm -o "$out/test"
"$out/test"
cc "${flags[@]}" tools/tinynpu/v1/tn_model.c tools/tinynpu/v1/reference_runner.c \
    sdk/bsp/tiny_npu_hybrid.c -o "$out/reference_runner"
cc "${flags[@]}" evaluation/npu/yolo/ped_ref.c -lm -o "$out/ped_ref"
python3 -B -m dv.tn_model_vectors --runner "$out/reference_runner"
if [[ ${1:-} == --rtl ]]; then
    export TN_STREAM=${TN_STREAM:-1} TN_PACKED=1 TN_DUMP_TENSORS=1 TN_HYBRID=0
    export TN_DUMP_SDRAM=0
    bash dv/run_npu.sh "work/p1/$(basename "$out")"/*.cmd
    python3 -B -m dv.tn_model_vectors
fi
