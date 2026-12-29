#!/usr/bin/env bash
# C-only by default. --rtl replays the same packed files on P2 full_pipe.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# == 1 && $1 != --rtl ) ]]; then
    echo "usage: bash dv/run_tn_model.sh [--rtl]" >&2
    exit 2
fi
out=work/tn_model
mkdir -p "$out"
flags=(-std=c11 -O2 -Wall -Wextra -Werror -iquote sdk/include -iquote tools/tinynpu)
if [[ ${SANITIZE:-0} == 1 ]]; then
    flags+=(-g -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie)
fi
cc "${flags[@]}" tools/tinynpu/tn_model.c dv/tb_tn_model.c -lm -o "$out/test"
"$out/test"
cc "${flags[@]}" tools/tinynpu/tn_model.c tools/tinynpu/reference_runner.c \
    sdk/bsp/tiny_npu_hybrid.c -o "$out/reference_runner"
cc "${flags[@]}" evaluation/npu/yolo/ped_ref.c -lm -o "$out/ped_ref"
python3 -B -m dv.tn_model_vectors --runner "$out/reference_runner"
if [[ ${1:-} == --rtl ]]; then
    export TN_STREAM=${TN_STREAM:-1} TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
    export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1
    export TN_P1=full TN_P2=full_pipe TN_PACKED=1 TN_DUMP_TENSORS=1 TN_HYBRID=0
    export TN_DUMP_SDRAM=0
    bash dv/run_npu.sh work/p1/tn_model/*.cmd
    python3 -B -m dv.tn_model_vectors
fi
