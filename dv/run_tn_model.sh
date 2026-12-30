#!/usr/bin/env bash
# C-only by default. --rtl replays packed files on full_pipe or TN_P2=p0/p1/p2/p3/p4/p5/p6.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# == 1 && $1 != --rtl ) ]]; then
    echo "usage: bash dv/run_tn_model.sh [--rtl]" >&2
    exit 2
fi
export TN_P2=${TN_P2:-full_pipe}
if [[ $TN_P2 == p0 ]]; then export TN_P0=${TN_P0:-tile,fast,write,chain}; fi
out=work/tn_model
if [[ $TN_P2 == p1 || $TN_P2 == p2 || $TN_P2 == p3 || $TN_P2 == p4 || $TN_P2 == p5 || $TN_P2 == p6 ]]; then
    export TN_P0=tile,fast,write,chain
    out=work/tn_model_$TN_P2
elif [[ -n ${TN_P0:-} ]]; then out=work/tn_model_p0
elif [[ ${TN_P0_CASES:-0} == 1 ]]; then out=work/tn_model_p0_base
fi
mkdir -p "$out"
flags=(-std=c11 -O2 -Wall -Wextra -Werror -iquote sdk/include -iquote tools/tinynpu)
if [[ ${SANITIZE:-0} == 1 ]]; then
    flags+=(-g -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie)
fi
cc "${flags[@]}" tools/tinynpu/tn_model.c dv/tb_tn_model.c -lm -o "$out/test"
"$out/test"
if [[ $TN_P2 == p2 || $TN_P2 == p3 || $TN_P2 == p4 || $TN_P2 == p5 || $TN_P2 == p6 ]]; then flags+=(-DTN_WINDOW_FAST); fi
if [[ $TN_P2 == p3 || $TN_P2 == p4 || $TN_P2 == p5 || $TN_P2 == p6 ]]; then flags+=(-DTN_STREAM_OPS); fi
if [[ $TN_P2 == p4 || $TN_P2 == p5 || $TN_P2 == p6 ]]; then flags+=(-DTN_DENSE_ROWS); fi
if [[ $TN_P2 == p5 || $TN_P2 == p6 ]]; then flags+=(-DTN_P5); fi
if [[ ,${TN_P0:-}, == *,tile,* ]]; then flags+=(-DTN_P0_TILE); fi
if [[ $TN_P2 == p6 ]]; then flags+=(-DTN_P6); fi
cc "${flags[@]}" tools/tinynpu/tn_model.c tools/tinynpu/reference_runner.c \
    sdk/bsp/tiny_npu_hybrid.c -o "$out/reference_runner"
cc "${flags[@]}" evaluation/npu/yolo/ped_ref.c -lm -o "$out/ped_ref"
python3 -B -m dv.tn_model_vectors --runner "$out/reference_runner"
if [[ ${1:-} == --rtl ]]; then
    export TN_STREAM=${TN_STREAM:-1} TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1
    export TN_EARLY_WRITE=1 TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_SAME_CHECKS=1
    export TN_P1=full TN_PACKED=1 TN_DUMP_TENSORS=1 TN_HYBRID=0
    export TN_DUMP_SDRAM=0
    bash dv/run_npu.sh "work/p1/$(basename "$out")"/*.cmd
    python3 -B -m dv.tn_model_vectors
fi
