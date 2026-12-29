#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
"${HOST_CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -iquote sdk/include \
    dv/tb_tn_hybrid.c sdk/bsp/tiny_npu_hybrid.c -o "$build/tb_tn_hybrid"
"$build/tb_tn_hybrid"
