#!/usr/bin/env bash
# WSL with the existing Python 3.12 Vela/LiteRT venv activated.
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=evaluation/npu/u55
variant=${1:?Provide dense, reuse, full, full_timed or full_pipe}
export PYTHONDONTWRITEBYTECODE=1
export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1 TN_EARLY_WRITE=1
export TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_PACKED=1 TN_DUMP_TENSORS=1 TN_P1=full
export TN_P2="$variant"

case "$variant" in
    dense|reuse)
        suite=p2_$variant
        suffix=""
        if [[ $variant == reuse ]]; then suffix=_reuse; fi
        python "$p/p2_cases.py" --suite "$suite"
        python "$p/p2_layers.py" real --variant "$variant"
        python "$p/p2_layers.py" tiles --variant "$variant"
        bash dv/run_npu.sh work/p1/"$suite"/*.cmd \
            work/p1/p2_real"$suffix"/*.cmd work/p1/p2_tiles"$suffix"/parts/*.cmd \
            | tee work/p1/"$suite"/sim.log
        python "$p/p2_cases.py" --suite "$suite" --compare
        python "$p/p2_layers.py" real --variant "$variant" --compare
        python "$p/p2_layers.py" tiles --variant "$variant" --compare
        if [[ $variant == reuse ]]; then python "$p/p2_cases.py" --compare-reuse; fi
        ;;
    full|full_timed|full_pipe)
        python "$p/p2_softmax.py"
        python "$p/p2_layers.py" tiles_dw --variant reuse
        python "$p/p1_cnn.py" lite0 --softmax
        bash dv/run_npu.sh work/p1/p2_softmax/*.cmd work/p1/p2_tiles_dw/parts/*.cmd \
            work/p1/p2_lite0_softmax/*.cmd | tee work/p1/p2_softmax/full-sim.log
        python "$p/p2_softmax.py" --compare
        python "$p/p2_layers.py" tiles_dw --variant reuse --compare
        python "$p/p1_cnn.py" lite0 --softmax --compare
        ;;
    *) echo "Unknown P2 stage: $variant"; exit 2 ;;
esac
