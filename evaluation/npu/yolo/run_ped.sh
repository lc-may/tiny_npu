#!/usr/bin/env bash
# Uses the checked-in INT8 weights by default. Pass --train to train from ImageNet.
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=work/ped
y=evaluation/npu/yolo
mkdir -p "$d"
py=${PYTHON:-python3}
export PYTHONPATH="$PWD/$d/py${PYTHONPATH:+:$PYTHONPATH}"
function fetch_checked() {
    local path=$1 url=$2 expected=$3
    if [[ ! -f "$path" ]]; then
        curl -fsSL --retry 3 "$url" -o "$path.part"
        printf '%s  %s\n' "$expected" "$path.part" | sha256sum -c -
        mv "$path.part" "$path"
    fi
    printf '%s  %s\n' "$expected" "$path" | sha256sum -c -
}
fetch_checked "$d/PennFudanPed.zip" 'https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip' \
    9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2
case "${1:-}" in
    --train)
        fetch_checked "$d/mb35.h5" 'https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_224_no_top.h5' \
            df1c3db1d0d9193719c4c70f707c56f7021f999f825bdc57454c275cf6def19f
        "$py" -B "$y/train_ped.py" | tee "$d/train.log"
        ;;
    "")
        cp "$y"/ped035/ped.{cmd,cmd.params,json} "$d/"
        ;;
    *) echo 'Usage: run_ped.sh [--train]' >&2; exit 2;;
esac
"$py" -B "$y/prepare_ped.py" | tee "$d/val.log"
TN_MAC32=1 TN_YOLO=1 TN_STREAM=1 TN_PACKED=1 bash dv/run_npu.sh "$d/ped.cmd" | tee "$d/packed.log"
python3 -B "$y/decode.py" "$d/ped.cmd" --conf .35
