#!/usr/bin/env bash
# Run from the repository root under Linux/WSL. All changes stay under mktemp.
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
sha=491e88011aadcf1bf3c7d92da98c35f1c93fa6c7
case "${1:-}" in
    ""|--prepare-only) ;;
    *) echo "usage: bash $0 [--prepare-only]" >&2; exit 2 ;;
esac
git cat-file -e "$sha^{commit}" || {
    echo "Fetch baseline with git fetch origin $sha" >&2
    exit 1
}
root=$(mktemp -d)
echo "Working in $root"
mkdir "$root/base"
git -c core.autocrlf=false archive "$sha" dv/npu dv/tb_tn_stream.sv rtl sdk/include \
    evaluation/npu/operators tools/tinynpu evaluation/npu/v2/reports/v2_opt_{results,dv_profile}.csv |
    tar xf - -C "$root/base"
mkdir "$root/base/runs"
for g in qsmall q224 q416 qocr qlarge 320; do
    cp "work/p1/v2_opt_$g"/p4_* "$root/base/runs/"
done
cd "$root"
(cd base/runs && sha256sum --quiet -c "$kit/packets.sha256")
for d in 64-1024 64-2048; do
    cp -r base "$d"
    (
        cd "$d"
        git apply --no-index "$kit/mac64.patch"
        if [[ $d == 64-2048 ]]; then
            git apply --no-index "$kit/x32k.patch"
            # Disable only the old fixed read count. The C model checks the new count.
            sed -i -E '1s/^([0-9]+ [0-9]+ [0-9]+) [0-9]+ /\1 4294967295 /' runs/*.case
        fi
        mkdir obj
        # Keep the original captures under base/ only.
        for f in runs/*.dv runs/*.profile; do : > "$f"; done
    )
done
if [[ ${1:-} == --prepare-only ]]; then echo 'PASS packets and patches'; exit 0; fi
for d in 64-1024 64-2048; do
    (
        cd "$d"
        bash "$kit/build.sh"
        cd runs
        for packet in *.case; do
            ../obj/sim "${packet%.case}" | tee -a ../summary
        done
    )
done
python3 "$kit/report.py" --live
for f in models.csv layers.csv ops.csv raw.jsonl; do cmp "$f" "$kit/$f"; done
echo 'PASS all three reports'
