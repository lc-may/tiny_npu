#!/usr/bin/env bash
# Host workflow for the five pinned public U55 model fixtures.
set -euo pipefail

app_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$app_dir/../../.." && pwd -P)
tools="$app_dir/tools"
python_bin=${PYTHON:-python3}
if [[ $python_bin == */* && $python_bin != /* ]]; then
    python_bin="$(pwd -P)/$python_bin"
fi
cd -- "$repo"

usage() {
    cat <<'EOF'
用法：bash sdk/app/u55_models/run.sh COMMAND [OPTIONS]

  help                         显示本帮助
  fetch                        只准备五个固定版本 TFLite 模型（校验缓存）
  vela [--out DIR] [--fetch] [--archive-dir DIR]
                               使用 Vela 5.3.0 编译 U55-32 模型到新目录
  prepare [--group all|vision|kws|kws-host|kws-hybrid] [--verify-photos]
                               生成 TinyNPU 指令、参数、参考输出和板测计划
  rtl [--group all|vision|kws|kws-host|kws-hybrid] [--archive]
                               顺序执行 P2 full_pipe RTL 与 C 参考比较
  report [--run-tag TAG] [--out DIR]
                               核对指定三组已完成的实体板测并生成汇总
  all-host [--out DIR] [--archive]
                               依次 fetch、vela、prepare、rtl

默认行为：
  PYTHON=python3；选择已安装 Vela、LiteRT 等依赖的 Python 环境。
  vela/all-host 默认使用新的 work/u55_public_run/vela_<时间>_<PID> 目录。
  prepare/rtl 默认 --group all，包括四个视觉模型和 KWS 的两种执行路径。
  report 默认 --run-tag u55-sdk-app，与实体板操作入口的 RunTag 对应。
  report 默认输出到 work/u55_public_run/board_reports/<RunTag>。
  --verify-photos 可从固定 Penn-Fudan ZIP 精确重建视觉输入；缓存仍校验哈希。
  rtl --archive 将完整视觉套件报告保存至评估报告目录，KWS 比较步骤同时生成报告。

可从任意工作目录调用。所有相对输出路径以仓库根目录为基准。
共享固件接口、CPU/NPU 内核和 RTL 由仓库 sdk/include、sdk/bsp、rtl、dv 提供。
生成的模型缓存及三套计划位于 work/u55、work/p1/u55_public_classifiers、
work/p1/u55_kws 和 work/p1/u55_kws_hybrid。实体板操作入口为 board.ps1。

示例：
  PYTHON=~/fpga-tools/tn-u55-5.3.0/bin/python bash sdk/app/u55_models/run.sh all-host
  bash sdk/app/u55_models/run.sh prepare --group kws
  bash sdk/app/u55_models/run.sh rtl --group kws
  bash sdk/app/u55_models/run.sh report --run-tag u55-public-v1
EOF
}

fail() {
    echo "u55_models: $*" >&2
    exit 2
}

check_python() {
    command -v "$python_bin" >/dev/null || fail "Python 不可用：$python_bin"
}

fetch_models() {
    "$python_bin" "$tools/public_vela.py" --fetch-only
}

run_vela() {
    local out="" archive_dir="" fetch=0
    while (($#)); do
        case "$1" in
            --out) [[ $# -ge 2 ]] || fail "--out 需要目录"; out=$2; shift 2 ;;
            --archive-dir) [[ $# -ge 2 ]] || fail "--archive-dir 需要目录"; archive_dir=$2; shift 2 ;;
            --fetch) fetch=1; shift ;;
            *) fail "未知 vela 参数：$1" ;;
        esac
    done
    if [[ -z $out ]]; then
        out="work/u55_public_run/vela_$(date -u +%Y%m%d_%H%M%S)_$$"
    fi
    [[ ! -e $out ]] || fail "Vela 输出目录已存在，请指定新目录：$out"
    local args=("$tools/public_vela.py" --out "$out")
    if ((fetch)); then args+=(--fetch); fi
    if [[ -n $archive_dir ]]; then args+=(--archive-dir "$archive_dir"); fi
    echo "Vela 输出：$out"
    "$python_bin" "${args[@]}"
}

check_group() {
    case "$1" in
        all|vision|kws|kws-host|kws-hybrid) ;;
        *) fail "--group 必须为 all、vision、kws、kws-host 或 kws-hybrid" ;;
    esac
}

prepare_models() {
    local group=all verify=0
    while (($#)); do
        case "$1" in
            --group) [[ $# -ge 2 ]] || fail "--group 需要模型组"; group=$2; shift 2 ;;
            --verify-photos) verify=1; shift ;;
            *) fail "未知 prepare 参数：$1" ;;
        esac
    done
    check_group "$group"
    if [[ $group == all || $group == vision ]]; then
        local args=("$tools/public_board.py" --prepare)
        if ((verify)); then args+=(--verify-photos); fi
        "$python_bin" "${args[@]}"
    elif ((verify)); then
        fail "--verify-photos 适用于 vision 或 all"
    fi
    # Both paths use the five fixed public MFCCs, including original labels.
    if [[ $group == all || $group == kws || $group == kws-host ]]; then
        "$python_bin" "$tools/kws_board.py"
    fi
    if [[ $group == all || $group == kws || $group == kws-hybrid ]]; then
        "$python_bin" "$tools/kws_board.py" --hybrid
    fi
}

# Read the generated plan and verify the exact public five-sample manifest.
# Explicit filenames prevent a leftover tst_*.cmd/.hybrid from entering a replay.
kws_vectors() {
    local folder=$1 suffix=$2
    "$python_bin" - "$folder" "$suffix" <<'PY'
import json
from pathlib import Path
import sys

from sdk.app.u55_models.tools.kws_board import FEATURES, FEATURE_COMMIT

folder = Path(sys.argv[1])
suffix = sys.argv[2]
plan_path = folder / 'plan.json'
if not plan_path.is_file():
    raise SystemExit(f'Missing {plan_path}; run prepare --group kws first')
plan = json.loads(plan_path.read_text(encoding='utf8'))
cases = plan['cases']
expected = {name.removesuffix('.bin'): (name, digest, label) for name, digest, label in FEATURES}
if len(cases) != 5 or {case['name'] for case in cases} != set(expected):
    raise SystemExit(f'{plan_path}: expected precisely the five pinned public MFCC samples')
for case in cases:
    name = case['name']
    source, digest, label = expected[name]
    filename = name + suffix
    if (case.get('source') != 'public_mlperf_tiny_mfcc' or case.get('source_file') != source or
            case.get('source_commit') != FEATURE_COMMIT or case.get('source_blob') != digest or
            case.get('label') != label or case['cmd']['file'] != filename or
            bool(case.get('hybrid')) != (suffix == '.hybrid')):
        raise SystemExit(f'{plan_path}: unexpected provenance or command type for {name}')
    path = folder / filename
    if not path.is_file():
        raise SystemExit(f'Missing {path}; run prepare --group kws first')
    print(path)
PY
}

rtl_environment() {
    export TN_STREAM=1 TN_MAC32=1 TN_YOLO=1 TN_FUSE_SILU=1 TN_EARLY_WRITE=1
    export TN_ROUTE_REG=1 TN_POST_OVERLAP=1 TN_PACKED=1 TN_DUMP_TENSORS=1
    export TN_P1=full TN_P2=full_pipe TN_DWPW_TRACE=0
}

rtl_kws() {
    local folder=$1 suffix=$2 hybrid=$3 listing vector
    listing=$(kws_vectors "$folder" "$suffix")
    local vectors=()
    mapfile -t vectors <<< "$listing"
    [[ ${#vectors[@]} -eq 5 ]] || fail "KWS 计划未返回五个公开样本"
    for vector in "${vectors[@]}"; do
        rm -f -- "$vector.stats" "$vector.tensors" "$vector.sdram"
    done
    TN_HYBRID="$hybrid" bash dv/run_npu.sh "${vectors[@]}"
    if [[ $hybrid == 1 ]]; then
        "$python_bin" "$tools/kws_board.py" --hybrid --compare
    else
        "$python_bin" "$tools/kws_board.py" --compare
    fi
}

run_rtl() {
    local group=all archive=0
    while (($#)); do
        case "$1" in
            --group) [[ $# -ge 2 ]] || fail "--group 需要模型组"; group=$2; shift 2 ;;
            --archive) archive=1; shift ;;
            *) fail "未知 rtl 参数：$1" ;;
        esac
    done
    check_group "$group"
    rtl_environment
    if [[ $group == all || $group == vision ]]; then
        local args=("$tools/public_board.py" --rtl)
        if ((archive)); then args+=(--archive); fi
        "$python_bin" "${args[@]}"
    fi
    # Execute separately: the first replay expects raw NPU descriptors;
    # the second expects TNHY stages and the shared portable CPU runtime.
    if [[ $group == all || $group == kws || $group == kws-host ]]; then
        rtl_kws work/p1/u55_kws .cmd 0
    fi
    if [[ $group == all || $group == kws || $group == kws-hybrid ]]; then
        rtl_kws work/p1/u55_kws_hybrid .hybrid 1
    fi
}

report_board() {
    local run_tag=u55-sdk-app out=""
    while (($#)); do
        case "$1" in
            --run-tag) [[ $# -ge 2 ]] || fail "--run-tag 需要标识"; run_tag=$2; shift 2 ;;
            --out) [[ $# -ge 2 ]] || fail "--out 需要目录"; out=$2; shift 2 ;;
            *) fail "未知 report 参数：$1" ;;
        esac
    done
    [[ $run_tag =~ ^[a-zA-Z0-9_-]+$ ]] || fail "RunTag 只能包含字母、数字、_、-"
    if [[ -z $out ]]; then out="work/u55_public_run/board_reports/$run_tag"; fi
    local dirs=() suite path
    for suite in u55_public_classifiers u55_kws u55_kws_hybrid; do
        path="work/p1/$suite/board-p2_full_pipe-$run_tag"
        [[ -f $path/uart.log && -f work/p1/$suite/plan.json ]] || fail "缺少板测计划或 UART 日志：$path"
        dirs+=("$path")
    done
    "$python_bin" "$tools/public_board_report.py" --out "$out" "${dirs[@]}"
}

all_host() {
    local vela_args=() rtl_args=()
    while (($#)); do
        case "$1" in
            --out) [[ $# -ge 2 ]] || fail "--out 需要目录"; vela_args+=(--out "$2"); shift 2 ;;
            --archive) rtl_args+=(--archive); shift ;;
            *) fail "未知 all-host 参数：$1" ;;
        esac
    done
    fetch_models
    run_vela "${vela_args[@]}"
    prepare_models
    run_rtl "${rtl_args[@]}"
}

command=${1:-help}
if (($#)); then shift; fi
case "$command" in
    help|-h|--help) usage ;;
    fetch) [[ $# -eq 0 ]] || fail "fetch 无需参数"; check_python; fetch_models ;;
    vela) check_python; run_vela "$@" ;;
    prepare) check_python; prepare_models "$@" ;;
    rtl) check_python; run_rtl "$@" ;;
    report) check_python; report_board "$@" ;;
    all-host) check_python; all_host "$@" ;;
    *) usage >&2; fail "未知命令：$command" ;;
esac
