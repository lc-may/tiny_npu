#!/usr/bin/env bash
# Observation only. Use the existing C/BL4 testbench and never rewrite its captures.
set -eo pipefail
cd "$(dirname "$0")/../../../.."
if [[ -f ~/fpga-tools/oss-cad-suite/environment ]]; then
    source ~/fpga-tools/oss-cad-suite/environment
fi
dir=work/p1/v2_benchmark
out=work/npu_v2/design
mkdir -p "$out"
obj=$(mktemp -d)
trap 'rm -rf -- "$obj"' EXIT
python3 -B - "$dir" "$obj" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
from dv.npu.v2.suite import bind
src, dst = map(Path, sys.argv[1:])
archive = Path("evaluation/npu/v2/reports/v2_benchmark_simulated.json")
if (src/'simulated.json').read_bytes() != archive.read_bytes():
    raise ValueError("Expected the archived pre-overlap benchmark")
stamp = json.loads(archive.read_text())
plan = json.loads((src/'plan.json').read_text())
names = []
for case in plan['cases']:
    name = case['name']
    names.append(name)
    path = src/(name+'.case')
    spec, packet_hash = bind(src, plan, case)
    if (path.read_text() != spec or packet_hash != stamp["inputs"][name] or
        hashlib.sha256((src/(name+'.dv')).read_bytes()).hexdigest() != stamp["results"][name]):
        raise ValueError(f"{name}: archived input or RTL result differs")
    lines = path.read_text().splitlines()
    for line in lines[1:1+int(lines[0].split()[5])]:
        blob = src/line.split()[2]
        shutil.copy(blob, dst/blob.name)
    shutil.copy(path, dst/path.name)
    shutil.copy(src/(name+'.gold'), dst/(name+'.gold'))
if len(names) != len(stamp["inputs"]) or set(names) != stamp["inputs"].keys():
    raise ValueError("Incomplete benchmark")
(dst/'names').write_text('\n'.join(names)+'\n')
PY
# Append read-only counters in a temporary copy of the top-level testbench.
sed '/^endmodule/d' dv/tb_tn_stream.sv > "$obj/tb_tn_stream.sv"
cat >>"$obj/tb_tn_stream.sv" <<'SV'
    integer st_count [0:63];
    integer sample = -1;
    integer start_at, rbase, wbase;
    always @(posedge clk) begin
        if (rst_n && core.list_start) begin
            sample = sample + 1;
            start_at = 0; rbase = 0; wbase = 0;
            for (int j=0; j<64; j++) st_count[j] = 0;
        end
        if (rst_n && core.go) begin
            st_count[core.u_engine.state] = st_count[core.u_engine.state] + 1;
            if (core.finished) begin
                $write("L,%0d,%0d,%0d,%0d,%0d,%0d",sample,core.u_dispatch.completed,
                       core.u_engine.op,core.u_dispatch.cycles+1-start_at,
                       core.reads-rbase,core.writes-wbase);
                for (int j=0; j<64; j++) begin
                    $write(",%0d",st_count[j]);
                    st_count[j] = 0;
                end
                $display("");
                start_at = core.u_dispatch.cycles+1;
                rbase = core.reads; wbase = core.writes;
            end
        end
    end
endmodule
SV
common=(-iquote "$PWD/sdk/include" -iquote "$PWD/tools/tinynpu/v1" -iquote "$PWD/tools/tinynpu/v2/cmodel")
for name in v1/tn_model v2/cmodel/tn2_model; do
    cc -std=c11 -O2 -DTN2_REPLAY_P7 "${common[@]}" -c "tools/tinynpu/$name.c" -o "$obj/${name##*/}.o"
done
files=()
for p in rtl/npu/v1/*.sv; do
    case "$p" in */op_dispatch.sv|*/apb_tiny_npu.sv) continue;; esac
    files+=("$p")
done
verilator -Wno-fatal --cc --exe --build -j 2 --top-module tb_tn_stream -DTANG_NPU \
    rtl/memory/ahb_sdram.sv rtl/memory/tn_sdram_bl4.sv "$obj/tb_tn_stream.sv" \
    "${files[@]}" rtl/npu/v2/{frontend,top}/*.sv "$PWD/dv/npu/v2/tb_stream.cpp" \
    --Mdir "$obj/build" -o sim -CFLAGS "-UNDEBUG -DTN_CHECK_MODEL -DTN_STREAM ${common[*]}" \
    -LDFLAGS "$obj/tn_model.o $obj/tn2_model.o" >"$out/build.log" 2>&1 ||
    { tail -25 "$out/build.log"; exit 1; }
mapfile -t names < "$obj/names"
(cd "$obj" && build/sim "${names[@]}") >"$out/profile.log"
for name in "${names[@]}"; do cmp "$dir/$name.dv" "$obj/$name.dv"; done
echo "Verified ${#names[@]} instrumented replays against audited DV records."
