#!/bin/bash
# vla.cpp's own engines on the inputs vla-hip is gated and timed on: its CPU engine (the
# numeric oracle) and its ROCm/HIP backend, each through tools/oracle.c linked against that
# build of vla.cpp, so the images, prompt ids, state and noise are those of the vla-hip rows.
# A run is one fresh process with vla.cpp's default threads and options: CPU --bench 5, ROCm
# --bench 20. It starts once no other process has /dev/kfd open and the GPU has been idle for
# IDLE seconds, the CPU runs too, since GPU work shares the memory bandwidth on this APU;
# CPU-only jobs are not seen, stop them by hand. Each case runs ROUNDS times and the summary
# takes the medians of the runs' means and phases. The first ROCm run of each case also
# writes its actions and scores them against the CPU reference (ref.f32) as the gate does.
#
#   bench/vlacpp.sh [-r ROUNDS] [-i IDLE] [-s SETS] [-e ENGINES] [-o LOG]
#
# Defaults: 3 rounds, 15 s idle, sets smolvla,pi05,gr00t,vlajepa,turbovla,vla_adapter, engines cpu,rocm, log in
# outputs/ab/vlacpp-<time>.log (bench/perf_history.py record adds it to docs/perf/history.csv).
# Sets: smolvla (1 and 2 cameras), pi05 (10 steps x 50 actions at 50 tokens), gr00t and
# vlajepa and vla_adapter (2 views and 1 view), turbovla (2 views). Engines:
#   cpu    ./vla-oracle (make vla-oracle, against VLA_CPP_BUILD)
#   rocm   ./vla-oracle-rocm (make vla-oracle-rocm, against VLA_CPP_ROCM_BUILD: vla.cpp built
#          with -DGGML_HIP=ON -DGPU_TARGETS=<arch>, see vla.cpp's docs/backend/rocm.md)
#   split  SmolVLA's CPU prefix / denoise split, which vla.cpp does not time: SPLIT_ORACLE, a
#          vla-oracle linked against a vla.cpp CPU build with tools/vla.cpp-timing-split.patch,
#          run with VLA_TIMING_SPLIT=1 (same actions; the cpu engine keeps the end-to-end time)
# Model files: VLA_GGUF, PI05_GGUF, GR00T_GGUF, VLA_JEPA_GGUF, TURBOVLA_GGUF, VLA_ADAPTER_GGUF, as for the gates; VLA_CPP_DIR
# names the vla.cpp tree whose commit the log records.
set -euo pipefail
cd "$(dirname "$0")/.."
R=3 IDLE=15 SETS=smolvla,pi05,gr00t,vlajepa,turbovla,vla_adapter ENGINES=cpu,rocm LOG=
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 1; }
while getopts "r:i:s:e:o:h" o; do
    case $o in
        r) R=$OPTARG ;;
        i) IDLE=$OPTARG ;;
        s) SETS=$OPTARG ;;
        e) ENGINES=$OPTARG ;;
        o) LOG=$OPTARG ;;
        *) usage ;;
    esac
done
shift $((OPTIND - 1))
[ $# -eq 0 ] || usage
S=${VLA_GGUF:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}
P=${PI05_GGUF:-/home/amd/HF-MODELS/pi05/pi05-libero.gguf}
G=${GR00T_GGUF:-/home/amd/HF-MODELS/gr00tn1d7/gr00tn1d7-libero-object.gguf}
J=${VLA_JEPA_GGUF:-/home/amd/HF-MODELS/vla-jepa/vla-jepa.gguf}
TV=${TURBOVLA_GGUF:-/home/amd/HF-MODELS/turbovla/turbovla-libero-f32.gguf}
VA=${VLA_ADAPTER_GGUF:-/home/amd/HF-MODELS/vla-adapter/vla-adapter-libero-object.gguf}
VLA_CPP_DIR=${VLA_CPP_DIR:-/home/amd/Repo/vla.cpp}
LOG=${LOG:-outputs/ab/vlacpp-$(date +%Y%m%d-%H%M%S).log}
mkdir -p "$(dirname "$LOG")"
OUT=$(mktemp -d)
trap 'rm -r -- "$OUT"' EXIT

declare -A BIN=([cpu]=./vla-oracle [rocm]=./vla-oracle-rocm [split]=${SPLIT_ORACLE:-})
declare -A ENV=([cpu]= [rocm]= [split]=VLA_TIMING_SPLIT=1)
declare -A RUNS=([cpu]=5 [rocm]=20 [split]=5)
for e in ${ENGINES//,/ }; do
    [[ -v BIN[$e] ]] || usage
    [ -n "${BIN[$e]}" ] && [ -x "${BIN[$e]}" ] || { echo "vlacpp: no binary for engine $e (${BIN[$e]:-set SPLIT_ORACLE})" >&2; exit 1; }
done

# name|set|gguf|inputs|engines|compare.py arguments of the model's gate
cases=(
    "smol_1v|smolvla|$S|tests/data/front|cpu,rocm,split|"
    "smol_2v|smolvla|$S|tests/data/rand2v|cpu,rocm,split|"
    "pi05_10x50|pi05|$P|tests/data/pi05_2v|cpu,rocm|--gripper-dim 6 --gripper-tau 0.8 --max-ambiguous 5"
    "gr00t_2v|gr00t|$G|tests/data/gr00t_gate/front|cpu,rocm|--cols 132 --real 6"
    "gr00t_1v|gr00t|$G|tests/data/gr00t_gate/oneview|cpu,rocm|--cols 132 --real 6"
    "vlajepa_2v|vlajepa|$J|tests/data/vlajepa_gate/front|cpu,rocm|--cols 7 --real 6"
    "vlajepa_1v|vlajepa|$J|tests/data/vlajepa_gate/oneview|cpu,rocm|--cols 7 --real 6"
    "turbovla_2v|turbovla|$TV|tests/data/turbovla_gate/front|cpu,rocm|--cols 7 --real 6"
    "vla_adapter_2v|vla_adapter|$VA|tests/data/vla_adapter_gate/front|cpu,rocm|--cols 7 --real 7"
    "vla_adapter_1v|vla_adapter|$VA|tests/data/vla_adapter_gate/oneview|cpu,rocm|--cols 7 --real 7"
)

kfd_users() { fuser /dev/kfd 2> /dev/null | xargs || true; }
wait_idle() {
    while :; do
        while [ -n "$(kfd_users)" ]; do sleep 10; done
        sleep "$IDLE"
        [ -n "$(kfd_users)" ] || return 0
    done
}

{
    echo "# bench/vlacpp.sh $(date -Iseconds) rounds=$R idle=${IDLE}s sets=$SETS engines=$ENGINES"
    echo "# env rocm=$(cat "${ROCM_PATH:-/opt/rocm}/.info/version" 2> /dev/null || echo unknown) kernel=$(uname -r) host=$(hostname)"
    echo "# vla.cpp = $(git -C "$VLA_CPP_DIR" rev-parse --short HEAD 2> /dev/null || echo unknown)"
    for e in ${ENGINES//,/ }; do echo "# $e = ${BIN[$e]}"; done
} | tee "$LOG"
declare -A seen=()
for c in "${cases[@]}"; do
    IFS='|' read -r name set gguf dir engs cmp <<< "$c"
    [[ ",$SETS," == *",$set,"* ]] || continue
    for r in $(seq "$R"); do
        for e in ${ENGINES//,/ }; do
            [[ ",$engs," == *",$e,"* ]] || continue
            wait_idle
            out=()
            [[ $e == rocm && $r == 1 ]] && out=(--out "$OUT/$name.f32")
            # shellcheck disable=SC2086
            o=$(env ${ENV[$e]} "${BIN[$e]}" --gguf "$gguf" --inputs "$dir" --bench "${RUNS[$e]}" "${out[@]}" 2>&1 || true)
            if [[ -z ${seen[$e]:-} ]]; then
                b=$(grep -m1 -oE 'backend = .*' <<< "$o" || echo "backend = ?")
                echo "# $e $b" | tee -a "$LOG"
                seen[$e]=1
            fi
            t=$(grep -oE 'oracle_cpu_ms min=[0-9.]+ mean=[0-9.]+' <<< "$o" | sed 's/oracle_cpu_ms //' || true)
            p=$(grep -m1 oracle_cpu_phase_ms <<< "$o" | grep -oE '(vision|inference|prefill|denoise)=[0-9.]+' | xargs || true)
            echo "$name $e r$r ${t:-failed} $p" | tee -a "$LOG"
        done
    done
    if [[ -f "$OUT/$name.f32" ]]; then
        # shellcheck disable=SC2086
        s=$(python3 tests/compare.py "$dir/ref.f32" "$OUT/$name.f32" --label "$name rocm vs cpu" $cmp 2>&1 | tr -s ' \n' ' ' || true)
        echo "fidelity $s" | tee -a "$LOG"
    fi
done

python3 - "$LOG" << 'EOF'
import re
import statistics as st
import sys

runs = {}
for line in open(sys.argv[1]):
    m = re.match(r"^(\S+) (cpu|rocm|split) r\d+ (.*)$", line)
    if m:
        vals = dict((k, float(v)) for k, v in re.findall(r"\b(mean|min|vision|inference|prefill|denoise)=([0-9.]+)", m.group(3)))
        if vals:
            runs.setdefault((m.group(1), m.group(2)), []).append(vals)
print("\nmedian over rounds, ms")
for (name, eng), rs in runs.items():
    keys = [k for k in ("mean", "vision", "inference", "prefill", "denoise") if all(k in r for r in rs)]
    print(f"{name:12s} {eng:5s} " + " ".join(f"{k} {st.median(r[k] for r in rs):.1f}" for k in keys))
EOF
echo "log: $LOG (python3 bench/perf_history.py record $LOG adds it to docs/perf/history.csv)"
