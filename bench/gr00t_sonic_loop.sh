#!/bin/bash
# bench/gr00t_sonic_loop.py for every load (none, render, full), configuration and rate
# (2.5, 5 Hz), 45 s each. Configurations: bf16_4 (BF16, 4 steps), i8_2 (int8 DiT, 2 steps),
# i8ffn_2 (int8 for the DiT FFN only, 2 steps: matched PyTorch optional config). A run starts on a quiet
# GPU: no other /dev/kfd user, then 15 s with none arriving; other users seen during a run are
# listed under it. CONFIGS, LOADS, RATES and RUN_SECONDS pick a subset or another length.
#
#   PY=.cache/sonic/loopenv/bin/python bench/gr00t_sonic_loop.sh [LOG]
#   CONFIGS=bf16_4 LOADS=full RATES=5 RUN_SECONDS=1800 bench/gr00t_sonic_loop.sh   # 30 min
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CONFIGS=${CONFIGS:-bf16_4 i8_2 i8ffn_2} LOADS=${LOADS:-none render full}
RATES=${RATES:-2.5 5} RUN_SECONDS=${RUN_SECONDS:-45}
declare -A ENV=([bf16_4]="" [i8_2]="VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2"
                [i8ffn_2]="VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2")
LOG=${1:-outputs/sonic/loop-$(date +%Y%m%d-%H%M%S).log}
mkdir -p "$(dirname "$LOG")"
users() { fuser /dev/kfd 2> /dev/null | xargs || true; }
quiet() {
    while :; do
        while [ -n "$(users)" ]; do sleep 5; done
        sleep 15
        [ -z "$(users)" ] && return 0
    done
}
tree() { echo "$1"; for c in $(pgrep -P "$1"); do tree "$c"; done; }
for tag in $CONFIGS; do
    env=${ENV[$tag]}
    for hz in $RATES; do
        for load in $LOADS; do
            quiet
            echo "# $tag $load $hz Hz ${RUN_SECONDS} s $(date +%T)" | tee -a "$LOG"
            out=$(mktemp)
            # shellcheck disable=SC2086
            env $env timeout $((RUN_SECONDS + 600)) "$PY" bench/gr00t_sonic_loop.py --load $load \
                --hz $hz --seconds "$RUN_SECONDS" > "$out" 2>&1 &
            hp=$!
            seen=""
            while [ -d "/proc/$hp" ]; do
                mine=" $(tree "$hp" | xargs) "
                for u in $(users); do [[ "$mine" == *" $u "* ]] || seen="$seen $u"; done
                sleep 2
            done
            wait "$hp"
            grep -E "^(full|render|none) load|^  (vla|wbc|bus):" "$out" | tee -a "$LOG"
            [ -n "$seen" ] && echo "  ! other /dev/kfd users during the run:$(echo "$seen" | tr ' ' '\n' | sort -u | xargs -I{} echo -n " {}")" | tee -a "$LOG"
            rm -f "$out"
        done
    done
done
echo "log: $LOG"
