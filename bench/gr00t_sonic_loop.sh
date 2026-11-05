#!/bin/bash
# bench/gr00t_sonic_loop.py for every load (none, render, full), configuration (BF16 at 4 steps,
# int8 DiT at 2 steps) and rate (2.5, 5 Hz), 45 s each. A run starts on a quiet GPU: no other
# /dev/kfd user, then 15 s with none arriving; other users seen during a run are listed under it.
#
#   PY=.cache/sonic/loopenv/bin/python bench/gr00t_sonic_loop.sh [LOG]
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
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
for cfg in "bf16_4|" "i8_2|VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2"; do
    IFS='|' read -r tag env <<< "$cfg"
    for hz in 2.5 5; do
        for load in none render full; do
            quiet
            echo "# $tag $load $hz Hz $(date +%T)" | tee -a "$LOG"
            out=$(mktemp)
            # shellcheck disable=SC2086
            env $env timeout 600 "$PY" bench/gr00t_sonic_loop.py --load $load --hz $hz --seconds 45 \
                > "$out" 2>&1 &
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
