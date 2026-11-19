#!/bin/bash
# How often to call the VLA in the G1 demo (docs/gr00t-sonic.md, "How often to call the VLA"):
# bench/gr00t_sonic_demo.py's default script with the VLA asked at 5 / 7.5 / 10 / 14 Hz (BF16, 4 flow
# steps) and at 10 / 15 Hz (int8 DiT, 2 steps), ROUNDS rounds with the settings interleaved, each run
# on a quiet GPU (no other /dev/kfd user, then 15 s with none). Then round 1 of each rendered clean,
# the summary, the 3 x 2 grid and, with matplotlib in CHART_PY, the chart.
#
#   PY=.cache/sonic/loopenv/bin/python bench/gr00t_sonic_hz.sh [OUTDIR]   # default outputs/sonic_demo/hz
#
# About 25 minutes for 3 rounds; a run already logged is kept.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
OUT=${1:-outputs/sonic_demo/hz}
ROUNDS=${ROUNDS:-3}
CHART_PY=${CHART_PY:-}
RUNS=$OUT/runs
mkdir -p "$RUNS"
SETTINGS=("bf16_5|5|" "bf16_7.5|7.5|" "bf16_10|10|" "bf16_14|14|"
          "i8s2_10|10|VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2" "i8s2_15|15|VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2")
users() { fuser /dev/kfd 2> /dev/null | xargs || true; }
quiet() {
    while :; do
        while [ -n "$(users)" ]; do sleep 5; done
        sleep 15
        [ -z "$(users)" ] && return 0
    done
}
for r in $(seq "$ROUNDS"); do
    for s in "${SETTINGS[@]}"; do
        IFS='|' read -r tag hz env <<< "$s"
        log=$RUNS/${tag}_r$r.npz
        [ -f "$log" ] && continue
        case $tag in bf16*) label="BF16 4 steps, $hz Hz" ;; *) label="int8 DiT 2 steps, $hz Hz" ;; esac
        quiet
        echo "# $label, round $r $(date +%T)"
        # shellcheck disable=SC2086
        env $env "$PY" bench/gr00t_sonic_demo.py run --hz "$hz" --label "$label" --log "$log" | tail -6
    done
done
for s in "${SETTINGS[@]}"; do
    tag=${s%%|*}
    [ -f "$RUNS/${tag}_r1.mp4" ] || "$PY" bench/gr00t_sonic_demo.py render --clean "$RUNS/${tag}_r1.npz" "$RUNS/${tag}_r1.mp4"
done
"$PY" bench/gr00t_sonic_hz.py summary "$RUNS"
"$PY" bench/gr00t_sonic_hz.py grid "$RUNS" "$OUT/hz_grid.mp4"
if [ -n "$CHART_PY" ]; then "$CHART_PY" bench/gr00t_sonic_hz.py chart "$RUNS" "$OUT/hz_chart.png"; fi
