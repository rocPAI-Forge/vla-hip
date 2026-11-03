#!/usr/bin/env bash
# The first noise seed in FIRST..LAST where vla-hip int8, vla-hip BF16 and vla.cpp CPU
# all pass LIBERO's success check on one scene (cheapest engines first), so a row of
# the grid shows three successes. Env as run_scene.sh.
#
#   bench/libero_video/find_seed.sh MODEL TASK EPISODE FIRST LAST
set -uo pipefail
D=$(dirname "$0")
MODEL=${1:?usage: find_seed.sh MODEL TASK EPISODE FIRST LAST} TASK=$2 EP=$3
for s in $(seq "$4" "$5"); do
    ok=1
    for e in int8 bf16 cpu; do
        r=$(SEED=$s bash "$D/run_scene.sh" "$MODEL" "$TASK" "$EP" "$e")
        echo "$(date +%T) $MODEL t$TASK e$EP seed $s $e: $r"
        case $r in success_step=None* | "") ok=0; break ;; esac
    done
    [ $ok = 1 ] && { echo "FOUND $MODEL t$TASK e$EP seed $s"; exit 0; }
done
echo "NONE $MODEL t$TASK e$EP"
exit 1
