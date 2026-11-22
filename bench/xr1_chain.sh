#!/bin/bash
# Wait for a running bench/xr1_robocasa.sh on OUT/xr1_robocasa_bf16 to finish,
# then run bench/xr1_robocasa_all.sh on the same OUT: it skips the tasks that
# run finished and does the other three runs.
#   VLA_HIP_LIB=... EPISODES=25 bench/xr1_chain.sh outputs/xr1
cd "$(dirname "$0")/.."
O=${1:-outputs/xr1}
while pgrep -f "bench/xr1_robocasa.sh $O/xr1_robocasa_bf16" > /dev/null; do sleep 60; done
exec bench/xr1_robocasa_all.sh "$O"
