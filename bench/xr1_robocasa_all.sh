#!/bin/bash
# The four RoboCasa runs of the XR1 report, one after the other: BF16 and int8
# DiT, noise seeds 0 and 1, 24 tasks x 100 episodes each (bench/xr1_robocasa.sh).
# Run it from a copy of libvla_hip.so that stays fixed while the tree changes:
#
#   VLA_HIP_LIB=/tmp/xr1_rc/libvla_hip.so bench/xr1_robocasa_all.sh outputs/xr1
#
# Each run resumes where an earlier invocation stopped (finished tasks are
# skipped). The first run records every RECORD_EVERY-th request under
# OUT/rec for bench/noise_floor.py.
set -uo pipefail
cd "$(dirname "$0")/.."
O=${1:-outputs/xr1}
export WORKERS=${WORKERS:-2} EPISODES=${EPISODES:-100}
mkdir -p "$O"
RECORD=$O/rec RECORD_EVERY=${RECORD_EVERY:-1500} RECORD_MAX=50 I8=0 NOISE_SEED=0 PORT=10186 \
    bench/xr1_robocasa.sh "$O/xr1_robocasa_bf16" > "$O/bf16.out" 2>&1
I8=1 NOISE_SEED=0 PORT=10187 bench/xr1_robocasa.sh "$O/xr1_robocasa_i8" > "$O/i8.out" 2>&1
I8=0 NOISE_SEED=1 PORT=10188 bench/xr1_robocasa.sh "$O/xr1_robocasa_bf16s1" > "$O/bf16s1.out" 2>&1
I8=1 NOISE_SEED=1 PORT=10189 bench/xr1_robocasa.sh "$O/xr1_robocasa_i8s1" > "$O/i8s1.out" 2>&1
echo ALL_DONE > "$O/all_done"
