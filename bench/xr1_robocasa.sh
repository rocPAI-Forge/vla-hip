#!/bin/bash
# RoboCasa v0.2 closed loop for Xiaomi-Robotics-1 on vla-hip: Xiaomi's own
# eval_robocasa/main.py (unmodified client, HF processor, 0.95 centre crop, 24
# tasks, start seed 0, their step caps) against python/xr1_server.py on
# libvla_hip.so. Several client processes share one server port; the server
# serialises predictions behind one lock.
#
#   bench/xr1_robocasa.sh OUTDIR                      # all 24 tasks x 100 episodes
#   EPISODES=4 TASKS="OpenDrawer CloseDrawer" WORKERS=2 bench/xr1_robocasa.sh OUTDIR
#
# Env:
#   XR1_REPO     Xiaomi-Robotics-1 checkout (default /home/amd/Repo/Xiaomi-Robotics-1)
#   XR1_GGUF     the engine's weights (default /home/amd/HF-MODELS/xr1/xr1.gguf)
#   XR1_HF       the HF checkpoint directory the client's processor loads
#   XR1_PY       python with torch, transformers 4.57.1, robosuite and RoboCasa v0.2
#                (default .cache/xr1/robocasa-venv/bin/python)
#   VLA_HIP_LIB  libvla_hip.so to load (copy a build elsewhere to keep it fixed
#                while the tree changes)
#   I8=1         VLA_HIP_EXPERT_I8=1, int8 DiT weights
#   NOISE_SEED   second noise seed (0 = the reference's), added to the request seed
#   RECORD       directory for recorded requests (every RECORD_EVERY-th, up to
#                RECORD_MAX) for bench/noise_floor.py
#   PORT, WORKERS (2: a client peaks at 5-6 GB beside the engine's 9.3 GB), EPISODES (100), TASKS (all 24), START_SEED (0)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?usage: bench/xr1_robocasa.sh OUTDIR}
XR1_REPO=${XR1_REPO:-/home/amd/Repo/Xiaomi-Robotics-1}
XR1_GGUF=${XR1_GGUF:-/home/amd/HF-MODELS/xr1/xr1.gguf}
XR1_HF=${XR1_HF:-/home/amd/HF-MODELS/xr1/hf}
XR1_PY=${XR1_PY:-/home/amd/Repo/vla-hip.c/.cache/xr1/robocasa-venv/bin/python}
PORT=${PORT:-10186}
WORKERS=${WORKERS:-2}
EPISODES=${EPISODES:-100}
START_SEED=${START_SEED:-0}
ALL_TASKS="PnPCounterToCab PnPCabToCounter PnPCounterToSink PnPSinkToCounter
    PnPCounterToMicrowave PnPMicrowaveToCounter PnPCounterToStove PnPStoveToCounter
    OpenSingleDoor CloseSingleDoor OpenDoubleDoor CloseDoubleDoor
    OpenDrawer CloseDrawer TurnOnStove TurnOffStove
    TurnOnSinkFaucet TurnOffSinkFaucet TurnSinkSpout
    CoffeeSetupMug CoffeeServeMug CoffeePressButton
    TurnOnMicrowave TurnOffMicrowave"
TASKS=${TASKS:-$ALL_TASKS}
mkdir -p "$OUT"
{
    echo "noise_seed: ${NOISE_SEED:-0}"
    echo "int8: ${I8:-0}"
    echo "episodes: $EPISODES  start_seed: $START_SEED  workers: $WORKERS"
    echo "lib: ${VLA_HIP_LIB:-libvla_hip.so next to python/}"
    echo "date: $(date -Is)"
} > "$OUT/config.txt"

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export VLA_HIP_EXPERT_I8=${I8:-0}
SRV_ARGS=(--gguf "$XR1_GGUF" --model "$XR1_HF" --port "$PORT" --noise-seed "${NOISE_SEED:-0}")
[[ -n ${RECORD:-} ]] && SRV_ARGS+=(--record "$RECORD" --record-every "${RECORD_EVERY:-250}" --record-max "${RECORD_MAX:-40}")
"$XR1_PY" -u python/xr1_server.py "${SRV_ARGS[@]}" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 120); do
    grep -q "vla-hip on" "$OUT/server.log" 2>/dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail "$OUT/server.log"; exit 1; }
    sleep 1
done

run_task() {
    local t=$1
    [[ -f "$OUT/eval_results_$t.json" ]] && return 0 # finished in an earlier invocation
    "$XR1_PY" -u "$XR1_REPO/eval_robocasa/main.py" --task-name "$t" --model-path "$XR1_HF" \
        --num-eval-episodes "$EPISODES" --start-seed "$START_SEED" --server-port "$PORT" \
        --save-root-dir "$OUT" > "$OUT/${t}_eval.log" 2>&1
}
# the server is one of this shell's background jobs, so a slot count is jobs - 1
for t in $TASKS; do
    while (($(jobs -rp | wc -l) > WORKERS)); do wait -n || true; done
    run_task "$t" &
done
while (($(jobs -rp | wc -l) > 1)); do wait -n || true; done
"$XR1_PY" "$XR1_REPO/eval_robocasa/merge_results.py" --eval-log-dir "$OUT" | tee "$OUT/summary.txt"
