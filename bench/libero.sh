#!/usr/bin/env bash
# LIBERO closed loop for GR00T N1.7 through vla.cpp's eval client:
# python/vla_hip_server.py serves vla-hip over vla.cpp's vla-server protocol and
# eval/client/run_sim_client_direct.py runs the simulator, the prompt, state
# normalization and action unnormalization. Defaults follow vla.cpp's
# eval/run_libero.sh for gr00t_n1_7: tasks 0-9 x 20 episodes, 16 actions
# replayed per chunk, env seed 42, BF16 weights.
#
#   bench/libero.sh [TAG]          VLA_HIP_EXPERT_I8=1 bench/libero.sh i8
#   SERVER_ARGS="--oracle ../vla.cpp/build-cpu/libvla.so" bench/libero.sh oracle
#
# Env: GGUF, STATS (the suite's dataset_statistics.json), SUITE (libero_object),
# N_EPISODES (20), TASK_IDS, PORT (5555), VLA_CPP (../vla.cpp), LIBERO_PY (a
# python with LIBERO and the client's packages; default the venv of vla.cpp's
# eval/sim/libero/setup_libero.sh), TOKENIZER, OUT, SERVER_ARGS. The client
# compiles vla.proto with protoc, which must be on PATH; vla-hip's python needs
# pyzmq, protobuf and grpcio-tools.
#
# TOKENIZER defaults to Qwen/Qwen3-VL-2B-Instruct: the preset's
# nvidia/Cosmos-Reason2-2B is gated, and it has the same vocabulary and chat
# template, so every LIBERO prompt encodes to the same ids.
set -euo pipefail
cd "$(dirname "$0")/.."
R=$PWD
TAG=${1:-bf16}
VLA_CPP=${VLA_CPP:-$R/../vla.cpp}
LIBERO_PY=${LIBERO_PY:-$VLA_CPP/eval/sim/libero/libero_uv/.venv/bin/python}
PY=${PY:-$R/.venv/bin/python}
GGUF=${GGUF:-/home/amd/HF-MODELS/gr00tn1d7/gr00tn1d7-libero-object.gguf}
STATS=${STATS:-$(dirname "$GGUF")/dataset_statistics.json}
SUITE=${SUITE:-libero_object}
N=${N_EPISODES:-20}
PORT=${PORT:-5555}
TOKENIZER=${TOKENIZER:-Qwen/Qwen3-VL-2B-Instruct}
OUT=${OUT:-$R/outputs/libero/${SUITE}_$TAG}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

# shellcheck disable=SC2086
"$PY" python/vla_hip_server.py --gguf "$GGUF" --addr "tcp://*:$PORT" ${SERVER_ARGS:-} \
    > "$OUT/server.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null || true' EXIT
for _ in $(seq 120); do
    grep -q "^vla-hip-server: .* on " "$OUT/server.log" && break
    kill -0 $SP 2>/dev/null || { cat "$OUT/server.log" >&2; exit 1; }
    sleep 1
done

export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
ok=0 total=0
for t in ${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}; do
    (cd "$VLA_CPP/eval" && "$LIBERO_PY" client/run_sim_client_direct.py --arch gr00t_n1_7 \
        --vla-addr "tcp://localhost:$PORT" --task "$SUITE" --task-id "$t" --n-episodes "$N" \
        --n-action-steps 16 --output-dir "$OUT" --tokenizer "$TOKENIZER" --stats-json "$STATS") \
        > "$OUT/client_task$t.log" 2>&1
    s=$(sed -n 's/^Success rate: .*(\([0-9]*\)\/\([0-9]*\)).*/\1 \2/p' \
        "$OUT/gr00t_n1_7/$SUITE/task_$t/summary.txt")
    echo "[$TAG] $SUITE task $t: ${s% *}/${s#* }"
    ok=$((ok + ${s% *})) total=$((total + ${s#* }))
done
echo "[$TAG] $SUITE: $ok/$total"
