#!/usr/bin/env bash
# One LIBERO episode for the side-by-side videos: python/vla_hip_server.py with noise
# seed SEED and per-request timing (--timing), driven by record_episode.py from
# initial state EPISODE, EXTRA steps past LIBERO's success check. Prints the result.
#
#   bench/libero_video/run_scene.sh MODEL TASK EPISODE ENGINE
#     MODEL   pi05 | smolvla | gr00t_n1_7        ENGINE  cpu (vla.cpp) | bf16 | int8
#
# Output: $OUT_ROOT/<model>_t<task>_e<episode>_s<seed>_<engine>/ with episode_000000.mp4
# (agent view | wrist view, one frame per env step), timing.jsonl, episode.json, clock.json
# (each step's monotonic time), usage.jsonl (bench/libero_video/sample_usage.py: the GPU and
# the server's and the client's CPU every 50 ms) and the server / client logs. With REALTIME=1
# (the default) each action takes 1/20 s of wall time, so the samples follow the robot's pace.
# Run one at a time on an idle machine: the timings go into the videos.
#
# Env: SUITE (libero_10), SEED (0), EXTRA (30), PORT (5690), REALTIME (1), OUT_ROOT
# (outputs/libero_video/runs), VLA_CPP (../vla.cpp), LIBERO_PY (as bench/libero.sh),
# PY (.venv/bin/python), ORACLE ($VLA_CPP/build-cpu/libvla.so); models: PI05_GGUF,
# PI05_TOKENIZER, PI05_STATS, VLA_GGUF (SmolVLA), GR00T_GGUF (the suite's checkpoint),
# GR00T_TOKENIZER, GR00T_STATS. The client compiles vla.proto with protoc, which
# must be on PATH; gated tokenizers as in bench/libero.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=$PWD
MODEL=${1:?usage: run_scene.sh MODEL TASK EPISODE ENGINE} TASK=$2 EP=$3 ENGINE=$4
SUITE=${SUITE:-libero_10} SEED=${SEED:-0} EXTRA=${EXTRA:-30} PORT=${PORT:-5690}
VLA_CPP=${VLA_CPP:-$R/../vla.cpp}
LIBERO_PY=${LIBERO_PY:-$VLA_CPP/eval/sim/libero/libero_uv/.venv/bin/python}
PY=${PY:-$R/.venv/bin/python}
ORACLE=${ORACLE:-$VLA_CPP/build-cpu/libvla.so}
OUT=${OUT_ROOT:-$R/outputs/libero_video/runs}/${MODEL}_t${TASK}_e${EP}_s${SEED}_$ENGINE
case $MODEL in
    pi05) GGUF=${PI05_GGUF:-/home/amd/HF-MODELS/pi05/pi05-libero.gguf}
          TOK=${PI05_TOKENIZER:-$R/.cache/paligemma_tok}
          STATS=${PI05_STATS:-$R/.cache/libero/lerobot_libero_stats.json} REPLAY=10 ;;
    smolvla) GGUF=${VLA_GGUF:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf} TOK= STATS= REPLAY=10 ;;
    gr00t_n1_7) GGUF=${GR00T_GGUF:-/home/amd/HF-MODELS/gr00tn1d7/$SUITE/gr00tn1d7-${SUITE//_/-}.gguf}
                TOK=${GR00T_TOKENIZER:-Qwen/Qwen3-VL-2B-Instruct}
                STATS=${GR00T_STATS:-$(dirname "$GGUF")/dataset_statistics.json} REPLAY=16 ;;
    *) echo "MODEL must be pi05, smolvla or gr00t_n1_7" >&2; exit 1 ;;
esac
sargs=(--seed "$SEED" --timing "$OUT/timing.jsonl") i8=0
case $ENGINE in
    cpu) sargs+=(--oracle "$ORACLE") ;;
    bf16) ;;
    int8) i8=1 ;;
    *) echo "ENGINE must be cpu, bf16 or int8" >&2; exit 1 ;;
esac
mkdir -p "$OUT"
rm -f "$OUT/timing.jsonl" "$OUT/episode.json" "$OUT/episode_000000.mp4" "$OUT/clock.json" "$OUT/usage.jsonl"
VLA_HIP_EXPERT_I8=$i8 "$PY" python/vla_hip_server.py --gguf "$GGUF" --addr "tcp://*:$PORT" \
    "${sargs[@]}" > "$OUT/server.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null || true' EXIT
for _ in $(seq 180); do
    grep -q "^vla-hip-server: .* on " "$OUT/server.log" && break
    kill -0 $SP 2>/dev/null || { cat "$OUT/server.log" >&2; exit 1; }
    sleep 1
done
cargs=()
[ -n "$TOK" ] && cargs+=(--tokenizer "$TOK")
[ -n "$STATS" ] && cargs+=(--stats-json "$STATS")
[ "${REALTIME:-1}" = 1 ] && cargs+=(--realtime)
env MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}" TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$LIBERO_PY" bench/libero_video/record_episode.py --arch "$MODEL" --vla-addr "tcp://localhost:$PORT" \
    --vla-cpp "$VLA_CPP" --task "$SUITE" --task-id "$TASK" --episode-index "$EP" \
    --n-action-steps "$REPLAY" --output-dir "$OUT" --extra-steps "$EXTRA" "${cargs[@]}" \
    > "$OUT/client.log" 2>&1 &
CP=$!
# the engine's and the client's CPU, and the GPU, for the grid's panels
python3 bench/libero_video/sample_usage.py "$OUT/usage.jsonl" server=$SP client=$CP 2> /dev/null &
wait $CP
tail -n 1 "$OUT/client.log"
