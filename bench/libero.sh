#!/usr/bin/env bash
# LIBERO closed loop through vla.cpp's eval client:
# python/vla_hip_server.py serves vla-hip over vla.cpp's vla-server protocol and
# eval/client/run_sim_client_direct.py runs the simulator, the prompt, state
# normalization and action unnormalization. Defaults follow vla.cpp's
# eval/run_libero.sh: tasks 0-9 x 20 episodes, env seed 42, BF16 weights, and
# its per-model replay (actions executed per predicted chunk): 16 for GR00T
# N1.7, 10 for SmolVLA and pi0.5, 7 (the whole chunk) for VLA-JEPA, 12 (the
# whole chunk) for TurboVLA, 8 (the whole chunk) for VLA-Adapter.
#
#   bench/libero.sh [TAG]                       GR00T N1.7 (GGUF, STATS below)
#   VLA_HIP_EXPERT_I8=1 bench/libero.sh i8      int8 expert / DiT weights
#   ARCH=smolvla GGUF=smolvla-libero.gguf bench/libero.sh
#   ARCH=pi05 GGUF=pi05-libero.gguf TOKENIZER=<paligemma dir> STATS=<stats.json> bench/libero.sh
#   ARCH=vla_jepa LIBERO_PY=<python with transformers >= 5.4, below> bench/libero.sh
#   ARCH=turbovla bench/libero.sh                (no noise: one run per suite)
#   ARCH=vla_adapter bench/libero.sh             (no noise; LIBERO-Object only)
#   ARCH=xr0 bench/libero.sh                     (python/xr0_libero.py, replay 10)
#   ARCH=xvla LIBERO_PY=.cache/libero/.venv/bin/python bench/libero.sh
#                                                (python/xvla_libero.py, absolute control, replay 30)
#   ARCH=lingbot SUITE=libero_10 LIBERO_PY=.cache/libero/.venv/bin/python bench/libero.sh
#                                                (python/lingbot_libero.py, GPU transformer + VAE;
#                                                 NOISE_SEED picks the model's noise, env seed 42)
#   SERVER_ARGS="--oracle ../vla.cpp/build-cpu/libvla.so" bench/libero.sh oracle
#
# Env: ARCH (gr00t_n1_7 | smolvla | pi05 | vla_jepa | turbovla | vla_adapter | xr0 | xvla | lingbot), GGUF, VAE_GGUF (lingbot), STATS, SUITE (libero_object),
# N_EPISODES (20), TASK_IDS, REPLAY, PORT (5555), VLA_CPP (../vla.cpp),
# LIBERO_PY (a python with LIBERO and the client's packages; default the venv
# of vla.cpp's eval/sim/libero/setup_libero.sh), TOKENIZER, OUT, SERVER_ARGS,
# CLIENT_THREADS (OpenMP / MKL threads of the client: its torch otherwise
# takes every core for small resizes, which slows parallel runs and a CPU
# server). The client compiles vla.proto with protoc, which must be on PATH;
# vla-hip's python needs pyzmq, protobuf and grpcio-tools.
#
# Tokenizers: the client's presets for GR00T N1.7 (nvidia/Cosmos-Reason2-2B)
# and pi0.5 (google/paligemma-3b-pt-224) are gated. For GR00T N1.7 TOKENIZER
# defaults to Qwen/Qwen3-VL-2B-Instruct, which has the same vocabulary and
# chat template, so every LIBERO prompt encodes to the same ids. For pi0.5
# pass a local tokenizer directory (a GemmaTokenizerFast saved from the
# PaliGemma SentencePiece model gives the ids of python/vla_hip.py's
# Pi05Tokenizer) and STATS=lerobot/libero's meta/stats.json; without STATS
# the client downloads that file.
#
# VLA-JEPA's client runs the Qwen3-VL processor (Qwen/Qwen3-VL-2B-Instruct
# from the Hub), which needs transformers >= 5.4; transformers 5 treats a
# torch older than 2.6 as missing (a warning, then the processor says torch
# and torchvision are not installed). The other models' runs use the LIBERO
# venv as setup_libero.sh builds it (transformers 4.51.3, torch 2.5.1), so
# VLA-JEPA gets a copy of that venv with the two upgraded (transformers
# 5.20.2, torch 2.9.1+cpu, torchvision 0.24.1+cpu in docs/roofline.md's runs):
#
#   cp -a <LIBERO venv> <jepa venv>       # run <jepa venv>/bin/python directly:
#                                         # the copied entry points still name the original
#   uv pip install --python <jepa venv>/bin/python 'transformers>=5.4'
#   uv pip install --python <jepa venv>/bin/python 'torch>=2.6,<2.10' torchvision \
#       --index-url https://download.pytorch.org/whl/cpu
#   ARCH=vla_jepa LIBERO_PY=<jepa venv>/bin/python bench/libero.sh
#
# TurboVLA's client tokenizes with bert-base-uncased and, without STATS,
# downloads the release's libero_all4_stats.json from H-EmbodVis/TurboVLA.
# VLA-Adapter's client tokenizes with VLA-Adapter/LIBERO-Object-Pro and reads
# its dataset_statistics.json (the state's q01 / q99) from there; vrfai
# converts only that LIBERO-Object checkpoint.
#
# VLA-JEPA's STATS is the directory holding lerobot/VLA-JEPA-LIBERO's two
# policy_{pre,post}processor safetensors (default: the GGUF's directory):
#
#   for f in policy_preprocessor_step_3_normalizer_processor.safetensors \
#            policy_postprocessor_step_2_unnormalizer_processor.safetensors; do
#       curl -L -o "<GGUF dir>/$f" "https://huggingface.co/lerobot/VLA-JEPA-LIBERO/resolve/main/$f"
#   done
set -euo pipefail
cd "$(dirname "$0")/.."
R=$PWD
TAG=${1:-bf16}
ARCH=${ARCH:-gr00t_n1_7}
VLA_CPP=${VLA_CPP:-$R/../vla.cpp}
LIBERO_PY=${LIBERO_PY:-$VLA_CPP/eval/sim/libero/libero_uv/.venv/bin/python}
PY=${PY:-$R/.venv/bin/python}
case "$ARCH" in
    gr00t_n1_7)
        GGUF=${GGUF:-/home/amd/HF-MODELS/gr00tn1d7/gr00tn1d7-libero-object.gguf}
        STATS=${STATS-$(dirname "$GGUF")/dataset_statistics.json}
        TOKENIZER=${TOKENIZER-Qwen/Qwen3-VL-2B-Instruct}
        REPLAY=${REPLAY:-16} ;;
    smolvla | pi05)
        GGUF=${GGUF:?set GGUF for $ARCH}
        STATS=${STATS-}
        TOKENIZER=${TOKENIZER-}
        REPLAY=${REPLAY:-10} ;;
    vla_jepa)
        GGUF=${GGUF:-/home/amd/HF-MODELS/vla-jepa/vla-jepa.gguf}
        STATS=${STATS-$(dirname "$GGUF")}
        TOKENIZER=${TOKENIZER-}
        REPLAY=${REPLAY:-7} ;;
    turbovla)
        GGUF=${GGUF:-/home/amd/HF-MODELS/turbovla/turbovla-libero-f32.gguf}
        STATS=${STATS-}
        TOKENIZER=${TOKENIZER-}
        REPLAY=${REPLAY:-12} ;;
    vla_adapter)
        GGUF=${GGUF:-/home/amd/HF-MODELS/vla-adapter/vla-adapter-libero-object.gguf}
        STATS=${STATS-}
        TOKENIZER=${TOKENIZER-}
        REPLAY=${REPLAY:-8} ;;
    xr0)
        # vla.cpp's client has no xr0 arch. python/xr0_libero.py renders LIBERO,
        # builds the Qwen prompt and calls libvla_hip.so in this process.
        # LIBERO_PY needs LIBERO and torch; this tree's is .cache/libero/.venv/bin/python
        # when vla.cpp's libero_uv venv is not present.
        GGUF=${GGUF:-/home/amd/HF-MODELS/xr0/xr0.gguf}
        STATS=
        TOKENIZER=${TOKENIZER:-/home/amd/HF-MODELS/xr0/hf}
        REPLAY=${REPLAY:-10} ;;
    xvla)
        # python/xvla_libero.py: the official evaluator's absolute control, whole
        # 30-step chunk replayed (docs/xvla.md#libero).
        GGUF=${GGUF:-/home/amd/HF-MODELS/xvla-libero/xvla-libero.gguf}
        STATS=
        TOKENIZER=${TOKENIZER:-/home/amd/HF-MODELS/xvla-libero}
        REPLAY=${REPLAY:-30} ;;
    lingbot)
        # python/lingbot_libero.py runs the closed loop in this process over
        # liblingbot_hip.so (make HIP_ARCH=gfx1151 liblingbot_hip.so). Both GGUFs
        # are Embodied.cpp's converter output (docs/lingbot-va.md).
        GGUF=${GGUF:-/home/amd/HF-MODELS/lingbot-va/lingbot_va_transformer_bf16.gguf}
        VAE_GGUF=${VAE_GGUF:-/home/amd/HF-MODELS/lingbot-va/lingbot_va_vae_encoder_f32.gguf}
        STATS=
        TOKENIZER=
        REPLAY=16 ;;
    *) echo "ARCH must be gr00t_n1_7, smolvla, pi05, vla_jepa, turbovla, vla_adapter, xr0, xvla or lingbot (got $ARCH)" >&2; exit 1 ;;
esac
SUITE=${SUITE:-libero_object}
N=${N_EPISODES:-20}
PORT=${PORT:-5555}
OUT=${OUT:-$R/outputs/libero/${ARCH}_${SUITE}_$TAG}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
if [[ $ARCH == xvla ]]; then
    export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
    export TOKENIZERS_PARALLELISM=false
    [ -n "${CLIENT_THREADS:-}" ] && export OMP_NUM_THREADS=$CLIENT_THREADS MKL_NUM_THREADS=$CLIENT_THREADS
    # shellcheck disable=SC2086
    "$LIBERO_PY" python/xvla_libero.py --gguf "$GGUF" --tokenizer "$TOKENIZER" \
        --suite "$SUITE" --task-ids ${TASK_IDS:-0 1 2 3 4 5 6 7 8 9} \
        --n-episodes "$N" --replay "$REPLAY" --noise-seed "${NOISE_SEED:-0}" \
        --output-dir "$OUT" --tag "$TAG" ${SERVER_ARGS:-}
    exit
fi

if [[ $ARCH == xr0 ]]; then
    export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
    export TOKENIZERS_PARALLELISM=false
    # SERVER_ARGS: --oracle (Embodied.cpp's CPU engine, make xr0-oracle),
    # --record DIR [--record-every N --record-max M]; NOISE_SEED: a second run
    # of the suite. CLIENT_THREADS limits the simulator's torch threads.
    [ -n "${CLIENT_THREADS:-}" ] && export OMP_NUM_THREADS=$CLIENT_THREADS MKL_NUM_THREADS=$CLIENT_THREADS
    # shellcheck disable=SC2086
    "$LIBERO_PY" python/xr0_libero.py --gguf "$GGUF" --tokenizer "$TOKENIZER" \
        --suite "$SUITE" --task-ids ${TASK_IDS:-0 1 2 3 4 5 6 7 8 9} \
        --n-episodes "$N" --replay "$REPLAY" --noise-seed "${NOISE_SEED:-0}" \
        --output-dir "$OUT" --tag "$TAG" ${SERVER_ARGS:-}
    exit
fi

if [[ $ARCH == lingbot ]]; then
    export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
    [ -n "${CLIENT_THREADS:-}" ] && export OMP_NUM_THREADS=$CLIENT_THREADS MKL_NUM_THREADS=$CLIENT_THREADS
    # shellcheck disable=SC2086
    "$LIBERO_PY" python/lingbot_libero.py --gguf "$GGUF" --vae-gguf "$VAE_GGUF" \
        --suite "$SUITE" ${TASK_IDS:+--task-ids $TASK_IDS} --n-episodes "$N" \
        --noise-seed "${NOISE_SEED:-0}" --output-dir "$OUT"
    exit
fi

extra=()
[ -n "$TOKENIZER" ] && extra+=(--tokenizer "$TOKENIZER")
[ -n "$STATS" ] && extra+=(--stats-json "$STATS")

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
cenv=(TOKENIZERS_PARALLELISM=false)
[ -n "${CLIENT_THREADS:-}" ] && cenv+=(OMP_NUM_THREADS="$CLIENT_THREADS" MKL_NUM_THREADS="$CLIENT_THREADS")
ok=0 total=0
for t in ${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}; do
    (cd "$VLA_CPP/eval" && env "${cenv[@]}" "$LIBERO_PY" client/run_sim_client_direct.py --arch "$ARCH" \
        --vla-addr "tcp://localhost:$PORT" --task "$SUITE" --task-id "$t" --n-episodes "$N" \
        --n-action-steps "$REPLAY" --output-dir "$OUT" "${extra[@]}") \
        > "$OUT/client_task$t.log" 2>&1
    s=$(sed -n 's/^Success rate: .*(\([0-9]*\)\/\([0-9]*\)).*/\1 \2/p' \
        "$OUT/$ARCH/$SUITE/task_$t/summary.txt")
    echo "[$TAG] $ARCH $SUITE task $t: ${s% *}/${s#* }"
    ok=$((ok + ${s% *})) total=$((total + ${s#* }))
done
echo "[$TAG] $ARCH $SUITE: $ok/$total"
