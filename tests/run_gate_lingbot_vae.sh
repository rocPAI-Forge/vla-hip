#!/usr/bin/env bash
# LingBot-VA VAE gate: the GPU encoder (liblingbot_hip.so) on the recorded LIBERO-10 frames
# against the f32 upstream encoder (python/lingbot_reference.py vae_f32 writes the yardstick).
# Scores cosine >= 0.9999 and the distance to the bf16 reference at most the bf16 reference's
# own distance to f32 (tests/gate_lingbot_vae.py). Only the sessions with a yardstick entry
# are gated; the others are added by running vae_f32 on them.
set -euo pipefail
cd "$(dirname "$0")/.."

GGUF=${LINGBOT_VAE_GGUF:-/home/amd/HF-MODELS/lingbot-va/lingbot_va_vae_encoder_f32.gguf}
YARD=${LINGBOT_VAE_YARDSTICK:-outputs/lingbot/vae_f32.npz}
if [[ ! -f $GGUF || ! -f $YARD ]]; then
    echo "run_gate_lingbot_vae: skipped ($GGUF or $YARD missing)"
    exit 0
fi
SESSIONS=()
for s in outputs/lingbot/ref_libero10_t*; do
    [[ -d $s ]] || continue
    name=$(basename "$s")
    if python3 -c "import sys,numpy as np; z=np.load('$YARD'); sys.exit(0 if any(k.startswith('$name/') for k in z.files) else 1)"; then
        SESSIONS+=("$s")
    fi
done
if [[ ${#SESSIONS[@]} -eq 0 ]]; then
    echo "run_gate_lingbot_vae: skipped (no session with a yardstick in $YARD)"
    exit 0
fi
if python3 tests/gate_lingbot_vae.py "${SESSIONS[@]}" --gguf "$GGUF" --yardstick "$YARD" | tail -1 | grep -q PASS; then
    echo "run_gate_lingbot_vae: PASS"
else
    echo "run_gate_lingbot_vae: FAIL"
    exit 1
fi
