#!/usr/bin/env bash
# LingBot-VA text-encoder gate: the GPU UMT5-XXL (liblingbot_hip.so, python/lingbot_t5.py)
# against transformers' bf16 embeddings in outputs/lingbot/t5 (tests/gate_lingbot_t5.py: cosine
# per prompt), then the recorded gate sessions rerun with the GPU's embeddings in place of the
# reference's and scored the way run_gate_lingbot.sh scores them (arm distance to the
# reference's actions at most 1/3 of a noise draw's beyond a one-ulp move, gripper by sign).
# LIBERO_PY: a python with transformers (default the LIBERO venv).
set -euo pipefail
cd "$(dirname "$0")/.."

GGUF=${LINGBOT_GGUF:-/home/amd/HF-MODELS/lingbot-va/lingbot_va_transformer_bf16.gguf}
TGGUF=${LINGBOT_T5_GGUF:-/home/amd/HF-MODELS/lingbot-va/lingbot_va_text_encoder_bf16.gguf}
GATE=${LINGBOT_GATE:-outputs/lingbot/gate}
T5=${LINGBOT_T5:-outputs/lingbot/t5}
PY=${LIBERO_PY:-.cache/libero/.venv/bin/python}
if [[ ! -f $GGUF || ! -f $TGGUF || ! -d $GATE || ! -d $T5 || ! -x $PY ]]; then
    echo "run_gate_lingbot_t5: skipped (a GGUF, $GATE, $T5 or $PY missing)"
    exit 0
fi
export LINGBOT_HIP_LIB=${LINGBOT_HIP_LIB:-$PWD/liblingbot_hip.so}
"$PY" tests/gate_lingbot_t5.py --gguf "$TGGUF" --t5 "$T5" 2>&1 | grep -v '^\[transformers\]' | tee /tmp/gate_t5.$$ | tail -n +2
grep -q '^PASS' /tmp/gate_t5.$$ || { rm -f /tmp/gate_t5.$$; echo "run_gate_lingbot_t5: FAIL"; exit 1; }
rm -f /tmp/gate_t5.$$
S=$(mktemp -d)
trap 'rm -rf "$S"' EXIT
"$PY" tests/gate_lingbot_t5.py --gguf "$TGGUF" --t5 "$T5" --sessions "$GATE" "$S" 2>&1 | grep -v '^\[transformers\]'
fail=0
for s in "$S"/t*; do
    [[ -f $s/manifest.txt ]] || continue
    ./lingbot-hip --gguf "$GGUF" --session "$s" --quiet > /dev/null
    ./lingbot-hip --gguf "$GGUF" --session "$s" --variant alt --quiet > /dev/null
    ./lingbot-hip --gguf "$GGUF" --session "$s" --variant ulp --quiet > /dev/null
    python3 tests/compare_lingbot.py "$s" | tail -1 || fail=1
done
if [[ $fail -ne 0 ]]; then
    echo "run_gate_lingbot_t5: FAIL"
    exit 1
fi
echo "run_gate_lingbot_t5: PASS"
