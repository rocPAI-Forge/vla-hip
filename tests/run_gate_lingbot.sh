#!/usr/bin/env bash
# LingBot-VA gate: lingbot-hip on the recorded LIBERO-10 sessions (tasks 0-7, three chunks
# each) against the upstream PyTorch reference, scored by tests/compare_lingbot.py: arm
# distance at most 1/3 of a noise draw's or within a one-ulp noise change's, gripper by sign. Sessions come from
# python/lingbot_reference.py session + python/lingbot_export.py (docs/lingbot-va.md).
set -euo pipefail
cd "$(dirname "$0")/.."

GGUF=${LINGBOT_GGUF:-/home/amd/HF-MODELS/lingbot-va/lingbot_va_transformer_bf16.gguf}
GATE=${LINGBOT_GATE:-outputs/lingbot/gate}
if [[ ! -f $GGUF || ! -d $GATE ]]; then
    echo "run_gate_lingbot: skipped ($GGUF or $GATE missing)"
    exit 0
fi
fail=0
for s in "$GATE"/t*; do
    [[ -f $s/manifest.txt ]] || continue
    ./lingbot-hip --gguf "$GGUF" --session "$s" --quiet > /dev/null
    ./lingbot-hip --gguf "$GGUF" --session "$s" --variant alt --quiet > /dev/null
    ./lingbot-hip --gguf "$GGUF" --session "$s" --variant ulp --quiet > /dev/null
    python3 tests/compare_lingbot.py "$s" | tail -1 || fail=1
done
if [[ $fail -ne 0 ]]; then
    echo "run_gate_lingbot: FAIL"
    exit 1
fi
echo "run_gate_lingbot: PASS"
