#!/bin/bash
# Numeric gate for VLA-Adapter vs the vla.cpp CPU reference: every input set in
# tests/data/vla_adapter_gate/* (tests/gen_vla_adapter_gate.py).
#
# The chunk is VLA-Adapter's [8][7] output, arm dims q01 / q99-unnormalized
# and the gripper (dim 6, masked out of the statistics) left in [-1, 1]. On
# these inputs the model leaves the gripper between 0.005 and 0.05 on every
# step, so a sign test would rest on noise; all seven dims are compared by
# value instead: cosine >= 0.9999, max|delta| <= 3e-2. int8 is not implemented
# yet (docs/new-models.md). Graph and eager runs of the front set must agree bitwise.
#
#   tests/run_gate_vla_adapter.sh [GGUF]     REGEN=1 rebuilds every ref.f32 with ./vla-oracle
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${VLA_ADAPTER_GGUF:-/home/amd/HF-MODELS/vla-adapter/vla-adapter-libero-object.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
REGEN=${REGEN:-0}

fail=0
for d in tests/data/vla_adapter_gate/*/; do
    d=${d%/}
    name=$(basename "$d")
    if [[ "$REGEN" == 1 ]]; then
        ./vla-oracle --gguf "$M" --inputs "$d" --out "$d/ref.f32" >/dev/null
    fi
    out=$TMP/$name.f32
    ./vla-hip --gguf "$M" --inputs "$d" --out "$out" >/dev/null 2>&1
    $PY tests/compare.py "$d/ref.f32" "$out" --label "$name" --cols 7 --real 7 || fail=1
done
./vla-hip --gguf "$M" --inputs tests/data/vla_adapter_gate/front --no-graph --out "$TMP/eager.f32" \
    >/dev/null 2>&1
if ! cmp -s "$TMP/front.f32" "$TMP/eager.f32"; then
    echo "[front] graph and eager outputs differ -> FAIL"
    fail=1
fi
if [[ $fail == 0 ]]; then
    echo "gate(vla_adapter): PASS"
else
    echo "gate(vla_adapter): FAIL"
fi
exit $fail
