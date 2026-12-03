#!/bin/bash
# Numeric gate for TurboVLA vs the vla.cpp CPU reference (all weights f32):
# every input set in tests/data/turbovla_gate/* (tests/gen_turbovla_gate.py).
#
# The chunk is TurboVLA's tanh-bounded normalized [12][7] output, which the
# client un-normalizes. Arm dims 0-5 are checked on every step: cosine >=
# 0.9999, max|delta| <= 3e-2. The client snaps the gripper (dim 6) at 0, so it
# is compared by sign on the steps where both sit at least 0.05 from 0 (on
# these inputs every step; the closest reference value is 0.076). There is no
# int8 (not implemented, not measured; the plan guessed it would not pay at 215M parameters).
#
# Graph and eager runs of the front set must agree bitwise.
#
#   tests/run_gate_turbovla.sh [GGUF]     REGEN=1 rebuilds every ref.f32 with ./vla-oracle
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${TURBOVLA_GGUF:-/home/amd/HF-MODELS/turbovla/turbovla-libero-f32.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
REGEN=${REGEN:-0}
ARM=(--cols 7 --real 6)
GRIP=(--cols 7 --real 7 --gripper-dim 6 --gripper-tau 0.05 --max-ambiguous 12)

fail=0
for d in tests/data/turbovla_gate/*/; do
    d=${d%/}
    name=$(basename "$d")
    if [[ "$REGEN" == 1 ]]; then
        ./vla-oracle --gguf "$M" --inputs "$d" --out "$d/ref.f32" >/dev/null
    fi
    out=$TMP/$name.f32
    ./vla-hip --gguf "$M" --inputs "$d" --out "$out" >/dev/null 2>&1
    $PY tests/compare.py "$d/ref.f32" "$out" --label "$name arm" "${ARM[@]}" || fail=1
    $PY tests/compare.py "$d/ref.f32" "$out" --label "$name gripper" "${GRIP[@]}" || fail=1
done
./vla-hip --gguf "$M" --inputs tests/data/turbovla_gate/front --no-graph --out "$TMP/eager.f32" \
    >/dev/null 2>&1
if ! cmp -s "$TMP/front.f32" "$TMP/eager.f32"; then
    echo "[front] graph and eager outputs differ -> FAIL"
    fail=1
fi
if [[ $fail == 0 ]]; then
    echo "gate(turbovla): PASS"
else
    echo "gate(turbovla): FAIL"
fi
exit $fail
