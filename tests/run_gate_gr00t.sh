#!/bin/bash
# Numeric gate for GR00T N1.7 vs the vla.cpp CPU reference: every input set in
# tests/data/gr00t_gate/* (tests/gen_gr00t_gate.py).
#
# The chunk is GR00T's raw normalized [40][132] output; LIBERO reads dims 0-6.
# Arm dims 0-5 are checked on every step: cosine >= 0.9999, max|delta| <= 3e-2.
# The gripper (dim 6) is compared by sign on the steps where both sides sit at
# a mode (|value| >= 0.8). On these inputs the model leaves 12-22 of the 40
# steps between its two gripper modes, so those steps are not capped as in
# the pi05 gate. See tests/compare.py and the GR00T section of docs/roofline.md.
#
# No HIP graph path yet: the first set is run twice to check run-to-run
# determinism.
#
#   tests/run_gate_gr00t.sh [GGUF]     REGEN=1 rebuilds every ref.f32 with ./vla-oracle
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${GR00T_GGUF:-/home/amd/HF-MODELS/gr00tn1d7/gr00tn1d7-libero-object.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
REGEN=${REGEN:-0}
ARM=(--cols 132 --real 6)
GRIP=(--cols 132 --real 7 --gripper-dim 6 --gripper-tau 0.8 --max-ambiguous 40)

fail=0
for d in tests/data/gr00t_gate/*/; do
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
./vla-hip --gguf "$M" --inputs tests/data/gr00t_gate/front --out "$TMP/rerun.f32" >/dev/null 2>&1
if ! cmp -s "$TMP/front.f32" "$TMP/rerun.f32"; then
    echo "[front] two runs differ -> FAIL"
    fail=1
fi
if [[ $fail == 0 ]]; then echo "gate(gr00t): PASS"; else echo "gate(gr00t): FAIL"; fi
exit $fail
