#!/bin/bash
# Numeric gate for VLA-JEPA vs the vla.cpp CPU reference: every input set in
# tests/data/vlajepa_gate/* (tests/gen_vlajepa_gate.py), with BF16 and with the
# opt-in int8 DiT weights (VLA_HIP_EXPERT_I8=1, same bar).
#
# The chunk is VLA-JEPA's raw normalized [7][7] output, which the client
# un-normalizes. Arm dims 0-5 are checked on every step: cosine >= 0.9999,
# max|delta| <= 3e-2. The client snaps the gripper (dim 6) at 0.5, so it is
# compared by side of 0.5 on the steps where both sides sit at a mode
# (|value - 0.5| >= 0.3); on these inputs the model leaves up to 5 of the 7
# steps in between, so those steps are not capped. Its values are not part of
# a cosine: they spread over [0, 1], and one step of front sits at 0.81 in the
# BF16 reference, 0.41 with vla.cpp's F32 weights, and 0.79 or 0.89 in two
# vla-hip builds that differ only in summation order.
#
# "noslots" puts the image tokens ahead of the chat template, a prompt the
# client never sends, and every BF16 run lands further out on it: against
# vla.cpp with F32 weights, vla.cpp's BF16 reference is at arm cosine 0.99993
# (max|delta| 9.7e-3) and vla-hip at 0.99991 (1.3e-2), so the two are 0.99980
# (1.8e-2) apart. Its arm cosine bar is 0.9995.
#
# Graph and eager runs of the front set must agree bitwise.
#
#   tests/run_gate_vlajepa.sh [GGUF]     REGEN=1 rebuilds every ref.f32 with ./vla-oracle
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${VLA_JEPA_GGUF:-/home/amd/HF-MODELS/vla-jepa/vla-jepa.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
REGEN=${REGEN:-0}
ARM=(--cols 7 --real 6)
GRIP=(--cols 7 --real 7 --gripper-dim 6 --gripper-center 0.5 --gripper-tau 0.3 --max-ambiguous 7)

fail=0
for d in tests/data/vlajepa_gate/*/; do
    d=${d%/}
    name=$(basename "$d")
    if [[ "$REGEN" == 1 ]]; then
        ./vla-oracle --gguf "$M" --inputs "$d" --out "$d/ref.f32" >/dev/null
    fi
    cos=0.9999
    [[ $name == noslots ]] && cos=0.9995
    for i8 in 0 1; do
        tag=$name$([[ $i8 == 1 ]] && echo /expert_i8 || true)
        out=$TMP/$name.$i8.f32
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --out "$out" >/dev/null 2>&1
        $PY tests/compare.py "$d/ref.f32" "$out" --label "$tag arm" "${ARM[@]}" --cos $cos || fail=1
        $PY tests/compare.py "$d/ref.f32" "$out" --label "$tag gripper" "${GRIP[@]}" --cos 0 \
            || fail=1
    done
done
for i8 in 0 1; do
    VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs tests/data/vlajepa_gate/front --no-graph \
        --out "$TMP/eager.$i8.f32" >/dev/null 2>&1
    if ! cmp -s "$TMP/front.$i8.f32" "$TMP/eager.$i8.f32"; then
        echo "[front$([[ $i8 == 1 ]] && echo /expert_i8 || true)] graph and eager outputs differ -> FAIL"
        fail=1
    fi
done
# float32 views through the python binding (needs libvla_hip.so)
$PY tests/test_python.py --gguf "$M" --f32-views tests/data/vlajepa_gate/front 2>&1 \
    | grep '^\[python\]' || fail=1
if [[ $fail == 0 ]]; then echo "gate(vla_jepa): PASS"; else echo "gate(vla_jepa): FAIL"; fi
exit $fail
