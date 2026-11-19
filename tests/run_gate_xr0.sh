#!/bin/bash
# Numeric gate for Xiaomi-Robotics-0 vs Embodied.cpp's CPU xr0-parity.
# tests/data/xr0_gate/front is one synthetic prompt (2 views at 256 px, 148
# tokens, fixed noise). The reference is ref.f32, the 30x32 decoded chunk.
# All 32 dims are compared by value: cosine >= 0.9999, max|delta| <= 3e-2.
# BF16 and the opt-in int8 DiT (VLA_HIP_EXPERT_I8=1) use the same bar.
# Graph and eager on this set must agree bitwise, in both precisions.
#
# The mmproj is xr0-mmproj.gguf next to the checkpoint, or VLA_XR0_MMPROJ.
#   tests/run_gate_xr0.sh [GGUF]
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${XR0_GGUF:-/home/amd/HF-MODELS/xr0/xr0.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
CMP=(--cols 32 --real 32)

fail=0
for d in tests/data/xr0_gate/*/; do
    d=${d%/}
    name=$(basename "$d")
    for i8 in 0 1; do
        tag=$name$([[ $i8 == 1 ]] && echo /expert_i8 || true)
        out=$TMP/$name.$i8.f32
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --out "$out" >/dev/null 2>&1
        $PY tests/compare.py "$d/ref.f32" "$out" --label "$tag" "${CMP[@]}" || fail=1
    done
done
for i8 in 0 1; do
    VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs tests/data/xr0_gate/front --no-graph \
        --out "$TMP/eager.$i8.f32" >/dev/null 2>&1
    if ! cmp -s "$TMP/front.$i8.f32" "$TMP/eager.$i8.f32"; then
        echo "[front$([[ $i8 == 1 ]] && echo /expert_i8 || true)] graph and eager outputs differ -> FAIL"
        fail=1
    fi
done
if [[ $fail == 0 ]]; then echo "gate(xr0): PASS"; else echo "gate(xr0): FAIL"; fi
exit $fail
