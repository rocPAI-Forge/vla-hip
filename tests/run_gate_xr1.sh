#!/bin/bash
# Numeric gate for Xiaomi-Robotics-1 vs its own PyTorch model (float32 on the CPU,
# tools/xr1_reference.py: neither vla.cpp nor Embodied.cpp has an XR1 engine).
# tests/data/xr1_gate/*: input sets (3 views at 256 px, ~250 prompt tokens,
# fixed noise), ref.f32 the 10x60 decoded chunk. The 7 live dims (std > 1e-5:
# arm xyz, rotation, gripper) are compared by value on every row: cosine
# >= 0.9999, max|delta| <= 3e-2. BF16 and the opt-in int8 DiT
# (VLA_HIP_EXPERT_I8=1) use the same bar. Graph and eager must agree bitwise on
# every set, in both precisions.
#
# The mmproj is xr1-mmproj.gguf next to the checkpoint, or VLA_XR0_MMPROJ.
#   tests/run_gate_xr1.sh [GGUF]
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${XR1_GGUF:-/home/amd/HF-MODELS/xr1/xr1.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
CMP=(--cols 60 --real 7)

fail=0
for d in tests/data/xr1_gate/*/; do
    d=${d%/}
    name=$(basename "$d")
    for i8 in 0 1; do
        tag=$name$([[ $i8 == 1 ]] && echo /expert_i8 || true)
        out=$TMP/$name.$i8.f32
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --out "$out" >/dev/null 2>&1
        $PY tests/compare.py "$d/ref.f32" "$out" --label "$tag" "${CMP[@]}" | cut -c1-150 || fail=1
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --no-graph \
            --out "$TMP/$name.$i8.eager.f32" >/dev/null 2>&1
        if ! cmp -s "$out" "$TMP/$name.$i8.eager.f32"; then
            echo "[$tag] graph and eager outputs differ -> FAIL"
            fail=1
        fi
    done
done
if [[ $fail == 0 ]]; then echo "gate(xr1): PASS"; else echo "gate(xr1): FAIL"; fi
exit $fail
