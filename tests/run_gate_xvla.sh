#!/bin/bash
# Numeric gate for X-VLA (2toINF/X-VLA-Libero, domain 3) vs Embodied.cpp's CPU
# engine (vla.cpp has no X-VLA) on its F32 weights: every input set in
# tests/data/xvla_gate/* (tests/gen_xvla_gate.py --ref writes ref.f32 with
# xvla-parity and VLA_XVLA_F32_WEIGHTS=1, and ref_bf16.f32 with its default
# BF16 weights), with BF16 and with the opt-in int8 action transformer
# (VLA_HIP_EXPERT_I8=1).
#
# The chunk is [30][20]: LIBERO's client reads dims 0-9 (position, the
# rotation's first two columns, the gripper after its sigmoid), so those are
# compared by value on every step, the gripper included (it is a probability
# in (0, 1), not a sign). BF16 cosine >= 0.99999, max|delta| <= 1e-2; int8
# cosine >= 0.99998, max|delta| <= 2e-2. Embodied.cpp's own BF16 weights land
# at max|delta| 0.0043 from its F32 on these sets, vla-hip BF16 at 0.0047.
# Graph and eager runs must agree bitwise on every set.
#
#   tests/run_gate_xvla.sh [GGUF]
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${XVLA_GGUF:-/home/amd/HF-MODELS/xvla-libero/xvla-libero.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
CMP=(--cols 20 --real 10)

fail=0
for d in tests/data/xvla_gate/*/; do
    d=${d%/}
    name=$(basename "$d")
    for i8 in 0 1; do
        if [[ $i8 == 1 ]]; then
            tag=$name/expert_i8
            bar=(--cos 0.99998 --max-delta 2e-2)
        else
            tag=$name
            bar=(--cos 0.99999 --max-delta 1e-2)
        fi
        out=$TMP/$name.$i8.f32
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --out "$out" >/dev/null 2>&1
        $PY tests/compare.py "$d/ref.f32" "$out" --label "$tag" "${CMP[@]}" "${bar[@]}" | cut -c1-150 || fail=1
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --no-graph \
            --out "$TMP/$name.$i8.eager.f32" >/dev/null 2>&1
        if ! cmp -s "$out" "$TMP/$name.$i8.eager.f32"; then
            echo "[$tag] graph and eager outputs differ -> FAIL"
            fail=1
        fi
    done
done
if [[ $fail == 0 ]]; then echo "gate(xvla): PASS"; else echo "gate(xvla): FAIL"; fi
exit $fail
