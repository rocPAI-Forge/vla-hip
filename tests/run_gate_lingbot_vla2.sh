#!/bin/bash
# Numeric gate for LingBot-VLA-V2 (RoboTwin checkpoint) vs its own PyTorch policy
# in bf16 on the CPU (tools/lingbot_vla2_reference.py: neither vla.cpp nor
# Embodied.cpp has this model). tests/data/lingbot_vla2_gate/set00..07: 3 views
# at 256 px (real photos), a RoboTwin task prompt, a raw 14-joint state inside
# the q01..q99 bounds, fixed noise; ref.f32 the 50x14 decoded chunk. All 14
# joints (grippers included) are compared by value on every row.
#
# The policy itself moves by cosine 0.994..0.999 and max|delta| up to 0.71 when
# only its action expert runs in fp32 instead of bf16 (ref32.f32), so the bars
# sit inside that: BF16 cosine >= 0.999, max|delta| <= 0.3; the opt-in int8
# expert (VLA_HIP_EXPERT_I8=1) cosine >= 0.998, max|delta| <= 0.4. Graph and
# eager must agree bitwise on every set, in both precisions.
#
# The mmproj is lingbot-vla2-mmproj.gguf next to the GGUF, or VLA_LINGBOT_VLA2_MMPROJ.
#   tests/run_gate_lingbot_vla2.sh [GGUF]
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${LINGBOT_VLA2_GGUF:-/home/amd/HF-MODELS/lingbot-vla2/lingbot-vla2.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
CMP=(--cols 14 --real 14)

fail=0
for d in tests/data/lingbot_vla2_gate/*/; do
    d=${d%/}
    name=$(basename "$d")
    for i8 in 0 1; do
        if [[ $i8 == 1 ]]; then
            tag=$name/expert_i8
            bar=(--cos 0.998 --max-delta 0.4)
        else
            tag=$name
            bar=(--cos 0.999 --max-delta 0.3)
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
if [[ $fail == 0 ]]; then echo "gate(lingbot_vla_v2): PASS"; else echo "gate(lingbot_vla_v2): FAIL"; fi
exit $fail
