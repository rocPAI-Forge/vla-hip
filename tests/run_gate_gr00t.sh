#!/bin/bash
# Numeric gate for GR00T N1.7 vs the vla.cpp CPU reference: every input set in
# tests/data/gr00t_gate/* (tests/gen_gr00t_gate.py), with BF16 and with the
# opt-in int8 DiT weights (VLA_HIP_EXPERT_I8=1, same bar).
#
# The chunk is GR00T's raw normalized [40][132] output; LIBERO reads dims 0-6.
# Arm dims 0-5 are checked on every step: cosine >= 0.9999, max|delta| <= 3e-2.
# The gripper (dim 6) is compared by sign on the steps where both sides sit at
# a mode (|value| >= 0.8). On these inputs the model leaves 12-22 of the 40
# steps between its two gripper modes, so those steps are not capped as in
# the pi05 gate. See tests/compare.py and the GR00T section of docs/roofline.md.
#
# Graph and eager runs of the front set must agree bitwise.
#
# When GR00T_SONIC_GGUF exists (wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2 through
# vla.cpp's converter), the tests/data/gr00t_sonic sets (bench/gr00t_sonic.py
# inputs: one dataset frame per prompt) run on embodiment unitree_g1_sonic, all
# 78 dims (motion token 64, hands 2 x 7) on every step against the arm's bar.
#
#   tests/run_gate_gr00t.sh [GGUF]     REGEN=1 rebuilds every ref.f32 with ./vla-oracle
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${GR00T_GGUF:-/home/amd/HF-MODELS/gr00tn1d7/gr00tn1d7-libero-object.gguf}}
MS=${GR00T_SONIC_GGUF:-/home/amd/HF-MODELS/gr00t-sonic/gr00t-sonic.gguf}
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
    for i8 in 0 1; do
        tag=$name$([[ $i8 == 1 ]] && echo /expert_i8 || true)
        out=$TMP/$name.$i8.f32
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --out "$out" >/dev/null 2>&1
        $PY tests/compare.py "$d/ref.f32" "$out" --label "$tag arm" "${ARM[@]}" || fail=1
        $PY tests/compare.py "$d/ref.f32" "$out" --label "$tag gripper" "${GRIP[@]}" || fail=1
    done
done
if [[ -f "$MS" ]]; then
    export VLA_GR00T_EMBODIMENT=unitree_g1_sonic
    for d in tests/data/gr00t_sonic/*/; do
        d=${d%/}
        name=sonic/$(basename "$d")
        if [[ "$REGEN" == 1 ]]; then
            ./vla-oracle --gguf "$MS" --inputs "$d" --out "$d/ref.f32" >/dev/null
        fi
        for i8 in 0 1; do
            out=$TMP/sonic.$i8.f32
            VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$MS" --inputs "$d" --out "$out" >/dev/null 2>&1
            $PY tests/compare.py "$d/ref.f32" "$out" --cols 132 --real 78 \
                --label "$name$([[ $i8 == 1 ]] && echo /expert_i8 || true)" || fail=1
        done
    done
    unset VLA_GR00T_EMBODIMENT
else
    echo "gate(gr00t): no $MS, GEAR-SONIC sets skipped"
fi
for i8 in 0 1; do
    VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs tests/data/gr00t_gate/front --no-graph \
        --out "$TMP/eager.$i8.f32" >/dev/null 2>&1
    if ! cmp -s "$TMP/front.$i8.f32" "$TMP/eager.$i8.f32"; then
        echo "[front$([[ $i8 == 1 ]] && echo /expert_i8 || true)] graph and eager outputs differ -> FAIL"
        fail=1
    fi
done
# float32 views through the python binding (needs libvla_hip.so)
$PY tests/test_python.py --gguf "$M" --f32-views tests/data/gr00t_gate/front 2>&1 \
    | grep '^\[python\]' || fail=1
if [[ $fail == 0 ]]; then echo "gate(gr00t): PASS"; else echo "gate(gr00t): FAIL"; fi
exit $fail
