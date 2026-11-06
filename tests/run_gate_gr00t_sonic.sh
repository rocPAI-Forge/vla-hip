#!/bin/bash
# Numeric gate for GR00T N1.7 on the GEAR-SONIC checkpoint
# (wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2 through vla.cpp's converter) vs the
# vla.cpp CPU reference; see docs/gr00t-sonic.md. Every input set in
# tests/data/gr00t_sonic/* (bench/gr00t_sonic.py inputs: one dataset frame per
# prompt) on embodiment unitree_g1_sonic, with BF16, with the opt-in int8 DiT
# weights (VLA_HIP_EXPERT_I8=1) and with int8 for the DiT FFN only
# (VLA_HIP_GR00T_I8_FFN=1 as well): all 78 dims (motion token 64, hands 2 x 7)
# on every step, cosine >= 0.9999, max|delta| <= 3e-2. Graph and eager runs of
# the squat set must agree bitwise. Without the GGUF the gate is skipped.
#
#   tests/run_gate_gr00t_sonic.sh [GGUF]   REGEN=1 rebuilds every ref.f32 with ./vla-oracle
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${GR00T_SONIC_GGUF:-${SONIC_CKPT:-/home/amd/HF-MODELS/gr00t-sonic}/gr00t-sonic.gguf}}
if [[ ! -f "$M" ]]; then
    echo "gate(gr00t-sonic): no $M, skipped"
    exit 0
fi
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
REGEN=${REGEN:-0}
export VLA_GR00T_EMBODIMENT=unitree_g1_sonic
MODES=(0 1 ffn)
mode_env() {
    case $1 in
        0) echo VLA_HIP_EXPERT_I8=0 ;;
        1) echo VLA_HIP_EXPERT_I8=1 ;;
        ffn) echo VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 ;;
    esac
}
mode_tag() {
    case $1 in
        1) echo /expert_i8 ;;
        ffn) echo /expert_i8_ffn ;;
    esac
}

fail=0
for d in tests/data/gr00t_sonic/*/; do
    d=${d%/}
    name=$(basename "$d")
    if [[ "$REGEN" == 1 ]]; then
        ./vla-oracle --gguf "$M" --inputs "$d" --out "$d/ref.f32" >/dev/null
    fi
    for i8 in "${MODES[@]}"; do
        out=$TMP/$name.$i8.f32
        # shellcheck disable=SC2046
        env $(mode_env $i8) ./vla-hip --gguf "$M" --inputs "$d" --out "$out" >/dev/null 2>&1
        $PY tests/compare.py "$d/ref.f32" "$out" --cols 132 --real 78 \
            --label "sonic/$name$(mode_tag $i8)" || fail=1
    done
done
for i8 in "${MODES[@]}"; do
    # shellcheck disable=SC2046
    env $(mode_env $i8) ./vla-hip --gguf "$M" --inputs tests/data/gr00t_sonic/squat --no-graph \
        --out "$TMP/eager.$i8.f32" >/dev/null 2>&1
    if ! cmp -s "$TMP/squat.$i8.f32" "$TMP/eager.$i8.f32"; then
        echo "[sonic/squat$(mode_tag $i8)] graph and eager outputs differ -> FAIL"
        fail=1
    fi
done
if [[ $fail == 0 ]]; then echo "gate(gr00t-sonic): PASS"; else echo "gate(gr00t-sonic): FAIL"; fi
exit $fail
