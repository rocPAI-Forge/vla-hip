#!/bin/bash
# Numeric gate for pi05 vs the vla.cpp CPU reference: every input set in
# tests/data/pi05_2v and tests/data/pi05_gate/* (tests/gen_pi05_gate.py), with
# BF16 and with the opt-in int8 expert weights.
#
# The gripper (dim 6) is compared by sign; steps where either side sits between
# its two modes (|value| < 0.8) are left out, at most 5 per input set. The arm
# dims (0-5) must stay within max|delta| <= 3e-2 and the cosine >= 0.9999. See
# tests/compare.py and docs/pi05.md#gate.
#
# pi05 has no HIP graph path yet: the fixture is run twice per mode to check
# run-to-run determinism.
#
#   tests/run_gate_pi05.sh [GGUF]     REGEN=1 rebuilds every ref.f32 with ./vla-oracle
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${PI05_GGUF:-/home/amd/HF-MODELS/pi05/pi05-libero.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
REGEN=${REGEN:-0}
CMP=(--gripper-dim 6 --gripper-tau 0.8 --max-ambiguous 5)

fail=0
for d in tests/data/pi05_2v tests/data/pi05_gate/*/; do
    d=${d%/}
    name=$(basename "$d")
    if [[ "$REGEN" == 1 ]]; then
        ./vla-oracle --gguf "$M" --inputs "$d" --out "$d/ref.f32" >/dev/null
    fi
    for i8 in 0 1; do
        tag=$name$([[ $i8 == 1 ]] && echo /expert_i8 || true)
        out=$TMP/$name.$i8.f32
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --out "$out" >/dev/null 2>&1
        $PY tests/compare.py "$d/ref.f32" "$out" --label "$tag" "${CMP[@]}" || fail=1
    done
done
for i8 in 0 1; do
    VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs tests/data/pi05_2v \
        --out "$TMP/rerun.$i8.f32" >/dev/null 2>&1
    if ! cmp -s "$TMP/pi05_2v.$i8.f32" "$TMP/rerun.$i8.f32"; then
        echo "[pi05_2v$([[ $i8 == 1 ]] && echo /expert_i8 || true)] two runs differ -> FAIL"
        fail=1
    fi
done
# python binding and prefix reuse against the BF16 outputs above (needs libvla_hip.so)
$PY tests/test_python.py --gguf "$M" --outputs "$TMP" 2>&1 | grep '^\[python\]' || fail=1
if [[ $fail == 0 ]]; then echo "gate(pi05): PASS"; else echo "gate(pi05): FAIL"; fi
exit $fail
