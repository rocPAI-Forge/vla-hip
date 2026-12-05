#!/bin/bash
# Numeric gate: vla-hip actions vs the vla.cpp CPU reference (ref.f32) for
# every input set under tests/data, with the default BF16 expert and with the
# opt-in int8 expert (VLA_HIP_EXPERT_I8=1, same bar). Graph and eager runs
# must also agree bitwise. --regen rebuilds ref.f32 with ./vla-oracle first.
#
#   tests/run_gate.sh [--regen] [GGUF]
set -euo pipefail
cd "$(dirname "$0")/.."
REGEN=0
if [[ "${1:-}" == "--regen" ]]; then REGEN=1; shift; fi
M=${1:-${VLA_GGUF:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}}
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT

fail=0
for d in tests/data/*/; do
    d=${d%/}
    name=$(basename "$d")
    [[ "$name" == pi05* || "$name" == gr00t* || "$name" == vlajepa* \
       || "$name" == turbovla* || "$name" == vla_adapter* || "$name" == xr0* || "$name" == xr1* \
       || "$name" == lingbot_vla2* || "$name" == xvla* ]] && continue
    if [[ $REGEN == 1 ]]; then
        ./vla-oracle --gguf "$M" --inputs "$d" --out "$d/ref.f32" >/dev/null
    fi
    for i8 in 0 1; do
        tag=$name; [[ $i8 == 1 ]] && tag="$name i8"
        out="$TMP/$name.i8$i8"
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --out "$out.graph.f32" >/dev/null 2>&1
        VLA_HIP_EXPERT_I8=$i8 ./vla-hip --gguf "$M" --inputs "$d" --out "$out.eager.f32" --no-graph \
            >/dev/null 2>&1
        $PY tests/compare.py "$d/ref.f32" "$out.graph.f32" --label "$tag" || fail=1
        if ! cmp -s "$out.graph.f32" "$out.eager.f32"; then
            echo "[$tag] graph and eager outputs differ -> FAIL"
            fail=1
        fi
    done
done
# float32 views through the python binding (needs libvla_hip.so)
for d in tests/data/front tests/data/rand2v; do
    $PY tests/test_python.py --gguf "$M" --f32-views "$d" 2>&1 | grep '^\[python\]' || fail=1
done
if [[ $fail == 0 ]]; then echo "gate: PASS"; else echo "gate: FAIL"; fi
exit $fail
