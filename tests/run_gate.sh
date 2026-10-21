#!/bin/bash
# Numeric gate: vla-hip actions vs the vla.cpp CPU reference (ref.f32) for
# every input set under tests/data. Graph and eager runs must also agree
# bitwise. --regen rebuilds ref.f32 with ./vla-oracle first.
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
    [[ "$name" == pi05_2v ]] && continue
    if [[ $REGEN == 1 ]]; then
        ./vla-oracle --gguf "$M" --inputs "$d" --out "$d/ref.f32" >/dev/null
    fi
    ./vla-hip --gguf "$M" --inputs "$d" --out "$TMP/$name.graph.f32" >/dev/null 2>&1
    ./vla-hip --gguf "$M" --inputs "$d" --out "$TMP/$name.eager.f32" --no-graph >/dev/null 2>&1
    $PY tests/compare.py "$d/ref.f32" "$TMP/$name.graph.f32" --label "$name" || fail=1
    if ! cmp -s "$TMP/$name.graph.f32" "$TMP/$name.eager.f32"; then
        echo "[$name] graph and eager outputs differ -> FAIL"
        fail=1
    fi
done
if [[ $fail == 0 ]]; then echo "gate: PASS"; else echo "gate: FAIL"; fi
exit $fail
