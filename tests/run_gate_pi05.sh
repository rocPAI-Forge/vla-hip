#!/bin/bash
# Numeric gate for pi05 vs vla.cpp CPU reference.
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-${PI05_GGUF:-/home/amd/HF-MODELS/pi05/pi05-libero.gguf}}
D=tests/data/pi05_2v
PY=python3
[[ -x .venv/bin/python ]] && PY=.venv/bin/python
TMP=$(mktemp -d)
trap 'rm -r -- "$TMP"' EXIT
REGEN=${REGEN:-0}
[[ "${REGEN}" == 1 ]] && ./vla-oracle --gguf "$M" --inputs "$D" --out "$D/ref.f32" >/dev/null
./vla-hip --gguf "$M" --inputs "$D" --out "$TMP/graph.f32" >/dev/null 2>&1
./vla-hip --gguf "$M" --inputs "$D" --out "$TMP/eager.f32" --no-graph >/dev/null 2>&1
$PY tests/compare.py "$D/ref.f32" "$TMP/graph.f32" --label pi05_2v
if ! cmp -s "$TMP/graph.f32" "$TMP/eager.f32"; then
    echo "gate(pi05): graph and eager differ -> FAIL"
    exit 1
fi
echo "gate(pi05): PASS"
