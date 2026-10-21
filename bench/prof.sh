#!/bin/bash
# Per-kernel time breakdown (eager mode) with rocprofv3.
#   bench/prof.sh INPUTS_DIR [GGUF]
set -euo pipefail
cd "$(dirname "$0")/.."
IN=${1:?inputs dir}
M=${2:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}
OUT=.cache/prof/$(date +%s%N)
mkdir -p "$OUT"
rocprofv3 --kernel-trace --stats -d "$OUT" -o run --output-format csv -- \
    ./vla-hip --gguf "$M" --inputs "$IN" --no-graph --bench 2 >/dev/null 2>&1
f=$(find "$OUT" -name "*kernel_stats.csv" | head -1)
# 1 first predict + 3 warmups + 2 timed runs
python3 - "$f" 6 <<'PY'
import csv, sys
# __amd_rocclr_* are load-time hipMemset fills, not part of predict
r = [x for x in csv.DictReader(open(sys.argv[1])) if not x['Name'].startswith('__amd_rocclr')]
n = int(sys.argv[2])
tot = sum(float(x['TotalDurationNs']) for x in r)
for x in sorted(r, key=lambda x: -float(x['TotalDurationNs']))[:int(__import__("os").environ.get("TOPN","14"))]:
    print(f"{float(x['TotalDurationNs'])/n/1e6:8.2f} ms/run {int(x['Calls'])//n:6d} calls "
          f"{float(x['AverageNs'])/1e3:8.1f} us  {x['Name'][:100]}")
print('kernel total ms/run', round(tot / n / 1e6, 2))
print('kernel launches/run', sum(int(x['Calls']) for x in r) // n)
PY
