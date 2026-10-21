#!/bin/bash
# End-to-end latency for every tests/data case, in ms:
#   graph   HIP graph replay, p50 (what a caller sees)
#   eager   per-kernel launches, p50, split into vision / prefix / denoise with
#           events at the phase boundaries (a graph replay cannot be split)
#   cpu     vla.cpp CPU oracle, mean, split into vision / prefix+denoise
#           (vla.cpp reports prefix and denoise together as "inference")
#   bench/bench.sh [GGUF] [RUNS]          (CPU_RUNS=0 skips the oracle)
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}
N=${2:-30}
CPU_RUNS=${CPU_RUNS:-5}

field() { sed -n "s/.*$1=\([0-9.]*\).*/\1/p" | head -1; }

printf "%-8s | %7s | %7s %7s %7s %7s | %7s %7s %7s | %7s\n" case graph eager vision prefix \
    denoise cpu c_vis c_p+d speedup
for d in tests/data/*/; do
    c=$(basename "$d")
    g=$(./vla-hip --gguf "$M" --inputs "$d" --bench "$N" 2>/dev/null | grep vla_hip_ms)
    e=$(./vla-hip --gguf "$M" --inputs "$d" --bench "$N" --no-graph --phase 2>/dev/null)
    ph=$(grep vla_hip_phase_ms <<<"$e")
    gp=$(field p50 <<<"$g")
    cpu=- cv=- ci=- sp=-
    if [ "$CPU_RUNS" -gt 0 ] && [ -x ./vla-oracle ]; then
        o=$(./vla-oracle --gguf "$M" --inputs "$d" --bench "$CPU_RUNS" 2>&1)
        cpu=$(grep oracle_cpu_ms <<<"$o" | field mean)
        read -r cv ci < <(sed -n 's/.*(vision \([0-9.]*\), inference \([0-9.]*\)).*/\1 \2/p' <<<"$o" |
            awk '{v += $1; i += $2; n++} END {printf "%.1f %.1f\n", v / n, i / n}')
        sp=$(python3 -c "print(f'{$cpu/$gp:.1f}x')")
    fi
    printf "%-8s | %7s | %7s %7s %7s %7s | %7s %7s %7s | %7s\n" "$c" "$gp" \
        "$(grep vla_hip_ms <<<"$e" | field p50)" "$(field vision <<<"$ph")" \
        "$(field prefix <<<"$ph")" "$(field denoise <<<"$ph")" "$cpu" "$cv" "$ci" "$sp"
done
