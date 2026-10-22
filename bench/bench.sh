#!/bin/bash
# End-to-end latency for every tests/data case, in ms:
#   graph   HIP graph replay, p50 (what a caller sees)
#   eager   per-kernel launches, p50, split into vision / prefix / denoise with
#           events at the phase boundaries (a graph replay cannot be split)
#   cpu     vla.cpp CPU oracle, mean, split into vision / prefix / denoise. The
#           prefix / denoise split needs a vla.cpp build with VLA_TIMING_SPLIT
#           (same graph run as two node ranges, actions bitwise unchanged);
#           without it those columns show "-" and c_p+d holds the combined time
#   bench/bench.sh [GGUF] [RUNS]          (CPU_RUNS=0 skips the oracle)
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}
N=${2:-30}
CPU_RUNS=${CPU_RUNS:-5}

field() { sed -n "s/.*$1=\([0-9.]*\).*/\1/p" | head -1; }

row() { printf "%-8s | %7s | %7s %7s %7s %7s | %7s %7s %7s %7s %7s | %7s\n" "$@"; }
row case graph eager vision prefix denoise cpu c_vis c_pre c_den c_p+d speedup
for d in tests/data/*/; do
    c=$(basename "$d")
    [[ "$c" == pi05* ]] && continue
    g=$(./vla-hip --gguf "$M" --inputs "$d" --bench "$N" 2>/dev/null | grep vla_hip_ms)
    e=$(./vla-hip --gguf "$M" --inputs "$d" --bench "$N" --no-graph --phase 2>/dev/null)
    ph=$(grep vla_hip_phase_ms <<<"$e")
    gp=$(field p50 <<<"$g")
    cpu=- cv=- cpre=- cden=- ci=- sp=-
    if [ "$CPU_RUNS" -gt 0 ] && [ -x ./vla-oracle ]; then
        o=$(VLA_TIMING_SPLIT=1 ./vla-oracle --gguf "$M" --inputs "$d" --bench "$CPU_RUNS" 2>/dev/null)
        cpu=$(grep oracle_cpu_ms <<<"$o" | field mean)
        cp=$(grep oracle_cpu_phase_ms <<<"$o")
        cv=$(field vision <<<"$cp")
        ci=$(field inference <<<"$cp")
        cpre=$(field prefill <<<"$cp")
        cden=$(field denoise <<<"$cp")
        sp=$(python3 -c "print(f'{$cpu/$gp:.1f}x')")
    fi
    row "$c" "$gp" "$(grep vla_hip_ms <<<"$e" | field p50)" "$(field vision <<<"$ph")" \
        "$(field prefix <<<"$ph")" "$(field denoise <<<"$ph")" "$cpu" "$cv" "${cpre:--}" \
        "${cden:--}" "$ci" "$sp"
done
