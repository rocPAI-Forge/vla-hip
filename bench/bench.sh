#!/bin/bash
# End-to-end latency for every tests/data case: HIP graph, HIP eager (with the
# vision / prefix / denoise split) and the vla.cpp CPU oracle on the same inputs.
#   bench/bench.sh [GGUF] [RUNS]          (CPU_RUNS=0 skips the oracle)
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}
N=${2:-30}
CPU_RUNS=${CPU_RUNS:-5}

field() { sed -n "s/.*$1=\([0-9.]*\).*/\1/p" | head -1; }

printf "%-8s %10s %10s %10s %8s %8s %8s %10s %8s\n" case graph_p50 graph_min eager_p50 vision \
    prefix denoise cpu_min speedup
for d in tests/data/*/; do
    c=$(basename "$d")
    g=$(./vla-hip --gguf "$M" --inputs "$d" --bench "$N" 2>/dev/null | grep vla_hip_ms)
    e=$(./vla-hip --gguf "$M" --inputs "$d" --bench "$N" --no-graph --phase 2>/dev/null)
    ph=$(grep vla_hip_phase_ms <<<"$e")
    gp=$(field p50 <<<"$g")
    cpu=-
    sp=-
    if [ "$CPU_RUNS" -gt 0 ] && [ -x ./vla-oracle ]; then
        cpu=$(./vla-oracle --gguf "$M" --inputs "$d" --bench "$CPU_RUNS" 2>/dev/null |
            grep oracle_cpu_ms | field min)
        sp=$(python3 -c "print(f'{$cpu/$gp:.1f}x')")
    fi
    printf "%-8s %10s %10s %10s %8s %8s %8s %10s %8s\n" "$c" "$gp" "$(field min <<<"$g")" \
        "$(grep vla_hip_ms <<<"$e" | field p50)" "$(field vision <<<"$ph")" \
        "$(field prefix <<<"$ph")" "$(field denoise <<<"$ph")" "$cpu" "$sp"
done
