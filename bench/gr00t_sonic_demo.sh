#!/bin/bash
# The simulation demo's web page from scratch (docs/gr00t-sonic.md, "Simulation demo"): one
# bench/gr00t_sonic_demo.py run for each engine behind the same Isaac-GR00T server, a clean
# video of each, the page, and a zip of it. Each run starts on a quiet GPU: no other /dev/kfd
# user, then 15 s with none arriving.
#
#   PY=.cache/sonic/loopenv/bin/python bench/gr00t_sonic_demo.sh [OUTDIR]
#
# ENGINES picks the runs (default "vla-hip vla.cpp-rocm vla.cpp-cpu"); the vla.cpp ones need
# VLA_CPP's build-rocm / build-cpu libvla.so (default ../vla.cpp) and are left out without it.
# vla.cpp's CPU engine runs 8 threads, on the client's cores 0-7. OUTDIR defaults to
# outputs/sonic_demo/web-<date>; the runs go to runs-<OUTDIR's name> next to it, the zip too.
# Falls and walks differ from run to run, so the page counts them over every runs-*/ session
# in that directory: run the script more than once for a count worth quoting.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
case $PY in /*) ;; */*) PY=$PWD/$PY ;; esac
VLA_CPP=${VLA_CPP:-$PWD/../vla.cpp}
ENGINES=${ENGINES:-vla-hip vla.cpp-rocm vla.cpp-cpu}
OUT=${1:-outputs/sonic_demo/web-$(date +%Y%m%d)}
RUNS=$(dirname "$OUT")/runs-$(basename "$OUT")
mkdir -p "$RUNS"
users() { fuser /dev/kfd 2> /dev/null | xargs || true; }
quiet() {
    while :; do
        while [ -n "$(users)" ]; do echo "# waiting: /dev/kfd held by $(users)"; sleep 5; done
        sleep 15
        [ -z "$(users)" ] && return 0
    done
}
main="" compare=()
for e in $ENGINES; do
    case $e in
        vla-hip) args=(--label vla-hip) ;;
        vla.cpp-rocm) lib=$VLA_CPP/build-rocm/libvla.so; args=(--label "vla.cpp ROCm" --oracle "$lib") ;;
        vla.cpp-cpu) lib=$VLA_CPP/build-cpu/libvla.so; args=(--label "vla.cpp CPU" --oracle "$lib") ;;
        *) echo "unknown engine $e" >&2; exit 1 ;;
    esac
    if [ "$e" != vla-hip ] && [ ! -f "$lib" ]; then echo "# $e: no $lib, left out"; continue; fi
    quiet
    echo "# $e $(date +%T)"
    VLA_N_THREADS=8 "$PY" bench/gr00t_sonic_demo.py run "${args[@]}" --log "$RUNS/$e.npz" | tail -6
    "$PY" bench/gr00t_sonic_demo.py render --clean "$RUNS/$e.npz" "$RUNS/$e.mp4"
    if [ "$e" = vla-hip ]; then main=$e; else compare+=(--compare "$RUNS/$e.npz:$RUNS/$e.mp4"); fi
done
[ -n "$main" ] || { echo "the page needs the vla-hip run" >&2; exit 1; }
# the falls and walks column counts every session recorded next to this one
"$PY" bench/gr00t_sonic_demo.py web "$RUNS/$main.npz" "$RUNS/$main.mp4" "$OUT" "${compare[@]}" \
    --history "$(dirname "$OUT")"/runs-*/*.npz
(cd "$(dirname "$OUT")" && rm -f "$(basename "$OUT").zip" && "$PY" -m zipfile -c "$(basename "$OUT").zip" "$(basename "$OUT")")
echo "page: $OUT/index.html, zip: $OUT.zip"
