#!/bin/bash
# Energy per inference from the APU's socket power (amdgpu PPT, which covers the
# CPU cores, the GPU and the memory controller of this one-chip system), for
# vla-hip and vla.cpp's CPU and ROCm engines on the same inputs.
#
# A case is one process running enough calls for ~15 s. Before it the machine
# sits idle for IDLE s, the last 10 s of which give the idle power. During the
# run PPT is sampled every 100 ms; the first WARM s (model load, warmups) are
# dropped. Energy per inference = mean power x the engine's own per-call time
# (vla-hip p50, vla.cpp's mean), and the same above idle. One round per case
# unless -r; the summary takes medians.
#
#   bench/energy.sh [-r ROUNDS] [-i IDLE] [-s SETS] [-o LOG]
#
# Sets: smolvla (2 views), pi05 (10 x 50), gr00t (2 views). Engines per set:
# vla-hip BF16, vla-hip int8, vla.cpp CPU (./vla-oracle), vla.cpp ROCm
# (./vla-oracle-rocm, skipped when missing). Model files as for the gates.
set -euo pipefail
cd "$(dirname "$0")/.."
R=1 IDLE=30 SETS=smolvla,pi05,gr00t LOG=
while getopts "r:i:s:o:" o; do
    case $o in r) R=$OPTARG ;; i) IDLE=$OPTARG ;; s) SETS=$OPTARG ;; o) LOG=$OPTARG ;; *) exit 2 ;; esac
done
LOG=${LOG:-outputs/energy/$(date +%Y%m%d-%H%M%S).log}
mkdir -p "$(dirname "$LOG")"
PPT=$(ls /sys/class/drm/card*/device/hwmon/hwmon*/power1_average | head -1)
WARM=${WARM:-8}
S=${VLA_GGUF:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}
P=${PI05_GGUF:-/home/amd/HF-MODELS/pi05/pi05-libero.gguf}
G=${GR00T_GGUF:-/home/amd/HF-MODELS/gr00tn1d7/gr00tn1d7-libero-object.gguf}
I8=VLA_HIP_EXPERT_I8=1

# name|set|binary|gguf|inputs|env|calls
cases=(
    "smol_2v.vla-hip|smolvla|./vla-hip|$S|tests/data/rand2v||300"
    "smol_2v.vla-hip-int8|smolvla|./vla-hip|$S|tests/data/rand2v|$I8|300"
    "smol_2v.vlacpp-cpu|smolvla|./vla-oracle|$S|tests/data/rand2v||30"
    "smol_2v.vlacpp-rocm|smolvla|./vla-oracle-rocm|$S|tests/data/rand2v||40"
    "pi05_10x50.vla-hip|pi05|./vla-hip|$P|tests/data/pi05_2v||120"
    "pi05_10x50.vla-hip-int8|pi05|./vla-hip|$P|tests/data/pi05_2v|$I8|120"
    "pi05_10x50.vlacpp-cpu|pi05|./vla-oracle|$P|tests/data/pi05_2v||10"
    "pi05_10x50.vlacpp-rocm|pi05|./vla-oracle-rocm|$P|tests/data/pi05_2v||40"
    "gr00t_2v.vla-hip|gr00t|./vla-hip|$G|tests/data/gr00t_gate/front||200"
    "gr00t_2v.vla-hip-int8|gr00t|./vla-hip|$G|tests/data/gr00t_gate/front|$I8|250"
    "gr00t_2v.vlacpp-cpu|gr00t|./vla-oracle|$G|tests/data/gr00t_gate/front||25"
    "gr00t_2v.vlacpp-rocm|gr00t|./vla-oracle-rocm|$G|tests/data/gr00t_gate/front||60"
)

sample() { # sample SECONDS -> mean W of PPT every 100 ms
    python3 - "$PPT" "$1" << 'EOF'
import sys, time
path, secs = sys.argv[1], float(sys.argv[2])
v, t0 = [], time.time()
while time.time() - t0 < secs:
    v.append(int(open(path).read()) / 1e6)
    time.sleep(0.1)
print(f"{sum(v) / len(v):.2f}")
EOF
}

{
    echo "# bench/energy.sh $(date -Iseconds) rounds=$R idle=${IDLE}s warm=${WARM}s sensor=$PPT (PPT, socket power)"
    echo "# build $(git describe --tags --always --dirty 2> /dev/null || echo unknown)"
} | tee "$LOG"
for r in $(seq "$R"); do
    for c in "${cases[@]}"; do
        IFS='|' read -r name set bin gguf dir env calls <<< "$c"
        [[ ",$SETS," == *",$set,"* ]] || continue
        [ -x "$bin" ] || { echo "$name r$r skipped (no $bin)" | tee -a "$LOG"; continue; }
        sleep $((IDLE > 10 ? IDLE - 10 : 0))
        idle_w=$(sample 10)
        out=$(mktemp)
        # shellcheck disable=SC2086
        env $env "$bin" --gguf "$gguf" --inputs "$dir" --bench "$calls" > "$out" 2> /dev/null &
        pid=$!
        sleep "$WARM"
        samples=$(mktemp)
        while kill -0 "$pid" 2> /dev/null; do
            echo "$(($(cat "$PPT") / 1000))" >> "$samples"
            sleep 0.1
        done
        wait "$pid" || true
        run_w=$(awk '{s += $1; n++} END {if (n) printf "%.2f", s / n / 1000; else print "nan"}' "$samples")
        n=$(wc -l < "$samples")
        ms=$(grep -oE "vla_hip_ms .*p50=[0-9.]+" "$out" | grep -oE "p50=[0-9.]+" | cut -d= -f2 || true)
        [ -n "$ms" ] || ms=$(grep -oE "oracle_cpu_ms .*mean=[0-9.]+" "$out" | grep -oE "mean=[0-9.]+" | cut -d= -f2 || true)
        rm -f "$out" "$samples"
        echo "$name r$r ms=${ms:-nan} idle_w=$idle_w run_w=$run_w samples=$n" | tee -a "$LOG"
    done
done
python3 - "$LOG" << 'EOF' | tee -a "$LOG"
import re, statistics, sys
rows = {}
for line in open(sys.argv[1]):
    m = re.match(r"(\S+) r\d+ ms=([0-9.]+) idle_w=([0-9.]+) run_w=([0-9.]+) samples=(\d+)", line)
    if m:
        rows.setdefault(m.group(1), []).append([float(m.group(i)) for i in (2, 3, 4)])
print("# medians: ms per call, idle W, run W, J per inference, J above idle")
for name, v in rows.items():
    ms, idle, run = (statistics.median(x[i] for x in v) for i in range(3))
    print(f"{name:28s} {ms:9.2f} ms {idle:6.1f} W {run:6.1f} W {run * ms / 1e3:8.3f} J {(run - idle) * ms / 1e3:8.3f} J")
EOF
