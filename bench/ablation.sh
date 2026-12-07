#!/bin/bash
# Ablation ladder: each step turns one optimization on, from the reference
# paths the engine still carries to the default build, measured as bench/ab.sh
# measures (IDLE s of GPU idle before every run, ROUNDS rounds, medians of
# p50; graph steps 30 replays, eager steps 30 calls, pi0.5 50 calls).
#
#   SmolVLA, 2 views:  hipBLAS GEMMs + f32 attention, eager
#                      -> packed WMMA GEMMs           (VLA_HIP_ATTN_F32=1, eager)
#                      -> fused fp16 attention        (eager)
#                      -> one HIP graph               (default)
#                      -> int8 expert weights         (VLA_HIP_EXPERT_I8=1)
#   pi0.5, 10 x 50 (eager by design): hipBLAS + f32 attention -> packed GEMMs
#                      -> fused attention (default) -> int8 expert
#   GR00T N1.7, 2 views: eager -> HIP graph (default) -> int8 DiT
#   VLA-JEPA, 2 views: f32 ViT attention, eager -> HIP graph -> fp16 WMMA ViT
#                      attention (default) -> int8 DiT
#
#   bench/ablation.sh [-r ROUNDS] [-i IDLE] [-o LOG] [BIN]
#
# Model files as for the gates (VLA_GGUF, PI05_GGUF, GR00T_GGUF, VLA_JEPA_GGUF).
set -euo pipefail
cd "$(dirname "$0")/.."
R=3 IDLE=15 LOG=
while getopts "r:i:o:" o; do
    case $o in r) R=$OPTARG ;; i) IDLE=$OPTARG ;; o) LOG=$OPTARG ;; *) exit 2 ;; esac
done
shift $((OPTIND - 1))
BIN=${1:-./vla-hip}
LOG=${LOG:-outputs/ablation/$(date +%Y%m%d-%H%M%S).log}
mkdir -p "$(dirname "$LOG")"
S=${VLA_GGUF:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}
P=${PI05_GGUF:-/home/amd/HF-MODELS/pi05/pi05-libero.gguf}
G=${GR00T_GGUF:-/home/amd/HF-MODELS/gr00tn1d7/gr00tn1d7-libero-object.gguf}
J=${VLA_JEPA_GGUF:-/home/amd/HF-MODELS/vla-jepa/vla-jepa.gguf}

# name|gguf|inputs|env|args
cases=(
    "smol_2v.1_blas_f32attn_eager|$S|tests/data/rand2v|VLA_HIP_BLAS=1|--no-graph --bench 30"
    "smol_2v.2_packed_gemm|$S|tests/data/rand2v|VLA_HIP_ATTN_F32=1|--no-graph --bench 30"
    "smol_2v.3_fused_attn|$S|tests/data/rand2v||--no-graph --bench 30"
    "smol_2v.4_graph|$S|tests/data/rand2v||--bench 30"
    "smol_2v.5_int8|$S|tests/data/rand2v|VLA_HIP_EXPERT_I8=1|--bench 30"
    "pi05_10x50.1_blas_f32attn|$P|tests/data/pi05_2v|VLA_HIP_BLAS=1|--bench 50"
    "pi05_10x50.2_packed_gemm|$P|tests/data/pi05_2v|VLA_HIP_ATTN_F32=1|--bench 50"
    "pi05_10x50.3_fused_attn|$P|tests/data/pi05_2v||--bench 50"
    "pi05_10x50.4_int8|$P|tests/data/pi05_2v|VLA_HIP_EXPERT_I8=1|--bench 50"
    "gr00t_2v.1_eager|$G|tests/data/gr00t_gate/front||--no-graph --bench 30"
    "gr00t_2v.2_graph|$G|tests/data/gr00t_gate/front||--bench 30"
    "gr00t_2v.3_int8|$G|tests/data/gr00t_gate/front|VLA_HIP_EXPERT_I8=1|--bench 30"
    "vlajepa_2v.1_f32vit_eager|$J|tests/data/vlajepa_gate/front|VLA_HIP_VIT_FLASH=0|--no-graph --bench 30"
    "vlajepa_2v.2_graph|$J|tests/data/vlajepa_gate/front|VLA_HIP_VIT_FLASH=0|--bench 30"
    "vlajepa_2v.3_fp16_vit|$J|tests/data/vlajepa_gate/front||--bench 30"
    "vlajepa_2v.4_int8|$J|tests/data/vlajepa_gate/front|VLA_HIP_EXPERT_I8=1|--bench 30"
)

kfd_users() { fuser /dev/kfd 2> /dev/null | xargs || true; }
{
    echo "# bench/ablation.sh $(date -Iseconds) rounds=$R idle=${IDLE}s"
    echo "# env rocm=$(cat "${ROCM_PATH:-/opt/rocm}/.info/version" 2> /dev/null || echo unknown) kernel=$(uname -r)"
    echo "# BIN = $BIN ($(git describe --tags --always --dirty 2> /dev/null || echo unknown))"
} | tee "$LOG"
for r in $(seq "$R"); do
    for c in "${cases[@]}"; do
        IFS='|' read -r name gguf dir env args <<< "$c"
        sleep "$IDLE"
        busy=$(kfd_users)
        # shellcheck disable=SC2086
        o=$(env $env "$BIN" --gguf "$gguf" --inputs "$dir" $args 2> /dev/null || true)
        v=$(grep -m1 vla_hip_ms <<< "$o" | grep -oE "p(50|95)=[0-9.]+" | xargs || true)
        echo "$name r$r ${v:-failed}${busy:+ (kfd busy: $busy)}" | tee -a "$LOG"
    done
done
python3 - "$LOG" << 'EOF' | tee -a "$LOG"
import re, statistics, sys
runs = {}
for line in open(sys.argv[1]):
    m = re.match(r"(\S+) r\d+ p50=([0-9.]+)", line)
    if m:
        runs.setdefault(m.group(1), []).append(float(m.group(2)))
print("# medians of p50 (ms); step speed-up against the previous step of the same model")
prev = {}
for name, v in runs.items():
    model = name.split(".")[0]
    med = statistics.median(v)
    step = f"  x{prev[model] / med:.2f}" if model in prev else ""
    print(f"{name:34s} {med:9.2f}{step}")
    prev[model] = med
EOF
