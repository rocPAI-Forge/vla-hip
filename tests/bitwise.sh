#!/bin/bash
# Every gate input set through one vla-hip build, BF16 and with int8 expert /
# DiT weights: OUTDIR/<model>_<set>.<0|1>.f32 (SmolVLA 2 sets,
# pi0.5 8, GR00T N1.7 8, VLA-JEPA 8, BF16 and int8 each; TurboVLA 8 and
# VLA-Adapter 8, which have no int8 implementation; XR0 8, XR1 8, LingBot-VLA-V2 8 and X-VLA 8, BF16 and int8): 132 outputs;
# LingBot-VA's 8 recorded sessions, 6 outputs each, BF16 and FFN int8: 96 more.
# With REFDIR it compares each output with the file of the same
# name there and fails on any difference: the check behind "bitwise unchanged"
# in the ledgers. Outputs REFDIR does not have (a model added since) are
# listed as new and not compared. A model whose GGUF is missing is skipped
# (reported on stderr), on both sides.
#
#   BIN=/tmp/before/vla-hip tests/bitwise.sh /tmp/ref   # the build before a change
#   tests/bitwise.sh /tmp/new /tmp/ref                  # this build, compared
#
# Model files: VLA_GGUF (SmolVLA), PI05_GGUF, GR00T_GGUF, VLA_JEPA_GGUF,
# TURBOVLA_GGUF, VLA_ADAPTER_GGUF, XR0_GGUF, XR1_GGUF, LINGBOT_VLA2_GGUF, as for the gates.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?usage: tests/bitwise.sh OUTDIR [REFDIR]}
REF=${2:-}
BIN=${BIN:-./vla-hip}
S=${VLA_GGUF:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}
P=${PI05_GGUF:-/home/amd/HF-MODELS/pi05/pi05-libero.gguf}
G=${GR00T_GGUF:-/home/amd/HF-MODELS/gr00tn1d7/gr00tn1d7-libero-object.gguf}
J=${VLA_JEPA_GGUF:-/home/amd/HF-MODELS/vla-jepa/vla-jepa.gguf}
TV=${TURBOVLA_GGUF:-/home/amd/HF-MODELS/turbovla/turbovla-libero-f32.gguf}
VA=${VLA_ADAPTER_GGUF:-/home/amd/HF-MODELS/vla-adapter/vla-adapter-libero-object.gguf}
X0=${XR0_GGUF:-/home/amd/HF-MODELS/xr0/xr0.gguf}
X1=${XR1_GGUF:-/home/amd/HF-MODELS/xr1/xr1.gguf}
L2=${LINGBOT_VLA2_GGUF:-/home/amd/HF-MODELS/lingbot-vla2/lingbot-vla2.gguf}
XV=${XVLA_GGUF:-/home/amd/HF-MODELS/xvla-libero/xvla-libero.gguf}
mkdir -p "$OUT"

skip() { # GGUF NAME: a model whose file is missing is reported, not run
    [ -f "$1" ] && return 1
    echo "skipped: $2 (no $1)" >&2
}
run() { # GGUF INPUTS NAME
    skip "$1" "$3" && return
    for i8 in 0 1; do
        VLA_HIP_EXPERT_I8=$i8 "$BIN" --gguf "$1" --inputs "$2" --out "$OUT/$3.$i8.f32" \
            > /dev/null 2>&1 || { echo "run failed: $3, int8 $i8" >&2; exit 1; }
    done
}
for d in tests/data/front tests/data/rand2v; do run "$S" "$d" "smol_$(basename "$d")"; done
for d in tests/data/pi05_2v tests/data/pi05_gate/*/; do
    d=${d%/}
    run "$P" "$d" "pi05_$(basename "$d")"
done
for d in tests/data/gr00t_gate/*/; do
    d=${d%/}
    run "$G" "$d" "gr00t_$(basename "$d")"
done
for d in tests/data/vlajepa_gate/*/; do
    d=${d%/}
    run "$J" "$d" "vlajepa_$(basename "$d")"
done
run1() { # GGUF INPUTS NAME (no int8 implementation)
    skip "$1" "$3" && return
    "$BIN" --gguf "$1" --inputs "$2" --out "$OUT/$3.0.f32" > /dev/null 2>&1 \
        || { echo "run failed: $3" >&2; exit 1; }
}
for d in tests/data/turbovla_gate/*/; do d=${d%/}; run1 "$TV" "$d" "turbovla_$(basename "$d")"; done
for d in tests/data/vla_adapter_gate/*/; do d=${d%/}; run1 "$VA" "$d" "vla_adapter_$(basename "$d")"; done
for d in tests/data/xr0_gate/*/; do d=${d%/}; run "$X0" "$d" "xr0_$(basename "$d")"; done
for d in tests/data/xr1_gate/*/; do d=${d%/}; run "$X1" "$d" "xr1_$(basename "$d")"; done
# LINGBOT_VLA2_GGUF=none for a build before LingBot-VLA-V2
for d in tests/data/lingbot_vla2_gate/*/; do d=${d%/}; run "$L2" "$d" "lingbot_vla2_$(basename "$d")"; done
# XVLA_GGUF=none for a build before X-VLA
for d in tests/data/xvla_gate/*/; do d=${d%/}; run "$XV" "$d" "xvla_$(basename "$d")"; done
# LingBot-VA: lingbot-hip beside BIN over the recorded LIBERO-10 sessions (BF16 and FFN int8):
# lingbot_<task>_<request>_<act|lat>.<0|1>.f32. Skipped when its GGUF or the sessions are missing.
LB=${LINGBOT_GGUF:-/home/amd/HF-MODELS/lingbot-va/lingbot_va_transformer_bf16.gguf}
LBS=${LINGBOT_GATE:-outputs/lingbot/gate}
LBBIN=${LBBIN:-$(dirname "$BIN")/lingbot-hip}
if [ -f "$LB" ] && [ -x "$LBBIN" ] && ls "$LBS"/t*/manifest.txt > /dev/null 2>&1; then
    for d in "$LBS"/t*/; do
        d=${d%/}
        for i8 in 0 1; do
            VLA_HIP_EXPERT_I8=$i8 "$LBBIN" --gguf "$LB" --session "$d" --out "$OUT/lingbot_$(basename "$d")" \
                --tag $i8 --quiet > /dev/null 2>&1 || { echo "run failed: lingbot $d, int8 $i8" >&2; exit 1; }
        done
    done
fi
n=$(find "$OUT" -maxdepth 1 -name '*.f32' | wc -l)
echo "$n outputs in $OUT"
[ -z "$REF" ] && exit 0

bad=0 new=0
for f in "$OUT"/*.f32; do
    b=$(basename "$f")
    if [ ! -f "$REF/$b" ]; then
        new=$((new + 1))
    elif ! cmp -s "$f" "$REF/$b"; then
        echo "differs: $b"
        bad=$((bad + 1))
    fi
done
[ "$new" -gt 0 ] && echo "$new new outputs (not in $REF), not compared"
echo "$((n - new - bad)) of $((n - new)) bitwise equal to $REF"
[ "$bad" -eq 0 ]
