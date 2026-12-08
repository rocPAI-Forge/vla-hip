#!/bin/bash
# End-to-end latency the way the ledgers measure it. A run is one vla-hip
# process: 30 HIP graph replays (pi0.5, which runs eagerly: 50 calls; phase
# cases: 20 eager calls with events at the phase boundaries) after its warmups.
# Before every run the GPU sits idle for IDLE seconds, and the log flags a run
# that started while another process had /dev/kfd open. With -w WAIT a run
# waits instead: until no other process has /dev/kfd open, then IDLE seconds
# with none arriving; the script exits 1 when that takes more than WAIT
# seconds. Neither sees CPU-only jobs (vla.cpp's CPU engine, say), which share
# the memory bandwidth on this APU. Each case runs ROUNDS times and the
# summary takes the medians. With two builds the runs alternate, A B A B ...,
# so both see the same thermal and power state, and the summary adds B - A.
#
#   bench/ab.sh [-r ROUNDS] [-i IDLE] [-w WAIT] [-s SETS] [-o LOG] BIN [BIN2]
#
# Defaults: 3 rounds, 15 s idle, no waiting, sets smolvla,pi05,gr00t,vlajepa,turbovla,vla_adapter,xr0,xr1,lingbot_vla2,xvla,
# log in outputs/ab/<time>.log. Sets, comma-separated:
#   smolvla      1 / 2 / 3 cameras (3: 48 tokens), BF16 and int8 expert; phases
#   pi05         10 steps x 50 and x 10 actions at 50 tokens, x 10 at Thor's 13
#                tokens, BF16 and int8 expert; phases
#   pi05-shapes  the other pi0.5 rows of docs/pi05-comparison.md: 62 / 144 /
#                200 tokens, 3 image slots, 5 steps; phases
#   gr00t        2 views and 1 view, BF16 and int8 DiT; phases
#   gr00t-sonic  GR00T N1.7 on the GEAR-SONIC checkpoint: one ego view, 73
#                and 76 tokens, BF16, int8 DiT and int8 DiT FFN only, 4 and
#                2 steps; phases
#   vlajepa      the same for VLA-JEPA
#   turbovla     TurboVLA, 2 views (int8 not implemented); phases
#   vla_adapter  VLA-Adapter, 2 views and 1 view (int8 not implemented); phases
#   xr0          Xiaomi-Robotics-0, 2 views, BF16 and int8 DiT; phases
#   xr1          Xiaomi-Robotics-1, 3 views (257 tokens), BF16 and int8 DiT; phases
#   lingbot_vla2 LingBot-VLA-V2 (RoboTwin), 3 views, 12 prompt ids (226 prefix rows), BF16
#                and int8 expert; phases
#   xvla         X-VLA (LIBERO, domain 3), 2 views, 50 prompt ids, BF16 and int8 action
#                transformer; phases
#   lingbot      LingBot-VA (not in the default sets), BF16 and FFN-int8: one lingbot-hip
#                process beside each BIN (<dir of BIN>/lingbot-hip) runs 15 chunks to fill
#                the KV cache, then 10 timed, each a predict (video 20 steps with CFG,
#                actions 50) and a cache update on its own output; p50 / p95 of the 10
# Inputs that tests/data lacks are built in AB_INPUTS (.cache/ab_inputs) from
# the fixtures, as the docs describe them: extra views copy the first view,
# longer prompts tile the fixture's ids, the 13 tokens are Thor's. Model
# files: VLA_GGUF (SmolVLA), PI05_GGUF, GR00T_GGUF, GR00T_SONIC_GGUF,
# VLA_JEPA_GGUF, TURBOVLA_GGUF, VLA_ADAPTER_GGUF, XR0_GGUF, XR1_GGUF,
# LINGBOT_VLA2_GGUF, XVLA_GGUF, as for the gates. Each pi0.5 shape, SmolVLA's 3 cameras at
# 48 tokens and the gr00t-sonic set rerun the work of a measurement elsewhere
# (FlashRT, NVIDIA, VLA-HWBench, GEAR-SONIC PyTorch ROCm baseline):
# docs/pi05-comparison.md, "Matching the work", says which and what still
# differs.
set -euo pipefail
cd "$(dirname "$0")/.."
R=3 IDLE=15 WAIT=0 SETS=smolvla,pi05,gr00t,vlajepa,turbovla,vla_adapter,xr0,xr1,lingbot_vla2,xvla LOG=
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 1; }
while getopts "r:i:w:s:o:h" o; do
    case $o in
        r) R=$OPTARG ;;
        i) IDLE=$OPTARG ;;
        w) WAIT=$OPTARG ;;
        s) SETS=$OPTARG ;;
        o) LOG=$OPTARG ;;
        *) usage ;;
    esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] && [ $# -le 2 ] && [[ $WAIT =~ ^[0-9]+$ ]] || usage
BINS=("$@")
LAB=(A B)
S=${VLA_GGUF:-/home/amd/HF-MODELS/smolvla/smolvla-libero.gguf}
P=${PI05_GGUF:-/home/amd/HF-MODELS/pi05/pi05-libero.gguf}
G=${GR00T_GGUF:-/home/amd/HF-MODELS/gr00tn1d7/gr00tn1d7-libero-object.gguf}
GS=${GR00T_SONIC_GGUF:-${SONIC_CKPT:-/home/amd/HF-MODELS/gr00t-sonic}/gr00t-sonic.gguf}
J=${VLA_JEPA_GGUF:-/home/amd/HF-MODELS/vla-jepa/vla-jepa.gguf}
TV=${TURBOVLA_GGUF:-/home/amd/HF-MODELS/turbovla/turbovla-libero-f32.gguf}
LB=${LINGBOT_GGUF:-/home/amd/HF-MODELS/lingbot-va/lingbot_va_transformer_bf16.gguf}
LBS=${LINGBOT_GATE:-outputs/lingbot/gate}/t0
VA=${VLA_ADAPTER_GGUF:-/home/amd/HF-MODELS/vla-adapter/vla-adapter-libero-object.gguf}
X0=${XR0_GGUF:-/home/amd/HF-MODELS/xr0/xr0.gguf}
X1=${XR1_GGUF:-/home/amd/HF-MODELS/xr1/xr1.gguf}
L2=${LINGBOT_VLA2_GGUF:-/home/amd/HF-MODELS/lingbot-vla2/lingbot-vla2.gguf}
XV=${XVLA_GGUF:-/home/amd/HF-MODELS/xvla-libero/xvla-libero.gguf}
IN=${AB_INPUTS:-.cache/ab_inputs}
LOG=${LOG:-outputs/ab/$(date +%Y%m%d-%H%M%S).log}
mkdir -p "$(dirname "$LOG")"

python3 - "$IN" << 'EOF'
import shutil
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
THOR13 = [2, 18075, 908, 573, 2656, 14581, 578, 2040, 665, 611, 573, 8811, 108]


def make(name, src, views, tokens):
    d, src = out / name, Path(src)
    d.mkdir(parents=True, exist_ok=True)
    for f in ("state.f32", "noise.f32"):
        shutil.copyfile(src / f, d / f)
    for v in range(views):
        img = src / f"image{v}.rgb"
        shutil.copyfile(img if img.exists() else src / "image0.rgb", d / f"image{v}.rgb")
    ids = np.fromfile(src / "tokens.i32", np.int32)
    ids = np.asarray(tokens) if isinstance(tokens, list) else np.resize(ids, tokens)
    ids.astype(np.int32).tofile(d / "tokens.i32")


make("smol_3v_48", "tests/data/rand2v", 3, 48)
make("pi05_2v_13", "tests/data/pi05_2v", 2, THOR13)
for n in (62, 144, 200):
    make(f"pi05_2v_{n}", "tests/data/pi05_2v", 2, n)
make("pi05_3v_200", "tests/data/pi05_2v", 3, 200)
EOF

C10=VLA_HIP_CHUNK=10 I8=VLA_HIP_EXPERT_I8=1 S5=VLA_HIP_STEPS=5
F=tests/data/pi05_2v
GF=tests/data/gr00t_gate/front GO=tests/data/gr00t_gate/oneview
GSQ=tests/data/gr00t_sonic/squat GSL=tests/data/gr00t_sonic/do_a_forward_lunge
SON=VLA_GR00T_EMBODIMENT=unitree_g1_sonic S2=VLA_HIP_STEPS=2 FFN=VLA_HIP_GR00T_I8_FFN=1
JF=tests/data/vlajepa_gate/front JO=tests/data/vlajepa_gate/oneview
# name|set|gguf|inputs|env|mode: g = graph p50, e = eager p50, p = phases,
# l = lingbot-hip (inputs are its session)
cases=(
    "smol_1v|smolvla|$S|tests/data/front||g"
    "smol_1v_i8|smolvla|$S|tests/data/front|$I8|g"
    "smol_2v|smolvla|$S|tests/data/rand2v||g"
    "smol_2v_i8|smolvla|$S|tests/data/rand2v|$I8|g"
    "smol_3v|smolvla|$S|$IN/smol_3v_48||g"
    "smol_3v_i8|smolvla|$S|$IN/smol_3v_48|$I8|g"
    "smol_1v_phase|smolvla|$S|tests/data/front||p"
    "smol_2v_phase|smolvla|$S|tests/data/rand2v||p"
    "smol_3v_phase|smolvla|$S|$IN/smol_3v_48||p"
    "pi05_10x50|pi05|$P|$F||e"
    "pi05_10x50_i8|pi05|$P|$F|$I8|e"
    "pi05_10x10|pi05|$P|$F|$C10|e"
    "pi05_10x10_i8|pi05|$P|$F|$C10 $I8|e"
    "pi05_t13_10x10|pi05|$P|$IN/pi05_2v_13|$C10|e"
    "pi05_t13_10x10_i8|pi05|$P|$IN/pi05_2v_13|$C10 $I8|e"
    "pi05_10x50_phase|pi05|$P|$F||p"
    "pi05_t13_10x10_phase|pi05|$P|$IN/pi05_2v_13|$C10|p"
    "pi05_t62_10x10|pi05-shapes|$P|$IN/pi05_2v_62|$C10|e"
    "pi05_t62_10x10_i8|pi05-shapes|$P|$IN/pi05_2v_62|$C10 $I8|e"
    "pi05_t144_10x10|pi05-shapes|$P|$IN/pi05_2v_144|$C10|e"
    "pi05_t144_10x10_i8|pi05-shapes|$P|$IN/pi05_2v_144|$C10 $I8|e"
    "pi05_t144_10x50|pi05-shapes|$P|$IN/pi05_2v_144||e"
    "pi05_t200_10x10|pi05-shapes|$P|$IN/pi05_2v_200|$C10|e"
    "pi05_t200_10x10_i8|pi05-shapes|$P|$IN/pi05_2v_200|$C10 $I8|e"
    "pi05_3v_t200_10x50|pi05-shapes|$P|$IN/pi05_3v_200||e"
    "pi05_3v_t200_10x50_i8|pi05-shapes|$P|$IN/pi05_3v_200|$I8|e"
    "pi05_5s_10x10|pi05-shapes|$P|$F|$C10 $S5|e"
    "pi05_5s_10x10_i8|pi05-shapes|$P|$F|$C10 $S5 $I8|e"
    "pi05_t144_5s_10x10|pi05-shapes|$P|$IN/pi05_2v_144|$C10 $S5|e"
    "pi05_t144_5s_10x10_i8|pi05-shapes|$P|$IN/pi05_2v_144|$C10 $S5 $I8|e"
    "pi05_t144_10x10_phase|pi05-shapes|$P|$IN/pi05_2v_144|$C10|p"
    "pi05_t144_10x10_i8_phase|pi05-shapes|$P|$IN/pi05_2v_144|$C10 $I8|p"
    "pi05_t200_10x10_phase|pi05-shapes|$P|$IN/pi05_2v_200|$C10|p"
    "pi05_t200_10x10_i8_phase|pi05-shapes|$P|$IN/pi05_2v_200|$C10 $I8|p"
    "gr00t_2v|gr00t|$G|$GF||g"
    "gr00t_2v_i8|gr00t|$G|$GF|$I8|g"
    "gr00t_1v|gr00t|$G|$GO||g"
    "gr00t_1v_i8|gr00t|$G|$GO|$I8|g"
    "gr00t_2v_phase|gr00t|$G|$GF||p"
    "gr00t_2v_i8_phase|gr00t|$G|$GF|$I8|p"
    "gr00t_1v_phase|gr00t|$G|$GO||p"
    "sonic|gr00t-sonic|$GS|$GSQ|$SON|g"
    "sonic_i8|gr00t-sonic|$GS|$GSQ|$SON $I8|g"
    "sonic_s2|gr00t-sonic|$GS|$GSQ|$SON $S2|g"
    "sonic_s2_i8|gr00t-sonic|$GS|$GSQ|$SON $S2 $I8|g"
    "sonic_i8ffn|gr00t-sonic|$GS|$GSQ|$SON $I8 $FFN|g"
    "sonic_s2_i8ffn|gr00t-sonic|$GS|$GSQ|$SON $S2 $I8 $FFN|g"
    "sonic_t76|gr00t-sonic|$GS|$GSL|$SON|g"
    "sonic_phase|gr00t-sonic|$GS|$GSQ|$SON|p"
    "sonic_s2_i8_phase|gr00t-sonic|$GS|$GSQ|$SON $S2 $I8|p"
    "vlajepa_2v|vlajepa|$J|$JF||g"
    "vlajepa_2v_i8|vlajepa|$J|$JF|$I8|g"
    "vlajepa_1v|vlajepa|$J|$JO||g"
    "vlajepa_1v_i8|vlajepa|$J|$JO|$I8|g"
    "vlajepa_2v_phase|vlajepa|$J|$JF||p"
    "vlajepa_2v_i8_phase|vlajepa|$J|$JF|$I8|p"
    "vlajepa_1v_phase|vlajepa|$J|$JO||p"
    "turbovla_2v|turbovla|$TV|tests/data/turbovla_gate/front||g"
    "turbovla_2v_phase|turbovla|$TV|tests/data/turbovla_gate/front||p"
    "vla_adapter_2v|vla_adapter|$VA|tests/data/vla_adapter_gate/front||g"
    "vla_adapter_1v|vla_adapter|$VA|tests/data/vla_adapter_gate/oneview||g"
    "vla_adapter_2v_phase|vla_adapter|$VA|tests/data/vla_adapter_gate/front||p"
    "xr0_2v|xr0|$X0|tests/data/xr0_gate/front||g"
    "xr0_2v_i8|xr0|$X0|tests/data/xr0_gate/front|$I8|g"
    "xr0_2v_phase|xr0|$X0|tests/data/xr0_gate/front||p"
    "xr0_2v_i8_phase|xr0|$X0|tests/data/xr0_gate/front|$I8|p"
    "xr1_3v|xr1|$X1|tests/data/xr1_gate/syn0||g"
    "xr1_3v_i8|xr1|$X1|tests/data/xr1_gate/syn0|$I8|g"
    "xr1_3v_phase|xr1|$X1|tests/data/xr1_gate/syn0||p"
    "xr1_3v_i8_phase|xr1|$X1|tests/data/xr1_gate/syn0|$I8|p"
    "lingbot_vla2_3v|lingbot_vla2|$L2|tests/data/lingbot_vla2_gate/set00||g"
    "lingbot_vla2_3v_i8|lingbot_vla2|$L2|tests/data/lingbot_vla2_gate/set00|$I8|g"
    "lingbot_vla2_3v_phase|lingbot_vla2|$L2|tests/data/lingbot_vla2_gate/set00||p"
    "lingbot_vla2_3v_i8_phase|lingbot_vla2|$L2|tests/data/lingbot_vla2_gate/set00|$I8|p"
    "xvla_2v|xvla|$XV|tests/data/xvla_gate/front||g"
    "xvla_2v_i8|xvla|$XV|tests/data/xvla_gate/front|$I8|g"
    "xvla_2v_phase|xvla|$XV|tests/data/xvla_gate/front||p"
    "xvla_2v_i8_phase|xvla|$XV|tests/data/xvla_gate/front|$I8|p"
    "lingbot_2v|lingbot|$LB|$LBS||l"
    "lingbot_2v_i8|lingbot|$LB|$LBS|$I8|l"
)

kfd_users() { fuser /dev/kfd 2> /dev/null | xargs || true; }
# the source tree a build sits in, as git describe sees it
bin_version() { git -C "$(dirname "$(readlink -f "$1")")" describe --tags --always --dirty 2> /dev/null || echo unknown; }
# -w: no other /dev/kfd user, then IDLE s with none arriving, within WAIT s
wait_idle() {
    local t0=$SECONDS b last=
    while :; do
        while b=$(kfd_users) && [ -n "$b" ]; do
            if [ $((SECONDS - t0)) -ge "$WAIT" ]; then
                echo "ab: /dev/kfd still held by $b after $WAIT s" >&2
                exit 1
            fi
            [ "$b" = "$last" ] || echo "# waiting: /dev/kfd held by $b" | tee -a "$LOG"
            last=$b
            sleep 10
        done
        sleep "$IDLE"
        [ -n "$(kfd_users)" ] || return 0
    done
}

{
    echo "# bench/ab.sh $(date -Iseconds) rounds=$R idle=${IDLE}s wait=${WAIT}s sets=$SETS"
    echo "# env rocm=$(cat "${ROCM_PATH:-/opt/rocm}/.info/version" 2> /dev/null || echo unknown) kernel=$(uname -r) host=$(hostname)"
    for i in "${!BINS[@]}"; do echo "# ${LAB[$i]} = ${BINS[$i]} ($(bin_version "${BINS[$i]}"))"; done
} | tee "$LOG"
for c in "${cases[@]}"; do
    IFS='|' read -r name set gguf dir env mode <<< "$c"
    [[ ",$SETS," == *",$set,"* ]] || continue
    case $mode in
        g) args=(--bench 30) ;;
        e) args=(--bench 50) ;;
        p) args=(--bench 20 --no-graph --phase) ;;
        l) args=(--bench 10) ;;
    esac
    for r in $(seq "$R"); do
        for i in "${!BINS[@]}"; do
            if [ "$WAIT" -gt 0 ]; then wait_idle; else sleep "$IDLE"; fi
            busy=$(kfd_users)
            # shellcheck disable=SC2086
            if [ "$mode" = l ]; then
                o=$(env $env "$(dirname "${BINS[$i]}")/lingbot-hip" --gguf "$gguf" --session "$dir" "${args[@]}" 2> /dev/null || true)
                o=${o//lingbot_ms/vla_hip_ms}
            else
                o=$(env $env "${BINS[$i]}" --gguf "$gguf" --inputs "$dir" "${args[@]}" 2> /dev/null || true)
            fi
            if [ "$mode" = p ]; then
                v=$(grep -m1 vla_hip_phase_ms <<< "$o" | grep -oE "(vision|prefix|denoise)=[0-9.]+" | xargs || true)
            else
                v=$(grep -m1 vla_hip_ms <<< "$o" | grep -oE "p(50|95)=[0-9.]+" | xargs || true)
            fi
            echo "$name ${LAB[$i]} r$r ${v:-failed}${busy:+ (kfd busy: $busy)}" | tee -a "$LOG"
        done
    done
done

python3 - "$LOG" << 'EOF'
import re
import statistics as st
import sys

runs, busy = {}, 0
for line in open(sys.argv[1]):
    if line.startswith("#") or not line.strip():
        continue
    name, lab = line.split()[:2]
    busy += "kfd busy" in line
    vals = {k: float(v) for k, v in re.findall(r"\b(p50|p95|vision|prefix|denoise)=([0-9.]+)", line)}
    runs.setdefault(name, {}).setdefault(lab, []).append(vals)
labs = sorted({lab for d in runs.values() for lab in d})
print("\nmedian over rounds, ms" + (f"; {busy} run(s) started with another /dev/kfd user" if busy else ""))
for name, d in runs.items():
    keys = ["vision", "prefix", "denoise"] if name.endswith("_phase") else ["p50", "p95"]
    med = [{k: st.median(x) if (x := [r[k] for r in d.get(lab, []) if k in r]) else None for k in keys}
           for lab in labs]
    txt = "   ".join(lab + ": " + " ".join(f"{k} {m[k]:.2f}" if m[k] is not None else f"{k} -" for k in keys)
                     for lab, m in zip(labs, med))
    if len(labs) == 2 and all(m[keys[0]] is not None for m in med):
        dk = keys if name.endswith("_phase") else ["p50"]
        txt += "   B-A: " + " ".join(f"{k} {med[1][k] - med[0][k]:+.2f}" for k in dk)
        if not name.endswith("_phase"):
            txt += f" ({100 * (med[1]['p50'] / med[0]['p50'] - 1):+.1f}%)"
    print(f"{name:25s} {txt}")
EOF
echo "log: $LOG (python3 bench/perf_history.py record $LOG adds build A to docs/perf/history.csv)"
