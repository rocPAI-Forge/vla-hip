#!/bin/bash
# From a fresh clone to bench/gr00t_sonic_demo.sh on a Strix Halo (docs/g1-demo.md): checks the
# machine, builds vla-hip, makes the Python venv, downloads and checks the checkpoint, the dataset,
# GEAR-SONIC's decoder, the G1 model and the tokenizer, fetches vla.cpp (its converter) and
# converts the checkpoint to GGUF, then runs the protocol test and a short closed-loop run.
# Every step can be run again: what is already there and right is kept.
#
#   bench/gr00t_sonic_demo_setup.sh [DEMO_HOME]        # default ~/g1-demo; writes DEMO_HOME/demo.env
#   . DEMO_HOME/demo.env && bench/gr00t_sonic_demo.sh  # the demo
#
# STEPS picks steps (default "check build venv download vlacpp convert smoke"). WITH_VLACPP=1
# also builds vla.cpp's CPU and ROCm engines, for the demo's comparison (about 20 minutes more).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
H=${1:-$HOME/g1-demo}
mkdir -p "$H"
H=$(cd "$H" && pwd)
STEPS=${STEPS:-check build venv download vlacpp convert smoke}
WITH_VLACPP=${WITH_VLACPP:-0}
VLA_CPP=$H/vla.cpp
VLA_CPP_COMMIT=47685d4
M=$H/models
SONIC_CKPT=$M/gr00t-sonic SONIC_DS=$M/sonic-vla-ds SONIC_ASSETS=$M/gear-sonic SONIC_TOKENIZER=$M/qwen3-vl-tokenizer
GGUF=$SONIC_CKPT/gr00t-sonic.gguf
GGUF_SHA=a5337a3c589f424454a05a901db3738703387da8a6e338e08ac43a1a0e0e7399
DECODER_SHA=c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed
WBC=https://github.com/NVlabs/GR00T-WholeBodyControl WBC_COMMIT=1e1ec4f5f27e6c3e03048f693bd7c60cce04afda
G1=gear_sonic/data/robot_model/model_data/g1
PY=$H/venv/bin/python
FETCH=(python3 "$REPO/bench/gr00t_sonic_fetch.py")

step() { [[ " $STEPS " == *" $1 "* ]]; }
say() { printf '\n== %s\n' "$*"; }
die() { echo "setup: $*" >&2; exit 1; }

if step check; then
    say "check the machine"
    command -v rocminfo > /dev/null || die "no rocminfo: install ROCm 7.2 (docs/g1-demo.md, step 1)"
    # grep -q would stop reading early and, under pipefail, fail the pipe with rocminfo's SIGPIPE
    [[ $(rocminfo 2> /dev/null) == *gfx1151* ]] || die "no gfx1151 GPU: vla-hip is built and checked for Strix Halo only"
    echo "ROCm $(cat /opt/rocm/.info/version 2> /dev/null || echo '?'), gfx1151 found"
    [ -r /dev/kfd ] && [ -w /dev/kfd ] || die "no access to /dev/kfd: sudo usermod -aG render,video $USER, then log in again"
    ls /dev/dri/renderD* > /dev/null 2>&1 || die "no /dev/dri/renderD*: the closed loop renders on the GPU with EGL"
    for c in git curl cmake make gcc g++ hipcc python3 uv; do
        command -v $c > /dev/null || die "no $c (docs/g1-demo.md, step 1)"
    done
    [[ $(ldconfig -p) == *libEGL.so.1* ]] || die "no libEGL.so.1: sudo apt install libegl1 libegl-mesa0"
    free_gb=$(df -BG --output=avail "$H" | tail -1 | tr -dc 0-9)
    [ "$free_gb" -ge 20 ] || die "$H has ${free_gb} GB free; the downloads, the GGUF and the builds take about 20"
    echo "tools, /dev/kfd, /dev/dri, EGL and ${free_gb} GB free in $H: ok"
fi

if step build; then
    say "build vla-hip"
    make HIP_ARCH=gfx1151 -j"$(nproc)" vla-hip libvla_hip.so > "$H/build.log" 2>&1 || die "build failed, see $H/build.log"
    echo "vla-hip, libvla_hip.so: ok ($H/build.log)"
fi

if step venv; then
    say "Python venv in $H/venv"
    [ -x "$PY" ] || uv venv -q --python 3.10 "$H/venv"
    # the versions the demo was recorded with (docs/gr00t-sonic.md, section 2); torch only for the converter
    VIRTUAL_ENV=$H/venv uv pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
    VIRTUAL_ENV=$H/venv uv pip install -q numpy==2.2.6 safetensors==0.8.0 opencv-python-headless==5.0.0.93 \
        pyarrow==25.0.1 av==17.1.0 pyzmq==27.3.0 msgpack==1.2.4 msgpack-numpy==0.4.8 tokenizers==0.23.3 \
        mujoco==3.17.0 onnxruntime==1.23.2 pyopengl==3.1.10
    "$PY" -c "import torch, mujoco, onnxruntime, zmq, msgpack_numpy, cv2, av, pyarrow, tokenizers; print('imports: ok')"
fi

if step download; then
    say "checkpoint (wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2, 5.9 GiB)"
    "${FETCH[@]}" model wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2 "$SONIC_CKPT" config.json embodiment_id.json \
        processor_config.json statistics.json model.safetensors.index.json experiment_cfg/dataset_statistics.json \
        model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors
    say "dataset (wsagi/SONIC-VLA-BonesSeed-V2, 13 MB)"
    "${FETCH[@]}" dataset wsagi/SONIC-VLA-BonesSeed-V2 "$SONIC_DS"
    say "GEAR-SONIC decoder (nvidia/GEAR-SONIC)"
    "${FETCH[@]}" model nvidia/GEAR-SONIC "$SONIC_ASSETS/release" model_decoder.onnx observation_config.yaml config.json
    for f in observation_config.yaml config.json; do cp "$SONIC_ASSETS/release/$f" "$SONIC_ASSETS/$f"; done
    cp "$SONIC_ASSETS/release/model_decoder.onnx" "$SONIC_ASSETS/model_decoder.release.onnx"
    echo "$DECODER_SHA  $SONIC_ASSETS/model_decoder.release.onnx" | sha256sum -c --quiet - || die "the decoder is not the release one"
    say "G1 model (NVlabs/GR00T-WholeBodyControl ${WBC_COMMIT:0:7})"
    mkdir -p "$SONIC_ASSETS/g1/meshes"
    [ -d "$H/gr00t-wbc" ] || git clone -q --filter=blob:none --no-checkout "$WBC" "$H/gr00t-wbc"
    for f in g1_29dof_with_hand.xml scene_43dof.xml; do git -C "$H/gr00t-wbc" show "$WBC_COMMIT:$G1/$f" > "$SONIC_ASSETS/g1/$f"; done
    n=0
    for f in $(grep -o 'file="[^"]*"' "$SONIC_ASSETS/g1/g1_29dof_with_hand.xml" | sed 's/file="//; s/"$//' | sort -u); do
        out=$SONIC_ASSETS/g1/meshes/$f
        [ -s "$out" ] || curl -sSfL --retry 5 "https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/$WBC_COMMIT/$G1/meshes/$f" -o "$out"
        head -c 64 "$out" | grep -q 'git-lfs' && die "$out is an LFS pointer, not the mesh"
        n=$((n + 1))
    done
    echo "G1: 2 MJCF files and $n meshes in $SONIC_ASSETS/g1"
    say "tokenizer (Qwen/Qwen3-VL-2B-Instruct's tokenizer.json)"
    "${FETCH[@]}" model Qwen/Qwen3-VL-2B-Instruct "$SONIC_TOKENIZER" tokenizer.json
fi

if step vlacpp; then
    say "vla.cpp $VLA_CPP_COMMIT (its converter$([ "$WITH_VLACPP" = 1 ] && echo ', CPU and ROCm engines'))"
    [ -d "$VLA_CPP/.git" ] || git clone -q https://github.com/VinRobotics/vla.cpp "$VLA_CPP"
    git -C "$VLA_CPP" fetch -q origin 2> /dev/null || true
    git -C "$VLA_CPP" -c advice.detachedHead=false checkout -q "$VLA_CPP_COMMIT"
    # configuring fetches llama.cpp, whose gguf-py the converter imports. As vla.cpp's builds here
    # are: VLA_SPM=OFF (SentencePiece only serves in-GGUF tokenizers; the demo tokenizes in Python)
    # and VLA_BUILD_SERVER=OFF (vla.cpp's own server; the demo's is python/vla_hip_gr00t_server.py),
    # so neither protobuf nor ZeroMQ's C++ headers are needed
    VLACPP_OPTS=(-DCMAKE_BUILD_TYPE=Release -DVLA_SPM=OFF -DVLA_BUILD_SERVER=OFF)
    cmake -S "$VLA_CPP" -B "$VLA_CPP/build-cpu" "${VLACPP_OPTS[@]}" > "$H/vlacpp-cpu.log" 2>&1 ||
        die "vla.cpp configure failed, see $H/vlacpp-cpu.log"
    [ -d "$VLA_CPP/build-cpu/_deps/llama-src/gguf-py" ] || die "no gguf-py in vla.cpp's build tree"
    if [ "$WITH_VLACPP" = 1 ]; then
        cmake --build "$VLA_CPP/build-cpu" -j"$(nproc)" >> "$H/vlacpp-cpu.log" 2>&1 || die "vla.cpp CPU build failed, see $H/vlacpp-cpu.log"
        cmake -S "$VLA_CPP" -B "$VLA_CPP/build-rocm" "${VLACPP_OPTS[@]}" -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 \
            > "$H/vlacpp-rocm.log" 2>&1 && cmake --build "$VLA_CPP/build-rocm" -j"$(nproc)" >> "$H/vlacpp-rocm.log" 2>&1 ||
            die "vla.cpp ROCm build failed, see $H/vlacpp-rocm.log"
        echo "vla.cpp engines: $VLA_CPP/build-cpu/libvla.so, $VLA_CPP/build-rocm/libvla.so"
    fi
fi

if step convert; then
    say "convert the checkpoint to GGUF"
    if [ -f "$GGUF" ] && [ "$(sha256sum "$GGUF" | cut -d' ' -f1)" = "$GGUF_SHA" ]; then
        echo "$GGUF: already converted"
    else
        PYTHONPATH=$VLA_CPP/build-cpu/_deps/llama-src/gguf-py "$PY" "$VLA_CPP/scripts/convert_gr00t_n1_7_to_gguf.py" \
            --ckpt "$SONIC_CKPT" --out "$GGUF" > "$H/convert.log" 2>&1 || die "conversion failed, see $H/convert.log"
        sum=$(sha256sum "$GGUF" | cut -d' ' -f1)
        [ "$sum" = "$GGUF_SHA" ] && echo "$GGUF: sha256 as recorded" ||
            echo "warning: $GGUF has sha256 $sum, not the recorded $GGUF_SHA (another converter or torch?)"
    fi
fi

cat > "$H/demo.env" << EOF
# bench/gr00t_sonic_demo_setup.sh $(date -Iseconds): . this file, then run bench/gr00t_sonic_demo.sh
export PY=$PY VLA_CPP=$VLA_CPP
export SONIC_CKPT=$SONIC_CKPT SONIC_DS=$SONIC_DS SONIC_ASSETS=$SONIC_ASSETS SONIC_TOKENIZER=$SONIC_TOKENIZER
export GR00T_SONIC_GGUF=$GGUF
EOF
[ "$WITH_VLACPP" = 1 ] || echo 'export ENGINES=vla-hip' >> "$H/demo.env"

if step smoke; then
    # shellcheck disable=SC1091
    . "$H/demo.env"
    say "rendering goes to the GPU"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$PY" - << 'EOF' || die "EGL renders on the CPU or not at all (docs/g1-demo.md, troubleshooting)"
import mujoco
from OpenGL import GL
r = mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 64, 64)
name = GL.glGetString(GL.GL_RENDERER).decode()
r.close()
print("GL_RENDERER:", name)
assert "llvmpipe" not in name.lower() and "softpipe" not in name.lower()
EOF
    say "Isaac-GR00T server against the in-process path"
    out=$("$PY" tests/test_gr00t_server.py 2>&1) || { echo "$out" | tail -20; die "tests/test_gr00t_server.py failed"; }
    echo "$out" | tail -3
    say "10 s closed loop"
    "$PY" bench/gr00t_sonic_demo.py run --seconds 10 --script "0:stand,3:squat" --log "$H/smoke.npz" | tail -6
fi

say "done: . $H/demo.env && bench/gr00t_sonic_demo.sh"
