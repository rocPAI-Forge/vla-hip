# GR00T N1.7 on the GEAR-SONIC checkpoint

NVIDIA's GEAR-SONIC whole-body controller turns a stream of 64-d motion
tokens into joint targets for the Unitree G1. This page deploys a GR00T N1.7
checkpoint fine-tuned for the G1,
`wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`, on that stack on a Strix Halo APU:
where to download each part, how to convert it, how to check vla-hip against
vla.cpp on it, how to measure it under a fixed rate and core map (VLA at
5 Hz on cores 0-7, ONNX decoder at 50 Hz on core 14, 1 kHz bus on core 15),
and how to run it behind Isaac-GR00T's policy-server protocol. A matched
PyTorch ROCm baseline on the same chip is reported next to vla-hip. The generic GR00T N1.7 path (the
LIBERO checkpoints, `vrfai/gr00tn1d7-libero-gguf`) is in
[roofline.md](roofline.md) and does not depend on anything on this page. A
Chinese translation: [gr00t-sonic-zh.md](gr00t-sonic-zh.md).

The code came in `d784211` (inputs, gate, `VLA_HIP_STEPS` for GR00T),
`ac29a20` (the rebuilt closed loop), `7a744a3` (int8 for the DiT FFN only,
the 30-minute runs) and `bef8c69` (Isaac-GR00T's policy-server protocol, a
graph per input geometry), all in v0.2.0; `8a45878` (the paced-call options
of `bench/gr00t_sonic.py`) and `56a4990` (the gate on its own, the path
variables) came in v0.2.1.

| | PyTorch ROCm (this chip) | vla-hip |
|-|-----------------------------------:|--------:|
| BF16, 4 flow steps, idle GPU p50 | 123 ms | **61.4 ms** engine, 62.4 ms observation to action |
| BF16, 4 steps, at 5 Hz in the closed loop, p50 (p99) | 123 (124) ms | 64.6 (65.6) ms observation to action, next to a rebuilt loop's load |
| the same for 30 minutes, p50 (p99) | 123 (177) ms | 64.7 (66.0) ms over 9,000 calls |
| int8 DiT FFN, 2 steps, idle GPU p50 | 81 ms | **38.0 ms** engine with the same int8 scope (36.0 with int8 for every DiT GEMM) |
| int8 DiT FFN, 2 steps, at 5 Hz in the closed loop, p50 (p99) | 81 (118) ms | 40.9 (41.6) ms observation to action, next to a rebuilt loop's load |
| open-loop motion-token MSE, BF16, 4 steps | 0.0022-0.0027 | 0.00242 / 0.00269 (two noise seeds) |
| share on the recorded FSQ grid point | ~71% | 71.4% / 70.9% |

## 1. What has to match

Deployment constraints for this page, and where vla-hip takes each from:

| constraint | deployment target | vla-hip run |
|------------|-------------------|-------------|
| chip | Ryzen AI MAX+ 395, Radeon 8060S (gfx1151) | the same SKU (40 CUs) |
| checkpoint | `wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`, BF16 | the same files, converted to a BF16 GGUF (section 5) |
| embodiment | `unitree_g1_sonic` | `VLA_GR00T_EMBODIMENT=unitree_g1_sonic` (projector slot 11) |
| observation | one 640x480 ego view, the prompt, 46-d proprioception | frames, prompts and states of the training data, `wsagi/SONIC-VLA-BonesSeed-V2` |
| preprocessing | Isaac-GR00T pinned to 3df8b38 | that commit's eval path, re-implemented in `bench/gr00t_sonic.py` (section 7) |
| output | 40 steps x (64-d motion token + 2 x 7 hand joints) | the first 78 of the 132 dims, unnormalized |
| flow steps | 4; 2 in the optional configuration | 4; 2 with `VLA_HIP_STEPS=2` (section 6) |
| int8 | DiT FFN weights (Triton), optional | DiT FFN weights with `VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1`; every DiT GEMM weight with `VLA_HIP_EXPERT_I8=1` alone (section 6) |
| timer | not stated; the closed-loop rows give rendering and observation building (3.8 ms) apart | the engine (`vla_hip_predict`) and observation to action (raw frame to unnormalized actions) |
| statistic | idle GPU p50; p50 / p99 of the closed loop at 2.5 and 5 Hz | engine p50 (`bench/ab.sh`); observation to action back to back and at 2.5 / 5 Hz |
| closed loop | bus at 1 kHz on core 15, decoder at 50 Hz on core 14, VLA on cores 0-7; PREEMPT_RT, SCHED_FIFO, PM QoS | the same rates and cores, rebuilt from public parts, without the real-time setup (section 9) |
| duration | 30-minute acceptance runs | 45 s per configuration; 30 minutes for BF16 at 4 steps and int8 FFN at 2 steps |
| accuracy | open-loop token MSE and FSQ match over 269 samples of 54 episodes | the same measures over 270 samples, 5 per episode (section 10) |

## 2. Requirements and setup

**Machine.** A Strix Halo (Ryzen AI MAX+ 395 with Radeon 8060S, gfx1151) with
ROCm 7.2. The closed loop (section 9) renders with EGL and needs access to
`/dev/dri`. Disk: 5.9 GiB for the checkpoint, 6.3 GB for the GGUF, 13 MB for
the dataset, 69 MB for the decoder and the G1 model.

**Paths.** The scripts read these variables; unset, they fall back to the
paths of the machine this page was measured on:

| variable | what | read by |
|----------|------|---------|
| `VLA_CPP` | a vla.cpp checkout with its CPU build in `build-cpu` | the commands below (`make VLA_CPP_DIR=...`) |
| `SONIC_CKPT` | the checkpoint directory | `bench/gr00t_sonic.py`, `bench/gr00t_sonic_loop.py`, `tests/test_gr00t_server.py`; the GGUF's default for the gate and `bench/ab.sh` |
| `GR00T_SONIC_GGUF` | the converted GGUF, default `$SONIC_CKPT/gr00t-sonic.gguf` | the same, `tests/run_gate_gr00t_sonic.sh`, `bench/ab.sh` |
| `SONIC_DS` | the dataset | `bench/gr00t_sonic.py`, `bench/gr00t_sonic_loop.py`, `tests/test_gr00t_server.py` |
| `SONIC_ASSETS` | the GEAR-SONIC decoder and the G1 model | `bench/gr00t_sonic_loop.py` |
| `SONIC_TOKENIZER` | a directory with Qwen3-VL's `tokenizer.json` | `tests/test_gr00t_server.py` (the server takes `--tokenizer`) |

```bash
export VLA_CPP=$HOME/vla.cpp SONIC_CKPT=$HOME/models/gr00t-sonic SONIC_DS=$HOME/models/sonic-vla-ds \
       SONIC_ASSETS=$HOME/models/gear-sonic SONIC_TOKENIZER=$HOME/models/qwen3-vl-tokenizer
export GR00T_SONIC_GGUF=$SONIC_CKPT/gr00t-sonic.gguf
```

**vla.cpp** gives the CPU reference (`./vla-oracle`) and the converter; its
CPU build at the commit used here:

```bash
git clone https://github.com/VinRobotics/vla.cpp $VLA_CPP && git -C $VLA_CPP checkout 8b86c0c
cmake -S $VLA_CPP -B $VLA_CPP/build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build $VLA_CPP/build-cpu -j$(nproc)
```

**vla-hip** (v0.2.1 or later, which has this page's gate script and path
variables), from this repository's root:

```bash
make HIP_ARCH=gfx1151 VLA_CPP_DIR=$VLA_CPP -j$(nproc) vla-hip libvla_hip.so vla-oracle
make HIP_ARCH=gfx1151 bench/gpu_keepalive      # only for the paced-call probe (section 9)
```

**Python**, one venv for the converter, the scripts, the server and the
closed loop (`.cache/` is ignored by git):

```bash
uv venv --python 3.10 .cache/sonic-venv
VIRTUAL_ENV=.cache/sonic-venv uv pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=.cache/sonic-venv uv pip install numpy safetensors opencv-python-headless pyarrow av \
    pyzmq msgpack msgpack-numpy tokenizers mujoco onnxruntime pyopengl
PY=.cache/sonic-venv/bin/python
```

This venv was built on 2026-11-06 with Python 3.10.20, torch 2.14.1+cpu,
numpy 2.2.6, safetensors 0.8.0, opencv-python-headless 5.0.0.93, pyarrow
25.0.1, av 17.1.0, pyzmq 27.3.0, msgpack 1.2.4, msgpack-numpy 0.4.8,
tokenizers 0.23.3, mujoco 3.17.0, onnxruntime 1.23.2 and PyOpenGL 3.1.10.
From it the converter wrote the GGUF bit for bit (section 5),
`bench/gr00t_sonic.py inputs` wrote the committed input sets bit for bit
(section 7), the gate and the server test passed (sections 8 and 11), and a
10 s closed-loop run at 5 Hz under the full load gave 64.7 ms p50
observation to action. `gguf` is not installed: the converter takes the copy
in vla.cpp's build tree (section 5).

**Measured with:**

| | |
|-|-|
| host | AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, gfx1151, 40 CUs; the OS sees 30 GiB |
| software | Linux 7.0.0-31-generic (not PREEMPT_RT), ROCm 7.2.1 |
| vla-hip | `d784211` (`ececb8c` plus `VLA_HIP_STEPS` for GR00T); the int8 FFN-only option, the closed loop and the 30-minute runs with the code of `7a744a3` and `ac29a20`; the paced-call reruns on `8a45878` |
| vla.cpp | `8b86c0c` (2026-10-19): the converter and `./vla-oracle`'s CPU engine; `47685d4` (2026-11-09) gives the gate's eight references byte for byte |
| Isaac-GR00T | `3df8b3825d67` (2026-05-07, "Add SONIC embodiment"), read for its preprocessing only |
| Python | for the scripts, Python 3.10.20 with numpy 1.26.4, opencv 4.10.0, pyarrow 12.0.1, av 15.1.0, safetensors 0.8.0, torch 2.9.1+cpu, tokenizers 0.23.3; for the closed loop, the versions above |

## 3. Download

Every part is public; no Hugging Face token is needed.

**Checkpoint** (`wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`, into `$SONIC_CKPT`):
three BF16 shards of 2,493,353,808, 2,485,427,600 and 1,309,388,056 bytes
(5.86 GiB), and the side files the converter reads. At ~10 MB/s the shards
take about 19 minutes. curl can stop a shard early and still return 0 (it
happened here, the third shard at 319,205,369 bytes), so every shard is
checked against the sha256 the Hugging Face tree API lists, and a short one
resumes with `curl -C -`:

```bash
R=wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2
for f in config.json embodiment_id.json processor_config.json statistics.json \
         model.safetensors.index.json experiment_cfg/dataset_statistics.json \
         model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors; do
    mkdir -p "$SONIC_CKPT/$(dirname "$f")"
    curl -sSfL --retry 5 -C - "https://huggingface.co/$R/resolve/main/$f" -o "$SONIC_CKPT/$f"
done
curl -sfL "https://huggingface.co/api/models/$R/tree/main" | python3 -c 'import json, sys
for e in json.load(sys.stdin):
    if e["path"].endswith(".safetensors"): print(e["lfs"]["oid"] + "  " + e["path"])' |
    (cd "$SONIC_CKPT" && sha256sum -c -)     # on a short file: rerun the loop, curl -C - resumes
```

```
69a3e112f6a926f4ab1bfb2c2604f2fb3ceef629ee6ca29aa59a98890bfc92d1  model-00001-of-00003.safetensors
85173449264d2ded202e223f8d12455dddf1340a159d3b1e671e2db414d6ec3e  model-00002-of-00003.safetensors
922d8f94b789b09d96acd65a4c30b4c170343669756db1d5f9256dcba9b8c175  model-00003-of-00003.safetensors
```

**Dataset** (`wsagi/SONIC-VLA-BonesSeed-V2`, LeRobot v2.1, into `$SONIC_DS`):
117 files, 12,553,796 bytes, the total of the sizes the tree API lists. 54
episodes (one parquet and one H.264 640x480 50 fps ego-view video each), 8
prompts in `meta/tasks.jsonl` ("dance", "do a forward lunge", "dance the
macarena", "kick", "squat", "stand", "jump on one leg", "walk and turn
around"), the column layout in `meta/modality.json`. The recorded motion
tokens are multiples of 1/16 (27 distinct values in [-0.8125, 0.8125]).

```bash
curl -sfL "https://huggingface.co/api/datasets/wsagi/SONIC-VLA-BonesSeed-V2/tree/main?recursive=1" |
    python3 -c 'import json, sys
for e in json.load(sys.stdin):
    if e["type"] == "file": print(e["path"])' |
    while read -r f; do
        mkdir -p "$SONIC_DS/$(dirname "$f")"
        curl -sSfL --retry 5 "https://huggingface.co/datasets/wsagi/SONIC-VLA-BonesSeed-V2/resolve/main/$f" -o "$SONIC_DS/$f"
    done
```

**Closed-loop parts** (section 9 only, into `$SONIC_ASSETS`): the release
decoder of `nvidia/GEAR-SONIC`, the one the release decoder uses (`model_decoder.onnx`,
40,900,688 bytes, saved under a new name so that a second download cannot
write into the checked file), its configs, and gear_sonic's
`g1_29dof_with_hand` MJCF with its 50 meshes (30 MB) from
`NVlabs/GR00T-WholeBodyControl` 1e1ec4f. The meshes are LFS objects; without
git-lfs, `media.githubusercontent.com` serves them:

```bash
A=$SONIC_ASSETS; mkdir -p $A/g1/meshes
for f in model_decoder.onnx observation_config.yaml config.json; do
    curl -sSfL --retry 5 "https://huggingface.co/nvidia/GEAR-SONIC/resolve/main/$f" -o $A/$f
done
mv $A/model_decoder.onnx $A/model_decoder.release.onnx
echo "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed  $A/model_decoder.release.onnx" | sha256sum -c -
W=https://github.com/NVlabs/GR00T-WholeBodyControl C=1e1ec4f5f27e6c3e03048f693bd7c60cce04afda
G=gear_sonic/data/robot_model/model_data/g1
git clone --filter=blob:none --no-checkout $W gr00t-wbc
for f in g1_29dof_with_hand.xml scene_43dof.xml; do git -C gr00t-wbc show $C:$G/$f > $A/g1/$f; done
for f in $(grep -o 'file="[^"]*"' $A/g1/g1_29dof_with_hand.xml | sed 's/file="//; s/"$//' | sort -u); do
    curl -sSfL "https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/$C/$G/meshes/$f" \
        -o $A/g1/meshes/$f
done
```

**Tokenizer** (section 11 only, into `$SONIC_TOKENIZER`). The checkpoint's
own (`nvidia/Cosmos-Reason2-2B`) is gated. Qwen3-VL-2B-Instruct's
`tokenizer.json` (git blob `c6cc1014`) gives the same ids for the template
and all 8 prompts as the public copy in `vrfai/Cosmos-Reason2-2B-NVFP4`, and
both match the ids in `bench/gr00t_sonic.py` (section 7):

```bash
mkdir -p $SONIC_TOKENIZER
curl -sSfL https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/resolve/main/tokenizer.json -o $SONIC_TOKENIZER/tokenizer.json
```

**Isaac-GR00T sources** (optional, to read the preprocessing of section 7).
The GitHub API answers unauthenticated reads with 403 once rate-limited; a
blobless clone does not:

```bash
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/Isaac-GR00T.git
git -C Isaac-GR00T show 3df8b38:gr00t/model/gr00t_n1d7/image_augmentations.py
```

## 4. What the checkpoint is

`config.json` is a `Gr00tN1d7` with the shapes of the libero_object
checkpoint vla-hip already runs (section 5 compares the two GGUFs key by key):
24-layer Qwen3-VL vision tower, 16 LM layers
(`select_layer` 16), 4 VL self-attention layers, a 32-layer AlternateVLDiT
(32 heads x 48), 4 flow steps, 40 actions, 256 px views (64 tokens each),
132-wide state and action. The embodiment `unitree_g1_sonic` (id 11 in
`embodiment_id.json`) takes:

- one ego view, a single frame (`delta_indices [0]`);
- state groups left_leg 6, right_leg 6, waist 3, left_arm 7, right_arm 7,
  left_hand 7, right_hand 7, projected_gravity 3 (46 dims);
- action groups motion_token 64, left_hand_joints 7, right_hand_joints 7 (78
  dims), all absolute;
- q01 / q99 normalization (`use_percentiles`) with clipping, from
  `experiment_cfg/dataset_statistics.json`.

## 5. Conversion to GGUF

```bash
PYTHONPATH=$VLA_CPP/build-cpu/_deps/llama-src/gguf-py $PY \
    $VLA_CPP/scripts/convert_gr00t_n1_7_to_gguf.py --ckpt $SONIC_CKPT --out $GR00T_SONIC_GGUF
sha256sum $GR00T_SONIC_GGUF    # a5337a3c589f424454a05a901db3738703387da8a6e338e08ac43a1a0e0e7399
```

vla.cpp's converter (`scripts/convert_gr00t_n1_7_to_gguf.py`) takes a
GR00T N1.7 snapshot directory as it is. It needs torch and safetensors, and
the `gguf` module that vla.cpp's build tree carries (llama.cpp's `gguf-py`),
hence the `PYTHONPATH`. It writes `gr00t-sonic.gguf` (6,292,436,096 bytes,
sha256 `a5337a3c589f424454a05a901db3738703387da8a6e338e08ac43a1a0e0e7399`)
in 6-15 s: the 1030 tensors stay BF16, nothing is quantized in the file.
The venv of section 2 (torch 2.14.1) writes the same bytes as the one first
used (torch 2.9.1). Against `gr00tn1d7-libero-object.gguf` (read with
gguf-py), all 58 numeric keys, the two architecture strings and all 1030
tensor shapes are equal; only three strings differ: the embodiment mapping,
the processor config and the statistics. `use_relative_action` is 0.

Both engines default to the `libero_sim` slot (id 2) and run any other
embodiment only when told to: `VLA_GR00T_EMBODIMENT=unitree_g1_sonic` for
`./vla-hip` and `./vla-oracle` alike. Without it they run the LIBERO
projectors on this checkpoint without an error. `./vla-oracle` prints
`embodiment=11` when the setting took; vla-hip prints nothing about it, so
its runs are checked against the oracle's (section 8).

## 6. int8 DiT weights and 2 flow steps

There is no separate quantized file. With `VLA_HIP_EXPERT_I8=1`, vla-hip
quantizes the DiT's GEMM weights when it loads the BF16 GGUF
(`vk_quant_pack_i8`): weight-only int8 with one symmetric scale per output
row, scale = max|W[n]| / 127, Q = rint(W / scale). The GEMM multiplies BF16
activations by the int8 weights and applies the row scale (W8A16). It covers,
in all 32 DiT layers, the self-attention Q/K/V, the cross-attention Q and K/V,
the output projection and both FFN matrices, plus `proj_out2`. The vision
tower, LM, VL self-attention and the embodiment MLPs stay BF16 / f32.

The optional PyTorch int8 path covers the DiT FFN only (Triton kernels).
`VLA_HIP_GR00T_I8_FFN=1` next to `VLA_HIP_EXPERT_I8=1` gives that scope: the
two FFN matrices of every DiT layer go int8 (604M of the 832M weights a flow
step reads, 72.6%), attention, cross-attention K/V and `proj_out2` stay BF16.
The PyTorch baseline's int8 scale granularity and rounding are not reproduced bit for bit; the scope (DiT FFN) matches and the scheme may differ.
The option works on any GR00T N1.7 or VLA-JEPA GGUF; when it was added it
also passed the LIBERO gate sets (arm max|Δ| 1.6e-3 to 1.1e-2), and the
GEAR-SONIC gate runs it on its 8 sets (section 8). The default and full-int8
outputs stayed bit for bit what they were (`tests/bitwise.sh`, 52 outputs).

GR00T took its step count from the GGUF only (`num_inference_timesteps` 4).
`VLA_HIP_STEPS=N` (1..4) now overrides it, as `VLA_HIP_STEPS` already does
for pi0.5, mirroring vla.cpp's `{"runtime": {"num_steps": N}}`:

- on the LIBERO front set with 2 steps against `./vla-oracle --config` with
  `num_steps` 2: arm cos 0.9999985, max|Δ| 2.4e-3 (BF16); 0.9999977, 3.1e-3
  (int8 DiT); against the 4-step reference the same output sits at cos 0.992,
  so the override takes effect;
- unset, the build gives the same 52 outputs as `ececb8c` bit for bit
  (`tests/bitwise.sh`).

## 7. Inputs

`bench/gr00t_sonic.py` re-implements the eval path of Isaac-GR00T 3df8b38
(`gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py`,
`image_augmentations.py`, `gr00t/data/state_action/state_action_processor.py`,
`gr00t/data/utils.py`), which is also what vla.cpp's client does:

- **Image** (`use_albumentations`): letterbox to square with black bars
  (640x480 to 640x640, 80 rows above and below), shortest edge to 256
  (INTER_AREA), centre crop of int(256 x 0.95) = 243, shortest edge to 256
  (INTER_AREA). `letter_box_transform: false` in `config.json` does not switch
  the letterbox off: the albumentations eval transform always starts with it.
  Frames are decoded with PyAV as rgb24.
- **Prompt**: lower case, punctuation removed, in the Qwen3-VL chat template
  without a generation prompt: `<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{prompt}<|im_end|>\n`,
  the pad expanded to 64 image tokens, 72-76 tokens in all. The template's
  tokenizer (`nvidia/Cosmos-Reason2-2B`) is gated; the Qwen3-VL tokenizer
  files give the same ids, checked for all 8 prompts against transformers'
  `apply_chat_template`. The script carries the ids:

  | prompt | text ids | tokens |
  |--------|----------|-------:|
  | dance | 98875 | 72 |
  | do a forward lunge | 2982 264 4637 326 13884 | 76 |
  | dance the macarena | 98875 279 8978 30527 | 75 |
  | kick | 55793 | 72 |
  | squat | 82 72983 | 73 |
  | stand | 2685 | 72 |
  | jump on one leg | 43296 389 825 2472 | 75 |
  | walk and turn around | 19059 323 2484 2163 | 75 |

- **State**: the eight groups cut out of `observation.state` (43) and
  `observation.projected_gravity` (3) by `meta/modality.json`, concatenated
  in the processor's order. The raw vector holds left_hand (22:29) before
  right_arm (29:36); the processor puts left_arm, right_arm, left_hand,
  right_hand, so the vector is built by group, not by slicing. Each value
  maps from [q01, q99] to [-1, 1] and is clipped; where q01 = q99 it is 0.
  The engine pads the 46 values to 132 with zeros.
- **Actions**: dims 0-77 of the [40][132] chunk, clipped to [-1, 1] and
  mapped back to [q01, q99] per group.

`$PY bench/gr00t_sonic.py inputs` writes one input set per prompt to
`tests/data/gr00t_sonic/<prompt>/` (`image0.rgb` 256x256x3, `tokens.i32`,
`state.f32` 46 values, `noise.f32` 40 x 132), from the prompt's first
episode, halfway through the frames that leave 40 ahead: dance episode 0
frame 228, do_a_forward_lunge 7 / 179, dance_the_macarena 14 / 667, kick
20 / 62, squat 29 / 192, stand 36 / 55, jump_on_one_leg 40 / 230,
walk_and_turn_around 47 / 207. The views show the training scene: a grey
backdrop over a tiled floor, between the letterbox bars. The sets are
committed; from the venv of section 2 the command rewrites all 32 files bit
for bit.

## 8. Against vla.cpp's CPU engine

```bash
REGEN=1 tests/run_gate_gr00t_sonic.sh     # ref.f32 of every set from ./vla-oracle, then the checks
tests/run_gate_gr00t_sonic.sh             # the checks alone; ends with "gate(gr00t-sonic): PASS"
```

`ref.f32` of each set comes from `./vla-oracle` (vla.cpp's CPU engine, BF16
weights) with the embodiment set; the committed files are the ones below.
The gate compares all 78 dims on all 40 steps, in the normalized space the
engines return, against cos >= 0.9999 and max|Δ| <= 3e-2:

| prompt | BF16 cos | max\|Δ\| | int8 DiT cos | max\|Δ\| | int8 DiT FFN cos | max\|Δ\| |
|--------|---------:|---------:|-------------:|---------:|-----------------:|---------:|
| dance | 0.9999996 | 1.4e-3 | 0.9999982 | 2.9e-3 | 0.9999991 | 2.3e-3 |
| dance the macarena | 0.9999992 | 2.7e-3 | 0.9999982 | 3.3e-3 | 0.9999988 | 2.8e-3 |
| do a forward lunge | 0.9999995 | 2.5e-3 | 0.9999989 | 3.3e-3 | 0.9999993 | 3.8e-3 |
| jump on one leg | 0.9999992 | 2.5e-3 | 0.9999980 | 3.3e-3 | 0.9999986 | 3.1e-3 |
| kick | 0.9999803 | 1.6e-2 | 0.9999796 | 1.6e-2 | 0.9999798 | 1.6e-2 |
| squat | 0.9999993 | 2.3e-3 | 0.9999986 | 2.9e-3 | 0.9999990 | 2.2e-3 |
| stand | 0.9999996 | 1.3e-3 | 0.9999987 | 2.6e-3 | 0.9999992 | 2.0e-3 |
| walk and turn around | 0.9999994 | 1.7e-3 | 0.9999980 | 3.8e-3 | 0.9999990 | 2.5e-3 |

The kick frame is the sensitive one, in all three modes. The gate also runs
the squat set eagerly (`--no-graph`) in the three modes and requires the
HIP graph's output bit for bit. `make HIP_ARCH=gfx1151 test` runs it when
`GR00T_SONIC_GGUF` (default `$SONIC_CKPT/gr00t-sonic.gguf`) exists and skips
it otherwise.

## 9. Latency

### Engine: `bench/ab.sh -s gr00t-sonic`

```bash
bench/ab.sh -s gr00t-sonic -w 900 ./vla-hip
```

The ledgers' rule: one process per run, 30 HIP graph replays after the
warmups, timed by the host wall clock around `vla_hip_predict` (upload of the
preprocessed inputs, compute, download of the [40][132] chunk); 15 s idle
before each run with no other `/dev/kfd` user (`-w` waits for one); median
of 3 runs. The squat set (73 tokens) unless noted; 2026-11-05:

| case | configuration | p50 | p95 |
|------|---------------|----:|----:|
| `sonic` | BF16, 4 steps | **61.37** | 61.97 |
| `sonic_i8` | int8 DiT, 4 steps | 49.72 | 50.32 |
| `sonic_s2` | BF16, 2 steps | 42.07 | 42.23 |
| `sonic_s2_i8` | int8 DiT, 2 steps | **36.04** | 36.95 |
| `sonic_i8ffn` | int8 DiT FFN only, 4 steps | 53.29 | 53.70 |
| `sonic_s2_i8ffn` | int8 DiT FFN only, 2 steps | **38.02** | 38.62 |
| `sonic_t76` | BF16, 4 steps, 76 tokens (do a forward lunge) | 61.59 | 63.02 |

The two FFN-only rows come from a second session (21:13), whose other cases
landed within 0.15 ms of the first's.

Phases (eager calls with events at the boundaries, cases `sonic_phase` and
`sonic_s2_i8_phase`): vision 9.81, prefix 12.21, denoise 39.44 ms (BF16, 4
steps); 9.82 / 11.68 / 14.15 ms (int8 DiT, 2 steps). The prompt length
barely matters (73 to 76 tokens: +0.2 ms); the 40-action DiT is two thirds
of the time.

The one-view ViT's 1024-wide GEMMs on 64 x 16 wave tiles (`VLA_HIP_WIDE_CFG`
cfg 3 at up to 256 rows; bitwise, the 16 GEAR-SONIC outputs equal) and
VLA-JEPA's o / down change came in on 2026-11-11, against `966ecd6`
(`bench/ab.sh -s gr00t,vlajepa,gr00t-sonic`, median of 3, 15 s idle, the
same squat and lunge sets): `sonic` 59.87 -> 59.59 ms, `sonic_i8` 43.68 ->
43.48, `sonic_s2` 41.14 -> 40.98, `sonic_s2_i8` 32.73 -> 32.59, `sonic_i8ffn`
48.24 -> 47.85, `sonic_s2_i8ffn` 35.29 -> 34.95, `sonic_t76` 59.99 -> 59.59.
Vision 9.82 -> 9.58 ms (BF16) and 9.90 -> 9.59 (int8, 2 steps). The rows
above keep the 2026-11-05 build's numbers; the machine's baseline has
drifted since, so compare within a session only.

### Observation to action: `bench/gr00t_sonic.py timing`

```bash
$PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
taskset -c 0-7 $PY bench/gr00t_sonic.py timing --hz 0,5
```

One raw 640x480 frame of the squat episode (episode 29, frame 0), the prompt
string and the raw state, through the Python binding: preprocessing,
tokenizing, state normalization, noise (numpy), `vla_hip_predict`,
unnormalizing the 78 dims. 10 warmup calls, then 100 calls back to back and
60 s at each rate (150 calls at 2.5 Hz, 300 at 5 Hz), each call on an
absolute schedule. The engine column is the engine's own time for the same
calls (`Stats.ms_total`). In ms, p50 (p99):

| configuration | rate | observation to action | engine | host work |
|---------------|------|----------------------:|-------:|----------:|
| BF16, 4 steps | back to back | 62.4 (66.5) | 61.5 (63.4) | 0.9 |
| BF16, 4 steps | 2.5 Hz | 65.6 (66.7), max 66.9 | 63.9 (64.8) | 1.7 |
| BF16, 4 steps | 5 Hz | 65.7 (66.9), max 67.1 | 64.0 (64.9) | 1.7 |
| int8 DiT, 2 steps | back to back | 37.0 (38.6) | 36.1 (37.6) | 0.9 |
| int8 DiT, 2 steps | 2.5 Hz | 40.2 (41.3), max 42.2 | 38.4 (39.2) | 1.8 |
| int8 DiT, 2 steps | 5 Hz | 40.3 (41.5), max 42.0 | 38.5 (39.6) | 1.8 |

`taskset -c 0-7`, the VLA cores in this deployment, changes nothing
(BF16 at 5 Hz 65.7 (66.9); int8 DiT at 2 steps 40.2 (41.4)).

### Paced calls

```bash
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --keepalive 2000
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase --keepalive 2000
taskset -c 1-7 $PY bench/gr00t_sonic.py timing --hz 5 --seconds 30 --busy-cores 0,8
```

Paced calls cost about 2.5 ms more in the engine and 0.8 ms more on the host
than back-to-back ones. The GPU sits idle 130-360 ms between them and the
next call starts on an idle GPU. Split by phase (eager, BF16, 4 steps,
`--phase`), the cost sits at the start of the call: vision 10.86 ms against
9.74 back to back, 2.1 ms outside the phases against 0.5 (input upload, first
launch); prefix and denoise do not move (12.20 / 39.37 against 12.22 /
39.34). Keeping the GPU from idling removes most of it: with a separate
process launching a one-wave kernel every 2 ms (`--keepalive 2000`,
`bench/gpu_keepalive`), the 5 Hz engine p50 drops from 64.2 to 62.2 ms (back
to back it costs 0.2 ms) and vision returns to 9.92 ms. Keeping the CPU awake
instead (one busy core per CCD, `--busy-cores 0,8` with the script on cores
1-7; a busy-core workaround for package C-states without root) does not
help (65.2 ms): the busy cores take package power and memory bandwidth.
These numbers came from a scratch probe; the commands above rerun them
(2026-11-06, 150 calls at 5 Hz each): engine 64.0 at 5 Hz against 61.8,
vision 10.46 against 9.79, 1.98 ms outside the phases against 0.47; with the
keepalive 62.2 and vision 9.82; with the busy cores 65.0. When the VLA renders its view on the GPU right before every inference, that
wakes the GPU; the PyTorch ROCm 5 Hz p50 equals its idle one, and vla-hip's
engine comes within 1 ms of its back-to-back time next to a render (62.5
against 61.5; next section).

### Next to the closed loop's load: `bench/gr00t_sonic_loop.py`

```bash
PY=$PY bench/gr00t_sonic_loop.sh          # 3 configurations x 3 loads x 2.5 / 5 Hz, 45 s each
$PY bench/gr00t_sonic_loop.py --load full --hz 5 --seconds 45     # one run
```

`bench/gr00t_sonic_loop.py` rebuilds the closed loop from public parts
(section 3), at these rates and on these cores:

| process | cores | every | work |
|---------|-------|-------|------|
| bus | 15 | 1 ms | the EtherCAT master emulation: read the RxPDO image, two 0.5 ms MuJoCo steps of the G1 with the drives' PD law (CSP), write the TxPDO image |
| wbc | 14 | 20 ms | read TxPDO; the newest chunk's token for the sim time, snapped to the 1/16 grid; the decoder observation (994 values); the decoder on ONNX Runtime's CPU EP, one thread; write RxPDO |
| vla | 0-7 | 1 / rate | snapshot TxPDO, render the 640x480 pelvis view with EGL from its own model, then `bench/gr00t_sonic.py`'s observation to action; push the chunk over ZMQ |
| parent | 8-13 | | an elastic band on the pelvis for the whole run; the timings |

The parts:

- **Decoder**: the release decoder of `nvidia/GEAR-SONIC` ([1, 994] in,
  [1, 29] out; 0.70 ms p50 alone on core 14).
- **Robot**: gear_sonic's `g1_29dof_with_hand` MJCF and its 50 meshes (43
  actuated joints, qpos of 50 as in the GEAR-SONIC G1 model).
- **Controller**: gains, default pose, action scale and joint orders from
  `gear_sonic_deploy`'s `policy_parameters.hpp`. The observation follows
  `g1_deploy_onnx_ref.cpp`: the token, then 10 frames each of base angular
  velocity, joint positions relative to the default pose, joint velocities,
  last actions and gravity direction, oldest first, in IsaacLab order. The
  target is default + action x scale.
- **Scene and state**: a level pelvis camera over a grey backdrop and floor. The VLA builds the dataset's 43-d state
  from the sim: the 29 body joints in IsaacLab order, then zeros. That is
  what the dataset holds, though `meta/info.json` names the 43 values in the
  MJCF's order: its statistics put the knees at 9 and 10 (0.15-2.3 rad) and
  every value from 29 on at 0.

Three loads, 45 s per run, each on a quiet GPU (no other `/dev/kfd` user,
then 15 s idle; `bench/gr00t_sonic_loop.sh`, 2026-11-05):

- `none`: the VLA alone on a recorded frame;
- `render`: it renders before each inference, without bus or wbc;
- `full`: all four processes.

Observation to action in ms, p50 (p99); the rendering and the state come
apart (4.8 ms p50 under the full load; the PyTorch ROCm closed-loop rows give 3.8 ms for
rendering and observation building):

| configuration | rate | PyTorch ROCm | none | render | full | speedup, full |
|---------------|------|-------------:|-----:|-------:|-----:|--------------:|
| BF16, 4 steps | 2.5 Hz | 124 (163) | 65.8 (67.1) | 63.8 (64.8) | 64.4 (65.5) | 1.9x |
| BF16, 4 steps | 5 Hz | 123 (124) | 65.7 (67.3) | 63.9 (64.9) | 64.6 (65.6) | 1.9x |
| int8 DiT, 2 steps | 2.5 Hz | | 40.1 (41.4) | 38.0 (39.0) | 38.8 (39.9) | |
| int8 DiT, 2 steps | 5 Hz | | 40.1 (41.6) | 38.2 (39.1) | 39.1 (40.1) | |
| int8 DiT FFN only, 2 steps | 2.5 Hz | | 41.9 (42.9) | 40.0 (41.4) | 40.8 (41.7) | |
| int8 DiT FFN only, 2 steps | 5 Hz | 81 (118) | 41.9 (43.6) | 40.1 (43.2) | 40.9 (41.6) | 2.0x |

The PyTorch ROCm int8 row has the FFN-only scope, so its speedup is taken
against that row (against int8 for every DiT GEMM it would be 2.1x). One call
of the FFN-only `none` run at 5 Hz took 167 ms (the `render` run's slowest
74.5 ms) with no other `/dev/kfd` user seen; a rerun of that case (22:53)
gave 42.0 (43.4), slowest 43.9 ms. The other runs' slowest calls stay within
2 ms of their p99.

What the load does:

- **The render helps.** Rendering right before the inference takes about 2
  ms off it (engine p50 64.0 to 62.4 BF16, 38.4 to 36.6 int8 DiT), because it
  wakes the GPU first (paced calls, above).
- **The CPU loops cost a little.** The bus and wbc processes add 0.5-0.8 ms
  over the render alone (engine 62.9 / 63.2 BF16, 37.4 / 37.6 int8 DiT): the
  CPU and GPU share package power and memory bandwidth.
- **Observation age.** The token index the wbc takes (p50) is 13 at 2.5 Hz and
  9 at 5 Hz for BF16, 13 and 7 for int8 DiT at 2 steps. The PyTorch ROCm baseline's are 16,
  11 and 10. Each is about (latency + half a period) / 20 ms. The max of 39
  the script prints comes from the warm-up chunk before the first measured
  one.

The loop's own timing runs without SCHED_FIFO, isolated cores
and PM QoS (root here) on a generic kernel:

- **wbc**: no 20 ms tick missed. Decoder p50 0.88-0.95 ms, p99.9 1.60-2.25
  ms, max 4.1 ms; the PyTorch ROCm baseline's p99.9 is 1.80-2.42 ms.
- **bus**: the work per cycle matches the PyTorch ROCm closed-loop reports: p50 120-129 µs, p99.9
  214-246 µs, max 362 µs, against 175 / 296 / 463 µs on the PyTorch ROCm closed-loop runs. But wake-ups come
  up to 2.8 ms late (p99.9 1.3-1.4 ms), so 63-96 of ~45,000 cycles overran
  1 ms, where those PyTorch ROCm runs report none.

The VLA's times do not depend on that. What still differs from a full real-time demo loop:

- **Motion**: the band holds the pelvis for the whole run, so the robot does
  not squat or walk as in free-locomotion demo runs; the decoder, the PD and the
  physics run every tick all the same (6-8 contacts, state finite).
- **Observation building and scene**: here they are rebuilt from public
  sources; a private orchestrator's own scene code is not used here.
- **Recorder**: no separate demo recorder runs during the timed loops here.

### Thirty minutes at 5 Hz

```bash
CONFIGS=bf16_4 LOADS=full RATES=5 RUN_SECONDS=1800 PY=$PY bench/gr00t_sonic_loop.sh
CONFIGS=i8ffn_2 LOADS=full RATES=5 RUN_SECONDS=1800 PY=$PY bench/gr00t_sonic_loop.sh
```

Acceptance runs last 30 minutes. The same, with the full load
(2026-11-05 21:29 and 21:59, no other `/dev/kfd` user):

| | BF16, 4 steps | int8 DiT FFN, 2 steps | PyTorch ROCm, BF16, 4 steps |
|-|--------------:|----------------------:|----------------------------:|
| VLA calls | 9,000 | 9,000 | 9,011 chunks |
| observation to action p50 / p99 / max, ms | 64.7 / 66.0 / 75.6 | 40.9 / 41.8 / 49.8 | 123 / 177 / - |
| engine p50 / p99, ms | 63.3 / 64.5 | 39.5 / 40.4 | |
| wbc ticks, past 20 ms | 90,005, 0 | 90,003, 0 | 90,676, 0 |
| decoder p99.9 / max, ms | 1.93 / 4.73 | 1.76 / 4.16 | 2.42 / - |
| bus cycles, past 1 ms | 1,800,071, 3,306 | 1,800,047, 3,175 | 1,813,576, 0 |
| bus exec p99.9 / max, µs | 250 / 1838 | 260 / 610 | 302 / 500 |

Over half an hour vla-hip's p50 stays where the 45 s runs put it (64.7
against 64.6, 40.9 against 40.9) and its p99 within 1.4 ms of the p50, where
the PyTorch ROCm p99 sits 54 ms above its p50. The bus overruns are this
machine's real-time setup (previous section), 0.18% of the cycles in both
runs.

### Against the PyTorch ROCm baseline

| configuration | PyTorch ROCm | vla-hip | speedup |
|---------------|-------------:|--------:|--------:|
| BF16, 4 steps, idle GPU p50 | 123 (287 before its optimization) | 61.4 engine / 62.4 observation to action | 2.0x (4.7x over 287) |
| BF16, 4 steps, closed loop at 2.5 Hz, p50 (p99) | 124 (163) | 64.4 (65.5) next to the rebuilt loop; 65.6 (66.7) alone | 1.9x |
| BF16, 4 steps, closed loop at 5 Hz, p50 (p99) | 123 (124) | 64.6 (65.6); 65.7 (66.9) alone | 1.9x |
| BF16, 4 steps, closed loop at 5 Hz for 30 minutes, p50 (p99) | 123 (177) | 64.7 (66.0) | 1.9x (p99 2.7x) |
| int8 DiT FFN, 2 steps, idle GPU p50 | 81 | 38.0 engine; 36.0 with int8 for every DiT GEMM | 2.1x (2.25x) |
| int8 DiT FFN, 2 steps, closed loop at 5 Hz, p50 (p99) | 81 (118) | 40.9 (41.6) next to the rebuilt loop; 39.1 (40.1) with int8 for every DiT GEMM | 2.0x (2.1x) |

What still differs:

- **int8 scheme**: the same FFN-only scope (`VLA_HIP_GR00T_I8_FFN`), but the
  PyTorch baseline's scale granularity and rounding may differ (section 6).
- **The loop**: rebuilt from public parts (above), without a real-time kernel setup.
- **Timer**: PyTorch closed-loop rows give rendering and observation building
  (3.8 ms) separately; the observation-to-action column starts from the
  rendered frame.
- **Software**: the PyTorch ROCm baseline used ROCm 7.2.4 on a PREEMPT_RT
  kernel; these vla-hip numbers use ROCm 7.2.1 on a generic 7.0 kernel, with
  vla-hip's HIP graph.

## 10. Open-loop accuracy

```bash
$PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop
```

The open-loop measure: predict 40 steps from a recorded frame and compare
the 40 x 64 motion-token values with the recorded ones, as MSE before
snapping and as the share that lands on the recorded value once snapped to
the 1/16 grid. `openloop` takes 5 frames per episode (evenly spaced, each
with 40 frames ahead), 270 samples; one noise stream per seed:

| | noise seed 0 | seed 1 |
|-|-------------:|-------:|
| vla-hip BF16, 4 steps | 0.00242, 71.4% | 0.00269, 70.9% |
| vla-hip int8 DiT, 4 steps | 0.00242, 71.3% | 0.00269, 70.9% |
| vla-hip int8 DiT, 2 steps | 0.00210, 70.3% | 0.00230, 70.0% |
| vla-hip int8 DiT FFN only, 4 steps | 0.00242, 71.4% | 0.00269, 70.9% |
| vla-hip int8 DiT FFN only, 2 steps | 0.00210, 70.3% | 0.00230, 70.0% |
| PyTorch ROCm, BF16, 4 steps (269 samples) | 0.0022-0.0027 over repeated runs, ~71% | |

Int8 weights do not move these measures at the digits shown; two flow steps
lower both the MSE and the grid share a little. The optional configuration stays within run-to-run scatter on these measures.

The model card quotes 0.001-0.003. A decoded joint-target deviation measure (0.030 rad) needs the SONIC decoder
and is not reproduced here.

## 11. Isaac-GR00T's policy-server protocol

To put vla-hip behind Isaac-GR00T's policy-server clients (the model card's
`run_gr00t_server` step), `python/vla_hip_gr00t_server.py` stands in for Isaac-GR00T's
`python -m gr00t.eval.run_gr00t_server` (at 3df8b38) on a GR00T N1.7 GGUF, so
Isaac-GR00T's clients (`PolicyClient`, the GEAR-SONIC demo's VLA client)
drive vla-hip unchanged:

```bash
$PY python/vla_hip_gr00t_server.py --gguf $GR00T_SONIC_GGUF \
    --embodiment-tag unitree_g1_sonic --tokenizer $SONIC_TOKENIZER --port 5555   # [--use-sim-policy-wrapper]
$PY tests/test_gr00t_server.py      # its check; ends with "test_gr00t_server: PASS"
```

The protocol is Isaac-GR00T's: ZeroMQ REP on `tcp://HOST:PORT`,
msgpack-numpy requests `{"endpoint", "data", "api_token"}`, the endpoints
`ping`, `kill`, `reset`, `get_modality_config` (the embodiment's
`ModalityConfig`s as Isaac-GR00T's serializer sends them) and `get_action`
(`{"observation", "options"}` in, `[action, info]` out). The observation is
`Gr00tPolicy`'s nested one (`video {key: uint8 (B, T, H, W, 3)}`,
`state {key: float32 (B, T, D)}`, `language {key: [[str]] per item}`) or,
with `--use-sim-policy-wrapper`, the flat one (`video.key`, `state.key`, the
language key with `[str]` per item). Actions come back in robot units,
`{key (flat: action.key): float32 (B, horizon, D)}`, with
`info = {"vla_hip_ms", "pre_ms", "post_ms": [per item]}`: the engine's own
time, and the server's before it (image, prompt, state) and after it
(unnormalizing). `--oracle LIBVLA` serves vla.cpp's `libvla.so` (its CPU or
ROCm build) behind the same protocol instead, through
`python/vla_hip_server.py`'s `OracleModel`.

The server does the client's part too. The embodiment's modality config,
statistics, projector slot and image sizes come from the GGUF (vla.cpp's
converter stores them); observations go through Isaac-GR00T's eval
preprocessing as in `bench/gr00t_sonic.py` (section 7); the actions are
unnormalized. It needs pyzmq, msgpack-numpy, tokenizers and opencv (all in
the venv of section 2) and a Qwen3-VL `tokenizer.json` in `--tokenizer`
(section 3). It refuses relative actions and sin / cos or mean / std state
encodings at start. `options={"noise": float32 [40, 132]}` fixes a call's
noise.

`tests/test_gr00t_server.py` checks it on this checkpoint: two dataset frames
(squat, walk and turn around) in one batch, nested and flat, bit for bit
equal to `bench/gr00t_sonic.py`'s path; it passes with Qwen3-VL-2B-Instruct's
tokenizer and with vrfai's copy of Cosmos-Reason2-2B's. Through the protocol
one 640x480 frame takes 63.9 ms p50 (65.6 p99) back to back, 62.4 ms of it in
the engine: msgpack, ZeroMQ and the preprocessing add ~1.5 ms. Batch items
run one after the other. Each prompt length is a geometry with its own HIP
graph, captured at its first call (about twice that call's time) and
replayed after that; vla-hip keeps the last 8, so alternating prompts replay
too.

### Simulation demo: the G1 through the protocol

```bash
$PY bench/gr00t_sonic_demo.py run     # 40 s in real time; writes outputs/sonic_demo/run.npz
$PY bench/gr00t_sonic_demo.py render outputs/sonic_demo/run.npz outputs/sonic_demo/g1_demo.mp4
```

`bench/gr00t_sonic_demo.py` puts the server above into the closed loop of
section 9 and lets the G1 go: the pelvis band holds for the first 2 s, then
the robot stands, squats, lunges and walks on GEAR-SONIC's decoder alone.
Its VLA process is an Isaac-GR00T policy client: every 0.2 s it renders the
pelvis camera, builds the observation from the sim, sends `get_action` over
ZeroMQ to `python/vla_hip_gr00t_server.py` and hands the 40-step chunk to
the wbc. The bus and wbc are the loop's, with the bus logging the qpos at
50 Hz. The instruction follows a timeline (`--script`; default stand 0-3 s,
squat 3-11, stand 11-15, do a forward lunge 15-23, stand 23-27, walk and
turn around 27-40), and each instruction is called once before the run, so
no HIP graph capture falls inside it. `render` draws the log afterwards at
1280x720 and 50 fps: a camera following the pelvis, the robot camera inset,
and each call's instruction, engine time and round trip.

Three runs of the default script on 2026-11-13 (BF16, 4 steps, 5 Hz, 199
calls each): round trip p50 63.6-63.7 ms (p99 64.4-67.5), engine p50
61.2 ms; none fell; the squat takes the pelvis from 0.78 to 0.47 m and the
walk covers 5-10 m. What shaped the script:

- A lunge asked for in the middle of a squat (squat from 5 s, lunge from
  15 s) felled the G1 1.2 s later. With 4 s of stand between the motions,
  no run fell; the training episodes each start from standing.
- The squat needs the dataset's state layout (above, under "Scene and
  state"): with the joints filled in the order `meta/info.json` names,
  the pelvis stayed above 0.74 m.

#### The web page, and three engines in the same loop

On a machine with none of this page's setup, [g1-demo.md](g1-demo.md) goes
from a fresh clone to the page with one script
(`bench/gr00t_sonic_demo_setup.sh`).

```bash
PY=$PY bench/gr00t_sonic_demo.sh     # vla-hip, vla.cpp ROCm, vla.cpp CPU; then the page and its zip
```

`bench/gr00t_sonic_demo.sh` runs the default script once for each engine
behind the same server (`run --oracle` puts vla.cpp's `libvla.so` there;
its CPU engine runs 8 threads on the client's cores 0-7), renders a clean
video of each (`render --clean`: the robot camera inset, no overlay), and
writes `index.html` (the template `bench/gr00t_sonic_demo.html` with the
runs' data inlined), the videos and a zip of them. English and Chinese, four
tabs: the vla-hip run with the instruction, each call's latency, the GPU's
use and headroom, the package power and each process's CPU in step with the
video; the layered architecture by hardware, with a timing chart of 1.2 s
per engine; the three engines side by side; the numbers. Open `index.html`
from disk, or serve it with HTTP Range support (Python's `http.server` has
none, and the videos cannot seek without it).

`bench/gr00t_sonic_grid.py` puts a session's clean videos side by side on
one clock, each with what its run logged at that moment: the instruction, the
policy rate (answers in the last 2 s) and the median round trip, the GPU, the
server's CPU cores and the package power over the last 0.5 s, the plan's age
(PLAN USED UP on its last token) and FALLEN below 0.30 m. It needs only
Pillow and ffmpeg; the README's `docs/img/g1_sonic_engines.webp` is the
v0.3.3 page's session at 2x speed:

```bash
python3 bench/gr00t_sonic_grid.py g1_grid.mp4 outputs/sonic_demo/hip \
    outputs/sonic_demo/vlacpp_rocm outputs/sonic_demo/vlacpp_cpu
SPEED=2 bench/libero_video/preview.sh g1_grid.mp4 docs/img/g1_sonic_engines.webp
```

During a run the parent process (cores 8-13) samples every 50 ms: the GPU's
busy percent (amdgpu's `gpu_busy_percent`, a running average); the client's
time on the GPU's graphics engine (DRM fdinfo; the engine's compute goes
through KFD, which fdinfo does not report, so inference is shown as busy
less rendering); the package power (amdgpu's PPT, the whole APU, with 3 s
of idle before the server loads); and each process's run time from the
scheduler (`/proc/PID/task/*/schedstat`). Per-core shares from `/proc/stat`
do not work here: they come from the 1 kHz tick (`CONFIG_HZ=1000`), which
aliases with the bus's 1 kHz loop, and put core 15 anywhere from 1% to
27%. The server also returns its own time split (`pre_ms`, `post_ms`), and
the wbc logs which token of the chunk it used, so the page shows how old
the plan was when the robot acted on it.

Three sessions of the three engines on 2026-11-16 (BF16, 4 steps, the
default script, 40 s):

| engine | round trip p50 | calls a second | plan age when used, p50 | plan used up | GPU busy | package power (idle 11-13 W) |
|--------|---------------:|---------------:|------------------------:|-------------:|---------:|-----------------------------:|
| vla-hip | 63.6-63.7 ms | 4.8-4.9 | 160 ms | 0% | 32.5-32.6% | 49.1-49.3 W |
| vla.cpp ROCm | 177.3-177.5 ms | 4.7-4.8 | 280 ms | 0-0.4% | 84.5-85.5% | 80.1-80.3 W |
| vla.cpp CPU, 8 threads | 379-527 ms | 1.3-1.7 | 680-780 ms | 33-66% | 0.1-0.5% | 64.8-68.3 W |

"Plan used up": the share of the wbc's ticks with the chunk past its 40th
step, when the decoder repeats the last token until the next chunk lands.

The wbc on core 14 in the third session (`runs-web-20261116-2`, read from each
run's `run.npz`: `wbc_dec` for the decoder, `u_proc` for the process's share
of one core from schedstat, samples after the first 3 s):

| engine next to it | decoder p50 / p99.9 / max | ticks past 20 ms | wbc process, share of core 14 (median / p95) |
|-------------------|--------------------------:|-----------------:|---------------------------------------------:|
| vla-hip | 0.89 / 1.86 / 1.92 ms | 0 of 2,001 | 5.7% / 8.1% |
| vla.cpp ROCm | 1.44 / 2.17 / 2.39 ms | 0 of 2,002 | 7.7% / 10.3% |
| vla.cpp CPU | 0.87 / 1.29 / 1.39 ms | 0 of 2,026 | 5.4% / 6.0% |

The decoder runs on the CPU in every case; it is slower next to vla.cpp's
ROCm backend, which keeps the GPU 85% busy, through the shared memory
system. The bus process on core 15 takes 10-11% of its core (median).
vla-hip runs the same loop in a third of the GPU and 31 W less package
power than vla.cpp's ROCm backend. Falls and walks are not the same each
run (the noise is sampled, the timing differs): over every recorded run of
the default script, vla-hip fell in 0 of 8 and started the walk in 7 of 8,
vla.cpp ROCm fell in 1 of 4 (16.6 s, as the lunge began) and walked in 2,
vla.cpp CPU fell in 2 of 4 (7.0 and 25.0 s) and walked in 3. The page
counts them the same way (`web --history`); its videos are the session in
which the CPU engine fell at 25.0 s.

#### How often to call the VLA

The demo asks every 0.2 s because the PyTorch ROCm baseline it follows does
(SONIC's VLA at 5 Hz, the decoder at 50 Hz, the robot at 1 kHz) and because
a 40-token chunk lasts 800 ms, so a 5 Hz policy acts on the first fifth of
each plan. With the 5 ms of rendering before each call, vla-hip's round trip
would allow about 14 Hz in BF16 (64 ms) and 24 Hz with int8 DiT weights and
2 flow steps (37 ms). `bench/gr00t_sonic_hz.sh`
asks how far raising the rate is worth it: the default script with the VLA
at 5, 7.5, 10 and 14 Hz (BF16, 4 steps) and at 10 and 15 Hz (int8 DiT,
2 steps; `VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2`), three rounds with the
settings interleaved, each run alone on the GPU:

```bash
PY=$PY CHART_PY=<python with matplotlib> bench/gr00t_sonic_hz.sh   # outputs/sonic_demo/hz, about 25 min
```

Three rounds on 2026-11-19 (an engine build whose outputs are v0.3.3's bit for
bit; mean of the three runs, range in brackets where the runs differ):

| setting | calls a second | round trip p50 | plan age when used, p50 | joint acceleration RMS (rad/s²) | pelvis tilt p95 | GPU busy | package power (idle 12-13 W) | fell | walked |
|---------|---------------:|---------------:|------------------------:|--------------------------------:|----------------:|---------:|-----------------------------:|-----:|-------:|
| BF16, 4 steps, 5 Hz | 4.9 | 63.8 ms | 160 ms | 23.8 (21.3-25.7) | 10.3° | 33% | 49.3 W | 0/3 | 3/3 |
| BF16, 4 steps, 7.5 Hz | 7.3 | 63.8 ms | 120 ms | 27.3 (25.4-29.4) | 9.8° | 48% | 65.7 W | 0/3 | 3/3 |
| BF16, 4 steps, 10 Hz | 9.7 | 63.8 ms | 107 ms (100-120) | 46.5 (32.0-59.2) | 11.0° | 63% | 80.7 W | 0/3 | 3/3 |
| BF16, 4 steps, 14 Hz | 13.4 | 65.9 ms | 100 ms | 36.2 (28.3-40.3) | 31.2° (9.8-73.6) | 85% | 87.5 W | 1/3 (24.6 s) | 2/3 |
| int8 DiT, 2 steps, 10 Hz | 9.7 | 36.8 ms | 80 ms | 26.7 (20.8-33.4) | 11.4° | 37% | 55.1 W | 0/3 | 3/3 |
| int8 DiT, 2 steps, 15 Hz | 14.6 | 36.7 ms | 60 ms | 30.4 (26.8-32.4) | 10.3° | 54% | 73.3 W | 0/3 | 3/3 |

The plan age is the wbc's token index times 20 ms, so about the round trip
plus half the call period, in 20 ms steps. The joint acceleration is the
RMS of the second difference of the 29 body joints in the 50 Hz log while
the robot is free and up: lower is smoother. No setting used a plan up.

- A higher rate gives fresher plans, not smoother motion. In BF16, 5 to
  14 Hz cuts the plan's age from 160 to 100 ms, while the joint
  acceleration rises (23.8 to 36-47) and the package power goes from 49 to
  88 W. Each answer is a new sample from new noise, and the wbc switches to
  it at once: more answers, more switches.
- The 160 to 100 ms floor is the round trip. Above 10 Hz in BF16 only
  the power goes up; 14 Hz asks for more than the 64 ms round trip gives
  (13.4 answered), the GPU is 85% busy, and one run of three fell.
- int8 DiT weights with 2 steps halve the round trip (36.8 ms), so at 10 Hz
  the plan is 80 ms old with the motion as smooth as BF16 at 5 Hz (26.7
  against 23.8, within the runs' spread), for 6 W more than BF16 at 5 Hz and
  26 W less than BF16 at 10 Hz. At 15 Hz it reaches 60 ms.
- For the demo, BF16 at 5 Hz stays the default: the smoothest motion, the
  lowest power, and two thirds of the GPU free. Where reaction time matters
  (a moving target, an interruption), int8 with 2 steps at 10 Hz. Section 6
  and section 10 give what int8 and 2 steps cost in accuracy.

`bench/gr00t_sonic_hz.py` makes the summary (`summary`, the table above and
`summary.json`), a 3 x 2 video of round 1 of each setting on one clock
(`grid`, under each tile its numbers and the three rounds' tally) and a
four-panel chart (`chart`: plan age, joint acceleration, power, GPU):

![plan age, joint acceleration, power and GPU of the six settings](img/g1_sonic_hz_chart.png)

The demo's questions and answers, this sweep's among them, are in
[g1-demo-faq.md](g1-demo-faq.md).

Next, not done yet: a second model on the same GPU next to the VLA (the
FoundationStereo HIP port, stereo depth, in the headroom the page shows);
more of the checkpoint's instructions (kick, dance, jump on one leg); a live
version, served from this machine, that takes instructions from the
viewer; and the gap between a real camera's frames and the training views,
offline, before any physical G1. A first look at that gap in simulation
(the image replaced by photos and realistic scenes, open and closed loop),
and a walk-onset issue found on the way that has nothing to do with the
camera, are in [g1-real2sim2real.md](g1-real2sim2real.md).

It is the loop of section 9, so the same limits hold (no SCHED_FIFO,
isolated cores or PM QoS; the scene and observation building rebuilt from
public parts), and the robot camera sees the grey scene the training views
show. A physical G1 needs its own bus in place of MuJoCo's, and the gap
between its camera and the training views checked (a G1 has no pelvis
camera; [g1-real2sim2real.md](g1-real2sim2real.md#3-cameras)).

## 12. Reproduce, end to end

With the variables, builds and venv of section 2 and the downloads of
section 3:

```bash
# GGUF (section 5)
PYTHONPATH=$VLA_CPP/build-cpu/_deps/llama-src/gguf-py $PY \
    $VLA_CPP/scripts/convert_gr00t_n1_7_to_gguf.py --ckpt $SONIC_CKPT --out $GR00T_SONIC_GGUF
sha256sum $GR00T_SONIC_GGUF      # a5337a3c589f424454a05a901db3738703387da8a6e338e08ac43a1a0e0e7399

# inputs (committed; this rewrites them bit for bit), vla.cpp references, gate (sections 7, 8)
$PY bench/gr00t_sonic.py inputs
REGEN=1 tests/run_gate_gr00t_sonic.sh

# engine, observation to action, paced calls (section 9)
bench/ab.sh -s gr00t-sonic -w 900 ./vla-hip
$PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
taskset -c 0-7 $PY bench/gr00t_sonic.py timing --hz 0,5
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --keepalive 2000
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase --keepalive 2000
taskset -c 1-7 $PY bench/gr00t_sonic.py timing --hz 5 --seconds 30 --busy-cores 0,8

# closed loop: 45 s runs, then 30 minutes (section 9)
PY=$PY bench/gr00t_sonic_loop.sh
CONFIGS=bf16_4 LOADS=full RATES=5 RUN_SECONDS=1800 PY=$PY bench/gr00t_sonic_loop.sh
CONFIGS=i8ffn_2 LOADS=full RATES=5 RUN_SECONDS=1800 PY=$PY bench/gr00t_sonic_loop.sh

# open-loop accuracy (section 10)
$PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop

# Isaac-GR00T's policy-server protocol and the simulation demo (section 11)
$PY tests/test_gr00t_server.py
$PY bench/gr00t_sonic_demo.py run
$PY bench/gr00t_sonic_demo.py render outputs/sonic_demo/run.npz outputs/sonic_demo/g1_demo.mp4
PY=$PY bench/gr00t_sonic_demo.sh          # the three engines, the web page and its zip
PY=$PY CHART_PY=<python with matplotlib> bench/gr00t_sonic_hz.sh   # how often to call the VLA
```

Latency runs want a quiet machine: no other `/dev/kfd` user and no
CPU-heavy job (they share the memory bandwidth). `bench/ab.sh -w` and
`bench/gr00t_sonic_loop.sh` wait for the GPU; the other commands do not.

## 13. Pitfalls met on the way

- curl stopped the third shard at a quarter and still returned 0: check
  every shard's size and sha256 against the tree API (section 3).
- No embodiment setting means the LIBERO projectors and no error:
  `VLA_GR00T_EMBODIMENT=unitree_g1_sonic` for vla-hip and vla-oracle
  (section 5).
- `letter_box_transform: false` does not mean no letterbox on Isaac-GR00T's
  albumentations path (section 7).
- The state is built by group in the processor's order, not by slicing the
  raw 43-d vector (section 7).
- The template's tokenizer is gated; Qwen3-VL-2B-Instruct's gives the same
  ids (sections 3, 7).
- `gguf` comes from vla.cpp's build tree, not from the venv (section 5).
- The GitHub API rate-limits unauthenticated reads; a blobless clone does not
  (section 3).
- A download command that ran twice put two curls on one output file; the
  decoder came out 86 KB longer and did not parse. Checking the sha256
  against the tree API caught it (section 3 downloads to a new name).
- Paced calls start on an idle GPU; a render or any other GPU work just
  before the inference hides it (section 9).
- gear_sonic's meshes are LFS objects; without git-lfs,
  `media.githubusercontent.com` serves them (section 3).

## 14. Files

| path | content |
|------|---------|
| `$SONIC_CKPT` | the checkpoint and `gr00t-sonic.gguf` |
| `$SONIC_DS` | the dataset: `data/`, `videos/`, `meta/` |
| `$SONIC_ASSETS` | the SONIC decoder (`model_decoder.release.onnx`), its configs, `g1/` (MJCF and meshes) |
| `$SONIC_TOKENIZER` | Qwen3-VL's `tokenizer.json` |
| `bench/gr00t_sonic.py` | preprocessing; `inputs`, `openloop`, `timing` (`--phase`, and the side loads `--keepalive`, `--busy-cores`) |
| `bench/gpu_keepalive.hip` | the `--keepalive` side load, a one-wave kernel every N µs (`make HIP_ARCH=gfx1151 bench/gpu_keepalive`) |
| `bench/gr00t_sonic_loop.py`, `bench/gr00t_sonic_loop.sh` | the rebuilt closed loop and its runs |
| `bench/ab.sh`, set `gr00t-sonic` | the engine cases |
| `tests/data/gr00t_sonic/<prompt>/` | the 8 input sets and their vla.cpp `ref.f32` |
| `tests/run_gate_gr00t_sonic.sh` | the gate: 24 checks against vla.cpp and graph == eager; in `make test` when the GGUF exists |
| `python/vla_hip_gr00t_server.py`, `tests/test_gr00t_server.py` | Isaac-GR00T's policy-server protocol over vla-hip, and its check against `bench/gr00t_sonic.py` |
| `bench/gr00t_sonic_demo.py`, `bench/gr00t_sonic_demo.html`, `bench/gr00t_sonic_demo.sh` | the simulation demo: the G1 free in the loop, driven through the protocol; `run` (with the CPU and GPU sampling), `render`, `web` and its page template |
| `bench/gr00t_sonic_grid.py` | a session's engines side by side on one clock, each with its logged rate, round trip, GPU, CPU, power, plan age and fall (the README's WebP) |
| `bench/gr00t_sonic_hz.sh`, `bench/gr00t_sonic_hz.py` | how often to call the VLA: six settings, three rounds; `summary`, `grid` (3 x 2 video), `chart` |
| `src/gr00t.c` | `VLA_HIP_STEPS` for GR00T N1.7 and VLA-JEPA; `VLA_HIP_GR00T_I8_FFN`; a graph for each of the last 8 geometries |
| logs on the measuring machine (not in git) | `outputs/ab/sonic-20261105-183336.log`, `outputs/ab/sonic-ffn-20261105.log`, `outputs/sonic/loop-20261105.log`, `outputs/sonic/loop-ffn-20261105.log`, `outputs/sonic/loop-30min-{bf16,i8ffn}-20261105.log`, `outputs/sonic/paced-20261106.log` |
