# GR00T N1.7 on the GEAR-SONIC checkpoint: download, conversion, int8, measurement

The PyTorch ROCm baseline drives NVIDIA's GEAR-SONIC whole-body controller with a
GR00T N1.7 checkpoint fine-tuned for the Unitree G1, and quotes the VLA's
latency in PyTorch on ROCm on this chip. This page records how vla-hip was run
on the same checkpoint under the same constraints, step by step, from the
download to the numbers. The ledger entry is in
[roofline.md](roofline.md#gear-sonic-checkpoint-against-the-sonic-demos-pytorch-on-this-chip).
The code came in four commits: `d784211` (inputs, gate, `VLA_HIP_STEPS`),
`ac29a20` (the rebuilt closed loop), `7a744a3` (int8 for the FFN only, the
30-minute runs) and `bef8c69` (Isaac-GR00T's server protocol, a graph per
geometry).

| | the PyTorch ROCm baseline (PyTorch, ROCm 7.2.4) | vla-hip |
|-|-----------------------------------:|--------:|
| BF16, 4 flow steps, idle GPU p50 | 123 ms | **61.4 ms** engine, 62.4 ms observation to action |
| BF16, 4 steps, at 5 Hz in the closed loop, p50 (p99) | 123 (124) ms | 64.6 (65.6) ms observation to action, next to a rebuilt loop's load |
| the same for 30 minutes, p50 (p99) | 123 (177) ms | 64.7 (66.0) ms over 9,000 calls |
| int8 DiT FFN, 2 steps, idle GPU p50 | 81 ms | **38.0 ms** engine with the same int8 scope (36.0 with int8 for every DiT GEMM) |
| int8 DiT FFN, 2 steps, at 5 Hz in the closed loop, p50 (p99) | 81 (118) ms | 40.9 (41.6) ms observation to action, next to a rebuilt loop's load |
| open-loop motion-token MSE, BF16, 4 steps | 0.0022-0.0027 | 0.00242 / 0.00269 (two noise seeds) |
| share on the recorded FSQ grid point | ~71% | 71.4% / 70.9% |

## 1. What has to match

What the PyTorch ROCm baseline fixes, and where vla-hip takes it from:

| constraint | the PyTorch ROCm baseline | vla-hip run |
|------------|--------------|-------------|
| chip | Ryzen AI MAX+ 395, Radeon 8060S (gfx1151) | the same SKU (40 CUs) |
| checkpoint | `wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`, BF16 | the same files, converted to a BF16 GGUF |
| embodiment | `unitree_g1_sonic` | `VLA_GR00T_EMBODIMENT=unitree_g1_sonic` (projector slot 11) |
| observation | one 640x480 ego view, the prompt, 46-d proprioception | frames, prompts and states of the training data, `wsagi/SONIC-VLA-BonesSeed-V2` |
| preprocessing | Isaac-GR00T pinned to 3df8b38 | that commit's eval path, re-implemented in `bench/gr00t_sonic.py` |
| output | 40 steps x (64-d motion token + 2 x 7 hand joints) | the first 78 of the 132 dims, unnormalized |
| flow steps | 4; 2 in the optional configuration | 4; 2 with `VLA_HIP_STEPS=2` |
| int8 | DiT FFN weights (Triton), optional | DiT FFN weights with `VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1`; every DiT GEMM weight with `VLA_HIP_EXPERT_I8=1` alone |
| statistic | idle GPU p50; p50 / p99 of the closed loop at 2.5 and 5 Hz | engine p50 (`bench/ab.sh`); observation to action back to back and at 2.5 / 5 Hz |
| accuracy | open-loop token MSE and FSQ match over 269 samples of 54 episodes | the same measures over 270 samples, 5 per episode |

## 2. Environment

| | |
|-|-|
| host | AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, gfx1151, 40 CUs; the OS sees 30 GiB |
| software | Linux 7.0.0-31-generic (not PREEMPT_RT), ROCm 7.2.1 |
| vla-hip | `d784211` (`ececb8c` plus `VLA_HIP_STEPS` for GR00T), `make HIP_ARCH=gfx1151` |
| vla.cpp | `8b86c0c` (2026-10-19): the converter and `./vla-oracle`'s CPU engine |
| Isaac-GR00T | `3df8b3825d67` (2026-05-07, "Add SONIC embodiment"), read for its preprocessing only |
| Python | 3.10.20 in the LIBERO client venv copy (`.cache/libero_jepa/.venv`): numpy 1.26.4, opencv 4.10.0, pyarrow 12.0.1, av 15.1.0, safetensors 0.8.0, torch 2.9.1+cpu, transformers 5.20.2, tokenizers 0.23.3; `gguf` from vla.cpp's build tree |
| closed-loop venv | 3.10.20 (`uv venv`, `.cache/sonic/loopenv`): mujoco 3.17.0, onnxruntime 1.23.2 (CPU EP), pyzmq 27.3.0, PyOpenGL 3.1.10, opencv-python-headless 5.0.0, numpy 2.2.6, pyarrow 25.0.1, av 17.1.0 |

## 3. Download

Both repositories are public; no token is needed.

**Checkpoint** (`wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`, into
`/home/amd/HF-MODELS/gr00t-sonic`): three BF16 shards of 2,493,353,808,
2,485,427,600 and 1,309,388,056 bytes (5.86 GiB), and the side files the
converter reads: `config.json`, `embodiment_id.json`, `processor_config.json`,
`statistics.json`, `model.safetensors.index.json`,
`experiment_cfg/dataset_statistics.json`. At ~10 MB/s the shards took about
19 minutes.

The first pass ended with the third shard at 319,205,369 bytes and curl
returning 0, so the loop's failure check never fired. Every shard is now
checked against the size and the `lfs.oid` (its sha256) that the Hugging Face
tree API lists, and an incomplete one resumed with `curl -C -`:

```
69a3e112f6a926f4ab1bfb2c2604f2fb3ceef629ee6ca29aa59a98890bfc92d1  model-00001-of-00003.safetensors
85173449264d2ded202e223f8d12455dddf1340a159d3b1e671e2db414d6ec3e  model-00002-of-00003.safetensors
922d8f94b789b09d96acd65a4c30b4c170343669756db1d5f9256dcba9b8c175  model-00003-of-00003.safetensors
```

**Dataset** (`wsagi/SONIC-VLA-BonesSeed-V2`, LeRobot v2.1, into
`/home/amd/HF-MODELS/sonic-vla-ds`): 117 files, 12,553,796 bytes, the total
of the sizes the tree API lists. 54 episodes (one parquet and one H.264
640x480 50 fps ego-view video each), 8 prompts in
`meta/tasks.jsonl` ("dance", "do a forward lunge", "dance the macarena",
"kick", "squat", "stand", "jump on one leg", "walk and turn around"), the
column layout in `meta/modality.json`. The recorded motion tokens are
multiples of 1/16 (27 distinct values in [-0.8125, 0.8125]).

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
    $VLA_CPP/scripts/convert_gr00t_n1_7_to_gguf.py --ckpt $CKPT --out $CKPT/gr00t-sonic.gguf
```

vla.cpp's converter (`scripts/convert_gr00t_n1_7_to_gguf.py`) takes a
GR00T N1.7 snapshot directory as it is. The venv has no `gguf` module;
vla.cpp's build tree carries llama.cpp's `gguf-py`, hence the `PYTHONPATH`.
It wrote `gr00t-sonic.gguf` (6,292,436,096 bytes, sha256
`a5337a3c589f424454a05a901db3738703387da8a6e338e08ac43a1a0e0e7399`) in 6 s:
the 1030 tensors stay BF16, nothing is quantized in the file. Against
`gr00tn1d7-libero-object.gguf` (read with gguf-py), all 58 numeric keys, the
two architecture strings and all 1030 tensor shapes are equal; only three
strings differ: the embodiment mapping, the processor config and the
statistics. `use_relative_action` is 0.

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

The PyTorch ROCm baseline's optional int8 covers the DiT FFN only (Triton kernels).
`VLA_HIP_GR00T_I8_FFN=1` next to `VLA_HIP_EXPERT_I8=1` gives that scope: the
two FFN matrices of every DiT layer go int8 (604M of the 832M weights a flow
step reads, 72.6%), attention, cross-attention K/V and `proj_out2` stay BF16.
How the PyTorch ROCm baseline quantizes them (scale granularity, rounding) is in a report
it cites and that is not public, so the scope matches and the scheme may not.
The GR00T gate runs this mode on its 16 sets too (LIBERO arm max|Δ| 1.6e-3 to
1.1e-2, SONIC sets below), and the default and full-int8 outputs stay bit for
bit what they were (`tests/bitwise.sh`, 52 outputs).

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

`bench/gr00t_sonic.py inputs` writes one input set per prompt to
`tests/data/gr00t_sonic/<prompt>/` (`image0.rgb` 256x256x3, `tokens.i32`,
`state.f32` 46 values, `noise.f32` 40 x 132), from the prompt's first
episode, halfway through the frames that leave 40 ahead: dance episode 0
frame 228, do_a_forward_lunge 7 / 179, dance_the_macarena 14 / 667, kick
20 / 62, squat 29 / 192, stand 36 / 55, jump_on_one_leg 40 / 230,
walk_and_turn_around 47 / 207. The views show the training scene: a grey
backdrop over a tiled floor, between the letterbox bars.

## 8. Against vla.cpp's CPU engine

`ref.f32` of each set comes from `./vla-oracle` (vla.cpp's CPU engine, BF16
weights) with the embodiment set. All 78 dims on all 40 steps, in the
normalized space the engines return:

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

Every set passes the GR00T gate's arm bar (cos >= 0.9999, max|Δ| <= 3e-2).
The kick frame is the sensitive one, in all three modes.
`tests/run_gate_gr00t.sh` runs these 24 checks whenever `GR00T_SONIC_GGUF`
(default `/home/amd/HF-MODELS/gr00t-sonic/gr00t-sonic.gguf`) exists, and
`make HIP_ARCH=gfx1151 test` passed with them.

## 9. Latency

### Engine: `bench/ab.sh -s gr00t-sonic`

The ledgers' rule: one process per run, 30 HIP graph replays after the
warmups, timed by the host wall clock around `vla_hip_predict` (upload of the
preprocessed inputs, compute, download of the [40][132] chunk); 15 s idle
before each run with no other `/dev/kfd` user; median of 3 runs. The squat
set (73 tokens) unless noted; 2026-11-05, log
`outputs/ab/sonic-20261105-183336.log`.

| case | configuration | p50 | p95 |
|------|---------------|----:|----:|
| `sonic` | BF16, 4 steps | **61.37** | 61.97 |
| `sonic_i8` | int8 DiT, 4 steps | 49.72 | 50.32 |
| `sonic_s2` | BF16, 2 steps | 42.07 | 42.23 |
| `sonic_s2_i8` | int8 DiT, 2 steps | **36.04** | 36.95 |
| `sonic_i8ffn` | int8 DiT FFN only, 4 steps | 53.29 | 53.70 |
| `sonic_s2_i8ffn` | int8 DiT FFN only, 2 steps | **38.02** | 38.62 |
| `sonic_t76` | BF16, 4 steps, 76 tokens (do a forward lunge) | 61.59 | 63.02 |

The two FFN-only rows come from a second session (21:13, log
`outputs/ab/sonic-ffn-20261105.log`), whose other cases landed within 0.15
ms of the first's.

Phases (eager calls with events at the boundaries, `--phase`): vision 9.81,
prefix 12.21, denoise 39.44 ms (BF16, 4 steps); 9.82 / 11.68 / 14.15 ms
(int8 DiT, 2 steps). The prompt length barely matters (73 to 76 tokens: +0.2
ms); the 40-action DiT is two thirds of the time.

### Observation to action: `bench/gr00t_sonic.py timing`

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

Paced calls cost about 2.5 ms more in the engine and 0.8 ms more on the host
than back-to-back ones. The GPU sits idle 130-360 ms between them and the
next call starts on an idle GPU. Split by phase (eager, BF16, 4 steps,
`--phase`), the cost sits at the start of the call: vision 10.86 ms against
9.74 back to back, 2.1 ms outside the phases against 0.5 (input upload, first
launch); prefix and denoise do not move (12.20 / 39.37 against 12.22 /
39.34). Keeping the GPU from idling removes most of it: with a separate
process launching a one-wave kernel every 2 ms (`--keepalive 2000`), the 5 Hz
engine p50 drops from 64.2 to 62.2 ms (back to back it costs 0.2 ms) and
vision returns to 9.92 ms. Keeping the CPU awake instead (one busy core per
CCD, `--busy-cores 0,8` with the script on cores 1-7; the PyTorch ROCm baseline's
workaround for package C-states without root) does not help (65.2 ms): the
busy cores take package power and memory bandwidth. These numbers came from
a scratch probe; the options above rerun them (section 11; 2026-11-06, 150
calls at 5 Hz each, `outputs/sonic/paced-20261106.log`): engine 64.0 at 5 Hz
against 61.8, vision 10.46 against 9.79, 1.98 ms outside the phases against
0.47; with the keepalive 62.2 and vision 9.82; with the busy cores 65.0.
The PyTorch ROCm baseline's VLA renders its view on the GPU right before every
inference, which wakes the GPU; its 5 Hz p50 equals its idle one, and
vla-hip's engine comes within
1 ms of its back-to-back time next to a render (62.5 against 61.5; next
section). `taskset -c 0-7`, the cores the PyTorch ROCm baseline gives its
VLA, changes nothing (BF16 at 5 Hz 65.7 (66.9); int8 DiT at 2 steps 40.2
(41.4)).

### Next to the closed loop's load: `bench/gr00t_sonic_loop.py`

The PyTorch ROCm baseline's 2.5 and 5 Hz rows come from its closed loop, whose code is not
public. `bench/gr00t_sonic_loop.py` rebuilds the loop from public parts, at
the PyTorch ROCm baseline's rates and on its cores:

| process | cores | every | work |
|---------|-------|-------|------|
| bus | 15 | 1 ms | the EtherCAT master emulation: read the RxPDO image, two 0.5 ms MuJoCo steps of the G1 with the drives' PD law (CSP), write the TxPDO image |
| wbc | 14 | 20 ms | read TxPDO; the newest chunk's token for the sim time, snapped to the 1/16 grid; the decoder observation (994 values); the decoder on ONNX Runtime's CPU EP, one thread; write RxPDO |
| vla | 0-7 | 1 / rate | snapshot TxPDO, render the 640x480 pelvis view with EGL from its own model, then `bench/gr00t_sonic.py`'s observation to action; push the chunk over ZMQ |
| parent | 8-13 | | an elastic band on the pelvis for the whole run; the timings |

The parts:

- **Decoder**: `model_decoder.onnx` of `nvidia/GEAR-SONIC`, the release
  decoder the PyTorch ROCm baseline uses (sha256 `c7241a12...`, [1, 994] in, [1, 29] out;
  0.70 ms p50 alone on core 14).
- **Robot**: gear_sonic's `g1_29dof_with_hand` MJCF and its 50 meshes from
  `NVlabs/GR00T-WholeBodyControl` 1e1ec4f (43 actuated joints, qpos of 50 as
  in the PyTorch ROCm baseline); the meshes are LFS objects, fetched from
  `media.githubusercontent.com`.
- **Controller**: gains, default pose, action scale and joint orders from
  `gear_sonic_deploy`'s `policy_parameters.hpp`. The observation follows
  `g1_deploy_onnx_ref.cpp`: the token, then 10 frames each of base angular
  velocity, joint positions relative to the default pose, joint velocities,
  last actions and gravity direction, oldest first, in IsaacLab order. The
  target is default + action x scale.
- **Scene and state**: a level pelvis camera over a grey backdrop and floor, as
  the PyTorch ROCm baseline describes its own. The VLA builds the dataset's 43-d state
  from the sim: the 29 body joints in IsaacLab order, then zeros.

Three loads, 45 s per run, each on a quiet GPU (no other `/dev/kfd` user,
then 15 s idle; `bench/gr00t_sonic_loop.sh`, 2026-11-05):

- `none`: the VLA alone on a recorded frame;
- `render`: it renders before each inference, without bus or wbc;
- `full`: all four processes.

Observation to action in ms, p50 (p99); the rendering and the state come
apart (4.8 ms p50 under the full load; the PyTorch ROCm baseline gives 3.8 ms for
rendering and observation building):

| configuration | rate | the PyTorch ROCm baseline | none | render | full | speedup, full |
|---------------|------|-------------:|-----:|-------:|-----:|--------------:|
| BF16, 4 steps | 2.5 Hz | 124 (163) | 65.8 (67.1) | 63.8 (64.8) | 64.4 (65.5) | 1.9x |
| BF16, 4 steps | 5 Hz | 123 (124) | 65.7 (67.3) | 63.9 (64.9) | 64.6 (65.6) | 1.9x |
| int8 DiT, 2 steps | 2.5 Hz | | 40.1 (41.4) | 38.0 (39.0) | 38.8 (39.9) | |
| int8 DiT, 2 steps | 5 Hz | | 40.1 (41.6) | 38.2 (39.1) | 39.1 (40.1) | |
| int8 DiT FFN only, 2 steps | 2.5 Hz | | 41.9 (42.9) | 40.0 (41.4) | 40.8 (41.7) | |
| int8 DiT FFN only, 2 steps | 5 Hz | 81 (118) | 41.9 (43.6) | 40.1 (43.2) | 40.9 (41.6) | 2.0x |

The PyTorch ROCm baseline's int8 row has the FFN-only scope, so its speedup is taken
against that row (against int8 for every DiT GEMM it would be 2.1x). One call
of the FFN-only `none` run at 5 Hz took 167 ms (the `render` run's slowest
74.5 ms) with no other `/dev/kfd` user seen; a rerun of that case (22:53)
gave 42.0 (43.4), slowest 43.9 ms. The other runs' slowest calls stay within
2 ms of their p99.

What the load does:

- **The render helps.** Rendering right before the inference takes about 2
  ms off it (engine p50 64.0 to 62.4 BF16, 38.4 to 36.6 int8 DiT), because it
  wakes the GPU first (section on paced calls above).
- **The CPU loops cost a little.** The bus and wbc processes add 0.5-0.8 ms
  over the render alone (engine 62.9 / 63.2 BF16, 37.4 / 37.6 int8 DiT): the
  CPU and GPU share package power and memory bandwidth.
- **Observation age.** The token index the wbc takes (p50) is 13 at 2.5 Hz and
  9 at 5 Hz for BF16, 13 and 7 for int8 DiT at 2 steps. The PyTorch ROCm baseline's are 16,
  11 and 10. Each is about (latency + half a period) / 20 ms. The max of 39
  the script prints comes from the warm-up chunk before the first measured
  one.

The loop's own timing runs without the PyTorch ROCm baseline's SCHED_FIFO, isolated cores
and PM QoS request (root here) on a generic kernel:

- **wbc**: no 20 ms tick missed. Decoder p50 0.88-0.95 ms, p99.9 1.60-2.25
  ms, max 4.1 ms; the PyTorch ROCm baseline's p99.9 is 1.80-2.42 ms.
- **bus**: the work per cycle matches the PyTorch ROCm baseline's: p50 120-129 µs, p99.9
  214-246 µs, max 362 µs, against 175 / 296 / 463 µs there. But wake-ups come
  up to 2.8 ms late (p99.9 1.3-1.4 ms), so 63-96 of ~45,000 cycles overran
  1 ms, where the PyTorch ROCm baseline has none.

The VLA's times do not depend on that. What is still not the PyTorch ROCm baseline's loop:

- **Motion**: the band holds the pelvis for the whole run, so the robot does
  not squat or walk as in the PyTorch ROCm baseline's runs; the decoder, the PD and the
  physics run every tick all the same (6-8 contacts, state finite).
- **Observation building and scene**: here they are rebuilt from public
  sources; the PyTorch ROCm baseline's own are not public.
- **Recorder**: the PyTorch ROCm baseline's orchestrator can record an mp4 with its own
  renderer; whether it ran during the timed runs is not said.

### Thirty minutes at 5 Hz

The PyTorch ROCm baseline's acceptance runs last 30 minutes. The same, with the full load
(`CONFIGS=bf16_4 LOADS=full RATES=5 RUN_SECONDS=1800 bench/gr00t_sonic_loop.sh`,
then `CONFIGS=i8ffn_2`; 2026-11-05 21:29 and 21:59, no other `/dev/kfd` user):

| | BF16, 4 steps | int8 DiT FFN, 2 steps | the PyTorch ROCm baseline, BF16, 4 steps |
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
the PyTorch ROCm baseline's p99 sits 54 ms above its p50. The bus overruns are this
machine's real-time setup (section above), 0.18% of the cycles in both runs.

### Against the PyTorch ROCm baseline

| configuration | the PyTorch ROCm baseline | vla-hip | speedup |
|---------------|-------------:|--------:|--------:|
| BF16, 4 steps, idle GPU p50 | 123 (287 before its optimization) | 61.4 engine / 62.4 observation to action | 2.0x (4.7x over 287) |
| BF16, 4 steps, closed loop at 2.5 Hz, p50 (p99) | 124 (163) | 64.4 (65.5) next to the rebuilt loop; 65.6 (66.7) alone | 1.9x |
| BF16, 4 steps, closed loop at 5 Hz, p50 (p99) | 123 (124) | 64.6 (65.6); 65.7 (66.9) alone | 1.9x |
| BF16, 4 steps, closed loop at 5 Hz for 30 minutes, p50 (p99) | 123 (177) | 64.7 (66.0) | 1.9x (p99 2.7x) |
| int8 DiT FFN, 2 steps, idle GPU p50 | 81 | 38.0 engine; 36.0 with int8 for every DiT GEMM | 2.1x (2.25x) |
| int8 DiT FFN, 2 steps, closed loop at 5 Hz, p50 (p99) | 81 (118) | 40.9 (41.6) next to the rebuilt loop; 39.1 (40.1) with int8 for every DiT GEMM | 2.0x (2.1x) |

What still differs:

- **int8 scheme**: the same FFN-only scope (`VLA_HIP_GR00T_I8_FFN`), but the PyTorch ROCm baseline's scale granularity and rounding are not public (section 6).
- **The loop**: rebuilt from public parts (previous section), not the PyTorch ROCm baseline's own, and without its real-time setup.

To put vla-hip in the demo's place, `python/vla_hip_gr00t_server.py` answers
Isaac-GR00T's policy-server protocol (the model card's `run_gr00t_server`
step) from the GGUF alone, its actions bit for bit those of
`bench/gr00t_sonic.py`; one 640x480 frame through it takes 63.9 ms p50
([python.md](python.md#isaac-gr00ts-policy-server-protocol)).
- **Timer**: the PyTorch ROCm baseline does not say where its VLA timer starts; its
  closed-loop rows give the rendering and observation building (3.8 ms)
  separately, so the observation-to-action column, which starts from the
  rendered frame, is the closer one.
- **Software**: ROCm 7.2.4 and a PREEMPT_RT 6.18 kernel there, ROCm 7.2.1 and
  a generic 7.0 kernel here; PyTorch BF16 with SDPA and the PyTorch ROCm baseline's fused
  kernels there, vla-hip's HIP graph here.

## 10. Open-loop accuracy

The PyTorch ROCm baseline's measure: predict 40 steps from a recorded frame and compare
the 40 x 64 motion-token values with the recorded ones, as MSE before
snapping and as the share that lands on the recorded value once snapped to
the 1/16 grid. `bench/gr00t_sonic.py openloop` takes 5 frames per episode
(evenly spaced, each with 40 frames ahead), 270 samples; one noise stream per
seed:

| | noise seed 0 | seed 1 |
|-|-------------:|-------:|
| vla-hip BF16, 4 steps | 0.00242, 71.4% | 0.00269, 70.9% |
| vla-hip int8 DiT, 4 steps | 0.00242, 71.3% | 0.00269, 70.9% |
| vla-hip int8 DiT, 2 steps | 0.00210, 70.3% | 0.00230, 70.0% |
| vla-hip int8 DiT FFN only, 4 steps | 0.00242, 71.4% | 0.00269, 70.9% |
| vla-hip int8 DiT FFN only, 2 steps | 0.00210, 70.3% | 0.00230, 70.0% |
| the PyTorch ROCm baseline, BF16, 4 steps (269 samples) | 0.0022-0.0027 over repeated runs, ~71% | |

Int8 weights do not move these measures at the digits shown; two flow steps
lower both the MSE and the grid share a little. The PyTorch ROCm baseline finds its
optional configuration "within run-to-run scatter".

The model card quotes 0.001-0.003. The PyTorch ROCm baseline's third measure, the
deviation of the decoded joint targets (0.030 rad), needs the SONIC decoder
and is not reproduced here.

## 11. Reproduce

```bash
export VLA_CPP=/home/amd/Repo/vla.cpp CKPT=/home/amd/HF-MODELS/gr00t-sonic DS=/home/amd/HF-MODELS/sonic-vla-ds
export GR00T_SONIC_GGUF=$CKPT/gr00t-sonic.gguf
PY=.cache/libero_jepa/.venv/bin/python

# 1. checkpoint, then sizes and sha256 against the Hugging Face tree API
R=wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2
for f in config.json embodiment_id.json processor_config.json statistics.json \
         model.safetensors.index.json experiment_cfg/dataset_statistics.json \
         model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors; do
    mkdir -p "$CKPT/$(dirname "$f")"
    curl -sSfL --retry 5 -C - "https://huggingface.co/$R/resolve/main/$f" -o "$CKPT/$f"
done
curl -sfL "https://huggingface.co/api/models/$R/tree/main" | python3 -c 'import json, sys
for e in json.load(sys.stdin):
    if e["path"].endswith(".safetensors"): print(e["lfs"]["oid"] + "  " + e["path"])' |
    (cd "$CKPT" && sha256sum -c -)     # on a short file: rerun the loop, curl -C - resumes

# 2. dataset (every file the tree API lists)
curl -sfL "https://huggingface.co/api/datasets/wsagi/SONIC-VLA-BonesSeed-V2/tree/main?recursive=1" |
    python3 -c 'import json, sys
for e in json.load(sys.stdin):
    if e["type"] == "file": print(e["path"])' |
    while read -r f; do
        mkdir -p "$DS/$(dirname "$f")"
        curl -sSfL --retry 5 "https://huggingface.co/datasets/wsagi/SONIC-VLA-BonesSeed-V2/resolve/main/$f" -o "$DS/$f"
    done

# 3. GGUF (BF16; sha256 a5337a3c... with vla.cpp 8b86c0c)
PYTHONPATH=$VLA_CPP/build-cpu/_deps/llama-src/gguf-py $PY \
    $VLA_CPP/scripts/convert_gr00t_n1_7_to_gguf.py --ckpt $CKPT --out $GR00T_SONIC_GGUF

# 4. inputs (already in tests/data/gr00t_sonic), vla.cpp references, gate
$PY bench/gr00t_sonic.py inputs
for d in tests/data/gr00t_sonic/*/; do
    VLA_GR00T_EMBODIMENT=unitree_g1_sonic ./vla-oracle --gguf $GR00T_SONIC_GGUF --inputs $d --out $d/ref.f32
done
tests/run_gate_gr00t.sh

# 5. latency: engine, then observation to action back to back and at 2.5 / 5 Hz
bench/ab.sh -s gr00t-sonic -w 900 ./vla-hip
$PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
taskset -c 0-7 $PY bench/gr00t_sonic.py timing --hz 0,5
# paced calls (section 9): phases, a GPU keepalive, one busy core per CCD
make HIP_ARCH=gfx1151 bench/gpu_keepalive
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --keepalive 2000
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase --keepalive 2000
taskset -c 1-7 $PY bench/gr00t_sonic.py timing --hz 5 --seconds 30 --busy-cores 0,8

# 6. open-loop accuracy
$PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop
```

The closed loop's parts and runs (section 9):

```bash
A=/home/amd/HF-MODELS/gear-sonic; mkdir -p $A/g1/meshes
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
uv venv --python 3.10 .cache/sonic/loopenv
VIRTUAL_ENV=.cache/sonic/loopenv uv pip install numpy opencv-python-headless mujoco onnxruntime \
    pyzmq pyopengl pyarrow av
PY=.cache/sonic/loopenv/bin/python bench/gr00t_sonic_loop.sh
```

The Isaac-GR00T sources behind section 7 come from a blobless clone; the
GitHub API answered 403 (unauthenticated rate limit):

```bash
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/Isaac-GR00T.git
git -C Isaac-GR00T show 3df8b38:gr00t/model/gr00t_n1d7/image_augmentations.py
```

## 12. Pitfalls met on the way

- curl stopped the third shard at a quarter and still returned 0: check
  every shard's size and sha256 against the tree API (section 3).
- No embodiment setting means the LIBERO projectors and no error:
  `VLA_GR00T_EMBODIMENT=unitree_g1_sonic` for vla-hip and vla-oracle
  (section 5).
- `letter_box_transform: false` does not mean no letterbox on Isaac-GR00T's
  albumentations path (section 7).
- The state is built by group in the processor's order, not by slicing the
  raw 43-d vector (section 7).
- The template's tokenizer is gated; the Qwen3-VL files give the same ids
  (section 7).
- The venv lacks `gguf`; vla.cpp's build tree has it (section 5).
- The GitHub API rate-limits unauthenticated reads; a blobless clone does not
  (section 11).
- A download command that ran twice put two curls on one output file; the
  decoder came out 86 KB longer and did not parse. Checking the sha256
  against the tree API caught it (section 11 downloads to a new name).
- Paced calls start on an idle GPU; a render or any other GPU work just
  before the inference hides it (section 9).
- gear_sonic's meshes are LFS objects; without git-lfs,
  `media.githubusercontent.com` serves them (section 11).

## 13. Files

| path | content |
|------|---------|
| `/home/amd/HF-MODELS/gr00t-sonic/` | the checkpoint, `expected_sha256.txt` (from the API), `sha256.txt`, `gr00t-sonic.gguf` |
| `/home/amd/HF-MODELS/sonic-vla-ds/` | the dataset: `data/`, `videos/`, `meta/` |
| `bench/gr00t_sonic.py` | preprocessing; `inputs`, `openloop`, `timing` (`--phase`, and the side loads `--keepalive`, `--busy-cores`) |
| `bench/gpu_keepalive.hip` | the `--keepalive` side load, a one-wave kernel every N µs (`make HIP_ARCH=gfx1151 bench/gpu_keepalive`) |
| `tests/data/gr00t_sonic/<prompt>/` | the 8 input sets and their vla.cpp `ref.f32` |
| `bench/ab.sh`, set `gr00t-sonic` | the engine cases (`GR00T_SONIC_GGUF`) |
| `tests/run_gate_gr00t.sh` | the 16 checks against vla.cpp |
| `src/gr00t.c` | `VLA_HIP_STEPS` for GR00T N1.7 and VLA-JEPA; `VLA_HIP_GR00T_I8_FFN`; a graph for each of the last 8 geometries |
| `python/vla_hip_gr00t_server.py`, `tests/test_gr00t_server.py` | Isaac-GR00T's policy-server protocol over vla-hip, and its check against `bench/gr00t_sonic.py` |
| `outputs/ab/sonic-20261105-183336.log` | the `bench/ab.sh` run (not in git) |
| `bench/gr00t_sonic_loop.py`, `bench/gr00t_sonic_loop.sh` | the rebuilt closed loop and its 12 runs |
| `/home/amd/HF-MODELS/gear-sonic/` | the SONIC decoder (`model_decoder.release.onnx`), its configs, `g1/` (MJCF and meshes) |
| `outputs/sonic/loop-20261105.log` | the closed-loop runs (not in git) |
| `outputs/sonic/paced-20261106.log` | the paced-call reruns with `--phase`, `--keepalive`, `--busy-cores` (not in git) |
| `outputs/sonic/loop-ffn-20261105.log`, `outputs/sonic/loop-30min-{bf16,i8ffn}-20261105.log` | the FFN-only and 30-minute closed-loop runs (not in git) |
