# LingBot-VLA-V2 (RoboTwin, 3 views, 256 px, 226 prefix rows, 50 actions, 10 steps): 356.6 ms measured, 217.7 ms floor

LingBot-VLA-V2 (`robbyant/lingbot-vla-v2-6b`, revision `11c703bf`; code
`Robbyant/lingbot-vla-v2`, Apache-2.0; arch `lingbot_vla_v2`) is a
Qwen3-VL-4B backbone with a 36-layer action expert that attends every LM
layer's K / V jointly with its own rows, the pi0 layout with a mixture of
experts. The prefix is three 256 px views (64 merged tokens each, between
vision start / end), the chat-templated prompt and 16 learned query rows. The
expert runs over 51 rows (the state, then 50 actions): adaRMS norms
conditioned on the flow time, attention with q / k / v biases and the LM's
interleaved M-RoPE, and a sigmoid-routed MoE (32 experts of width 512, top 4,
scale 4.0) plus a shared expert of width 704 in every layer. Ten Euler steps
from t = 1 in bf16 give a 50 x 55 chunk; the RoboTwin layout reads 14 joints
from it (two arms of 6 joints plus a gripper), normalised with
`bounds_99_woclip` quantiles. The engine is `src/lingbot_vla2.c`: XR0's
vision and LM math (`src/xr0.c`), the routed experts dense (one gate | up GEMM
over all 32, one down GEMM over the concatenated expert columns, routing
weight 0 for unselected experts), the adaRMS modulation and the time half of
the action-time MLP baked per step at load.

Neither vla.cpp nor Embodied.cpp has LingBot-VLA-V2 (Embodied.cpp covers
LingBot-VA, the world-action model, only). As for Xiaomi-Robotics-1 the
converter is ours, `tools/convert_lingbot_vla2_to_gguf.py` (our `lingbot_vla_v2.*`
keys and `vlm.*` / `expert.*` / `action.*` / `query.*` tensors; the vision
tower through llama.cpp's own mmproj converter), and the numeric reference is
the upstream PyTorch policy, `tools/lingbot_vla2_reference.py`: the RoboTwin
config, bf16 weights as the deployment server holds them, the server's own
`_prepare_model_input` and `FlowMatchingV2.sample_actions` with explicit
noise, on the CPU (eager attention; the fused MoE kernel replaced by a plain
sum over the selected experts). `lingbot-vla2.gguf` 11.68 GB plus
`lingbot-vla2-mmproj.gguf` 0.84 GB. The training-only depth / DINO alignment
heads and the teacher checkpoints are not converted.

## Gate

`tests/run_gate_lingbot_vla2.sh`, 8 input sets (`tests/data/lingbot_vla2_gate/set00`
to `set07`, written by `tests/gen_lingbot_vla2_gate.py` from the reference's
`gen-many`): three 256 px views (real photos, not RoboTwin frames), a RoboTwin
task prompt, a raw 14-joint state inside the q01..q99 bounds, fixed noise. All
14 joints of the decoded 50 x 14 chunk, grippers included, are compared by
value on every row: BF16 cosine >= 0.999 and max|delta| <= 0.3, the int8
expert (`VLA_HIP_EXPERT_I8=1`) cosine >= 0.998 and max|delta| <= 0.4; graph
and eager must agree bitwise on every set.

The bars are loose next to the other models' because the reference itself is
bf16 through ten Euler steps, each of which rounds t, dt and x_t to bf16. Two
floors were measured on the same sets with the reference: the policy with only
its action expert in fp32 (`rerun-f32`, `ref32.f32`), and the policy from
another initial noise (`noise-draw`, `refn1.f32`, seed 1000 + set):

| set | vla-hip BF16 cos / max / mean\|delta\| | vla-hip int8 | fp32 expert | noise draw |
|-----|-----:|-----:|-----:|-----:|
| set00 | 0.99996 / 0.032 / 0.0047 | 0.99994 / 0.044 / 0.0056 | 0.99845 / 0.223 / 0.0285 | 0.90066 / 1.65 / 0.254 |
| set01 | 0.99997 / 0.045 / 0.0042 | 0.99995 / 0.052 / 0.0054 | 0.99885 / 0.237 / 0.0260 | 0.89054 / 1.54 / 0.283 |
| set02 | 0.99995 / 0.034 / 0.0055 | 0.99995 / 0.048 / 0.0055 | 0.99903 / 0.176 / 0.0253 | 0.78415 / 2.04 / 0.385 |
| set03 | 0.99994 / 0.052 / 0.0055 | 0.99991 / 0.109 / 0.0061 | 0.99674 / 0.625 / 0.0384 | 0.89168 / 2.29 / 0.262 |
| set04 | 0.99993 / 0.080 / 0.0067 | 0.99990 / 0.088 / 0.0077 | 0.99445 / 0.711 / 0.0490 | 0.91484 / 1.63 / 0.237 |
| set05 | 0.99966 / 0.217 / 0.0208 | 0.99850 / 0.284 / 0.0468 | 0.99462 / 0.555 / 0.0783 | 0.41633 / 2.96 / 0.929 |
| set06 | 0.99953 / 0.178 / 0.0152 | 0.99951 / 0.182 / 0.0149 | 0.99622 / 0.311 / 0.0450 | 0.84564 / 2.11 / 0.315 |
| set07 | 0.99994 / 0.070 / 0.0051 | 0.99992 / 0.057 / 0.0062 | 0.99893 / 0.148 / 0.0248 | 0.89595 / 1.73 / 0.251 |

vla-hip in BF16 lands 3 to 10 times closer to the bf16 reference than the
reference's own fp32 expert does, and 30 to 60 times closer than a noise draw
(mean|delta|); int8 adds little except on set05, the set where a noise draw
moves the chunk most. On 2026-12-05 the gate passed in all 16 runs with graph
equal to eager.

`tests/bitwise.sh` runs the 8 sets in BF16 and int8 (16 outputs); against the
build before LingBot-VLA-V2 (`2082a03`), the 84 earlier outputs stayed bitwise
(XR0 skipped on both sides: its GGUF was not on the machine).

## Against the PyTorch reference

Gate set `set00`, 3 views, 12 prompt tokens (226 prefix rows), 50 actions, 10
steps. No other engine runs LingBot-VLA-V2 here, so the CPU column is the
upstream policy itself in bf16, the deployment precision: `sample_actions`
only (the server's preprocessing excluded), 16 threads, median of 3 after a
warmup, 2026-12-05 (`tools/lingbot_vla2_reference.py time`). There is no
ROCm column. vla-hip's numbers are p50s of 30 HIP-graph replays from
`bench/ab.sh -s lingbot_vla2` (median of 3 runs, 15 s idle), session
`outputs/ab/lingbot_vla2_ff05eb5.log` (`v0.4.0-rc1-3-gff05eb5`).

| engine | latency | vs vla-hip BF16 |
|--------|--------:|----------------:|
| PyTorch CPU bf16 | 2964.9 ms | 8.3x |
| vla-hip BF16 | 356.60 ms (p95 358.50) | 1.0x |
| vla-hip int8 expert | 305.49 ms (p95 309.71) | 1.17x |

vla-hip's eager phase split, events at the boundaries:

| phase | BF16 | int8 expert |
|-------|-----:|------------:|
| vision | 21.86 | 22.02 |
| LM (prefix) | 64.35 | 64.71 |
| expert (denoise) | 261.82 | 207.78 |

int8 is the expert's attention, routed and shared expert GEMMs; the router,
the action projections and the LM stay BF16. Recorded in `docs/perf/history.csv`.

## Roofline

`bench/roofline/roofline.py` on the GGUF (`--views 3`: 226 prefix rows):
floor 217.66 ms, vision 11.77, prefix 38.30, denoise 167.59; measured 21.86,
64.35 and 261.82 ms, 61% of the floor end to end. The denoise is the routed
experts: every step streams the 32 experts' 2.7 GB over its 36 layers (87.5 +
41.4 ms of the 167.6 ms floor, the gate | up and down GEMMs at 51 rows). Running
only the selected experts would not shrink that: 51 rows times top 4 is 204
picks over 32 experts, so nearly every expert is read each layer anyway, and
the dense GEMMs are memory-bound, not compute-bound. The int8 expert halves the
bytes (denoise 261.8 -> 207.8 ms); the rest of the gap is GEMM efficiency at
51 rows, about 64% of the DRAM ceiling.

## RoboTwin closed loop

Two checkpoints, and they are not interchangeable:

- `robbyant/lingbot-vla-v2-6b` (the foundation model; `model.safetensors.index.json`
  sha256 `5a753ec3...`): the gate, the ledger's numbers above, and the converted
  `lingbot-vla2.gguf` in `/home/amd/HF-MODELS/lingbot-vla2/`.
- `robbyant/lingbot-vla-v2-6b-robotwin`, `checkpoints/global_step_50000/hf_ckpt`
  (index `661b9d29...`): the post-trained checkpoint upstream deploys for RoboTwin.
  Converted with the same `tools/convert_lingbot_vla2_to_gguf.py` into
  `/home/amd/HF-MODELS/lingbot-vla2-robotwin/` (`lingbot-vla2.gguf` 11.68 GB,
  `lingbot-vla2-mmproj.gguf` 0.84 GB).

The origin and sha256 of every GGUF the project uses, and the converter
command for each, are in [gguf-provenance.md](gguf-provenance.md).

Closed loop: `python/lingbot_robotwin.py` (`ROBOTWIN_DIR` set; the GGUF from
`LINGBOT_VLA2_GGUF`). Each step sends the head, left-wrist and right-wrist
cameras, the 14-joint `joint_action` vector and the task text, as upstream's
`experiment/robotwin` client does; the 50 x 14 chunk is executed in order with
`take_action(qpos)` before the next inference.

Setup: RoboTwin at `13c3c47` with `tools/robotwin_curobo_stub.patch`, its
assets (`TianxingChen/RoboTwin2.0`: background_texture, embodiments, objects;
about 30 GB with the zips), and a Python 3.10 environment from RoboTwin's
`script/requirements.txt` without curobo and pytorch3d (sapien 3.0.0b1,
mplib 0.2.1, torch 2.4.1 CPU, transformers 4.57.1 for the tokenizer).

| checkpoint | task | seeds | success | steps (limit 400) | median predict per 50-step chunk |
|------------|------|------:|--------:|------------------:|---------------------------------:|
| post-trained, raw frames | `beat_block_hammer` | 0-9 | 10/10 | 105 to 117 | 344 to 347 ms |
| post-trained, OIDN 2.5.1 on HIP (`--denoise hip`) | `beat_block_hammer` | 0-9 | 10/10 | 106 to 115 | 344 to 354 ms |
| foundation, raw frames | `beat_block_hammer` | 0 | 0/1 | 400 | 344 ms |

The clean config (`demo_clean`, no domain randomisation), BF16, one predict per
chunk, 3 views of 256 px, the HIP graph on. Success is RoboTwin's own
`check_success`: the hammer's functional point within 2 cm of the block's
target point and the two in contact. Seed 0 was run twice with the same
result. Both checkpoints run the same loop; the foundation run is one episode.

Video: `python/lingbot_robotwin.py --seeds 0 --video` writes one mp4 per episode
(head | left wrist | right wrist, every simulator step, 10 fps, H.264). Without
`--denoise` the frames are the raw 32 spp renders and look grainy (the
caveats say why). With `--denoise hip` they are clean.

Denoising: sapien 3.0.0b1 cannot denoise on this machine, and a newer OIDN
cannot be swapped in. Its `libsvulkan2.so` calls `oidnNewCUDADevice` itself and
hands OIDN Vulkan memory through a statically linked CUDA runtime, so the
bundled OIDN 2.0.1 (CPU and CUDA devices only) fails with
`cudaErrorInsufficientDriver`. OIDN 2.5.1's Linux release has a HIP device and
finds the Radeon 8060S (gfx1151); `python/oidn_denoise.py` drives it through
the C API and `--denoise hip` (or `cpu`) applies it to each camera frame after
the render, before the policy and the video see it (about 2 ms per 240 x 320
frame on HIP, 10 ms on the CPU, the same output on a synthetic check). It runs on
the colour image alone; the renderer's own call also gives OIDN albedo and
normal buffers, so the result is close to upstream's input, not equal to it.

```bash
curl -L -O https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.x86_64.linux.tar.gz
tar xzf oidn-2.5.1.x86_64.linux.tar.gz
O=$PWD/oidn-2.5.1.x86_64.linux
ROBOTWIN_DIR=... OIDN_DIR=$O LD_LIBRARY_PATH=$O/lib:/opt/rocm/lib \
    python python/lingbot_robotwin.py --seeds 0 --video --denoise hip
```

The renderer still logs its own `CUDA Error` lines; they are the failed
built-in denoiser, not this one.

The prompt is the ChatML user turn of the task text. Its tokens equal the
upstream tokenizer's on the 8 gate sets (9 to 18 tokens each, no padding).
The engine normalises the raw joints itself. The noise is numpy's standard
normal, which upstream draws on the GPU, so rollouts share its distribution,
not its samples.

What this is not, and where it differs from upstream:

- Frames are not the renderer's own denoised output. RoboTwin's ray tracer
  uses the OIDN denoiser through CUDA; here that fails and the raw frames are
  noisy at 32 samples per pixel. The policy succeeds 10 of 10 on those raw
  frames and 10 of 10 on frames denoised after the render with OIDN 2.5.1 on
  HIP (colour only). Neither is upstream's exact input, and the difference to
  it is not measured.
- Motion planning is off. Curobo is CUDA-only, so `robot.reset()` gets a stub
  planner (the patch). The scripted expert needs curobo planning and cannot run,
  so the instruction's placeholders come from the scene (the arm follows the
  block's side, as the expert does) instead of the expert's episode info. Only
  `beat_block_hammer` is wired; the others need the expert's info.
- Ten episodes of one task on one config is a smoke-level closed loop, not a
  benchmark. It is not compared with upstream's published RoboTwin success rates.

## Not done

- RoboTwin beyond the above: the other 49 tasks, the randomised config, the
  100 episodes per task of upstream's evaluation, and the comparison with its
  published numbers. The curobo planner (and so the scripted expert) needs CUDA.
- The gate's views are real photos at 256 px, not RoboTwin frames; the noise
  floor above is on the same inputs.
- The reference is bf16, the deployment precision; an f32 policy run (25 GB
  of weights) does not fit next to the CPU engine here.
