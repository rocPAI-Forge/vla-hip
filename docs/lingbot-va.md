# LingBot-VA (world-action model): reference and plan

LingBot-VA (robbyant/lingbot-va, checkpoint `lingbot-va-posttrain-libero-long`)
is the first WAM here: a Wan2.2-5B video diffusion transformer that denoises
the next video latents and the action chunk with the same weights, over a KV
cache of the episode so far. Per AGENTS.md it is a second graph family and
shares no kernels with the VLA models; the engine is planned as `src/lingbot.c`
with `kernels/wam_*.hip`.

Status (2026-11-25): weights and reference in place. The transformer runs on
the GPU (`src/lingbot.c`, `kernels/wam.hip`, WMMA GEMMs and attention; 5 s per
chunk on the first chunks, rising to 11 s as the KV cache fills), and so does the
VAE encoder (`src/lingbot_vae.c`, gated on task 0; see Plan). The LIBERO closed loop
runs in process (`python/lingbot_libero.py`) on LIBERO-10 with two seeds; results
below are the ones measured
so far.

## Weights

Embodied.cpp's converter (`scripts/convert_lingbot_va_to_gguf.py`) writes
three GGUFs (`general.architecture = lingbot_va`), all raw bf16 in the source
shapes except the VAE:

| File | Size | Content |
|------|------|---------|
| `lingbot_va_transformer_bf16.gguf` | 10.18 GB | 841 tensors `wvm.*`, the transformer |
| `lingbot_va_text_encoder_bf16.gguf` | 11.36 GB | UMT5-XXL encoder, 242 tensors `text.*` |
| `lingbot_va_vae_encoder_f32.gguf` | 0.60 GB | Wan2.2 VAE encoder, f32 |

The VAE the reference uses is the upstream diffusers folder (`vae/`,
`AutoencoderKLWan`), since the reference runs the upstream code unchanged.

## Model

- Transformer: 30 blocks, dim 3072 (24 heads x 128), FFN 14336 (gelu-tanh).
  Each block: LayerNorm (eps 1e-6, no affine) with the adaLN shift / scale,
  self-attention with q / k RMSNorm over all 3072 dims, cross-attention to the
  text after an affine LayerNorm (no gate), FFN. 3D RoPE on interleaved pairs:
  44 dims for frame, 42 for height, 42 for width, theta 10000.
- Inputs: video latents [48, 4, 8, 16] per chunk (two 128 px cameras side by
  side, VAE stride 16, patch 1x2x2: 128 tokens); actions [30, 4, 4] (16
  tokens, 7 used, quantile-normalised); text 512 UMT5 tokens (zero-padded),
  projected per mode. Timestep: sinusoid 256, MLP, projection to 6 x 3072;
  the action mode has its own embedders and output head (30 channels).
- KV cache: a window of 30 chunks (15 video + 15 action), 2160 slots per CFG
  branch; 1.6 GB in bf16 for both branches.

## Per chunk (LIBERO config `va_libero_cfg`)

| Step | Rows per forward | Forwards |
|------|------------------|----------|
| Video denoise, CFG 5 (cond + uncond) | 2 x 128 | 21 (20 steps + the cache write) |
| Action denoise, guidance 1 (both branches still run) | 2 x 16 | 51 (50 steps + the cache write) |
| Cache update with the executed frames and actions | 2 x 128 + 2 x 16 | 2 |

The VAE encodes the first frame once per episode and the 16 frames each cache
update sees (streaming, causal feature cache); UMT5 runs once per prompt.

## Reference

`python/lingbot_reference.py` runs the checkpoint's own PyTorch code on the
CPU: `WanTransformer3DModel` with its KV cache and `VA_Server._reset`,
`_infer` and `_compute_kv_cache` from upstream `wan_va`, unchanged, in bf16
(the precision `_configure_model` casts the model to). The transformer's
state dict is read from the GGUF through the converter's name map, so the
reference and a GPU engine score on the same bytes; the VAE comes from the
upstream folder. The only replacements are modules the CPU path never calls
(flash-attn, FSDP2 sharding, the diffusers pipeline import that supplies
`prompt_clean`) and the two `torch.randn` draws of `_infer`, which take
recorded noise.

- `t5` (Embodied.cpp's venv, which has transformers 4.57 with torch 2.9):
  UMT5 embeddings of the ten LIBERO-10 prompts and of `""` (the CFG
  negative) the way `_get_t5_prompt_embeds` makes them. Against Embodied.cpp's
  CPU UMT5 on task 0's prompt the cosine is 0.99938 (14 tokens) and 0.99987
  for `""`.
- `session` (the LIBERO venv, diffusers 0.35 on `PYTHONPATH`): a rollout the
  way upstream `evaluation/libero/client.py` drives the server (128 px, 5
  settling steps, predict, 16 actions executed with the first chunk skipping
  frame 0, cache update with every frame seen). Every request goes to
  `OUT/req_NNN.npz` with its inputs (frames, VAE latent, noise, state) and
  answers (actions, denoised video latents), for a GPU engine to replay.

Embodied.cpp's own engine cannot be the reference on this machine: its CPU
build has no VAE encoder (CUDA-only) and refuses the official-order runtime
KV self-attention without its CUDA kernels.

On LIBERO-10 (16 CPU threads, Ryzen AI Max+ 395) a predict takes 41-45 s
(21 video steps at about 1 s, 51 action steps at 0.45 s) and a cache update
2 s. The actions are well formed (gripper -1, arm deltas within the quantile
range). Recorded for the gate so far: tasks 0-7, episode 0, three chunks
each (six requests: three predicts, three cache updates), noise seed = task,
in `outputs/lingbot/ref_libero10_t<task>`:

```bash
PYTHONPATH=.cache/lingbot-pydeps MUJOCO_GL=egl .cache/libero/.venv/bin/python \
    python/lingbot_reference.py session --task 3 --noise-seed 3 --chunks 3 \
    --t5 outputs/lingbot/t5 --out outputs/lingbot/ref_libero10_t3
```

## Plan

1. Engine (done for BF16): the transformer GGUF, both modes' blocks on WMMA
   bf16 GEMMs and attention, the KV cache with upstream's slot order, the two
   flow-matching schedulers, CFG. `lingbot_predict` and `lingbot_cache_update`
   are gated against the recorded requests (`tests/run_gate_lingbot.sh`).
2. Gate: action cosine / max|delta| and video latents against the reference,
   graph == eager bitwise. Still to do: the int8 path (W8A16 on the block GEMMs)
   and the noise-floor check on recorded requests.
3. VAE encoder on the GPU (done, `src/lingbot_vae.c`). `tests/gate_lingbot_vae.py`
   scores it against the f32 upstream encoder (`python/lingbot_reference.py
   vae_f32`): cosine >= 0.9999 and the GPU's distance to the bf16 reference at
   most the bf16 reference's own distance to f32. Task 0 (four requests) passes:
   worst cosine 0.9999857, worst ratio 0.667, max |delta| 0.03125 (one bf16 ulp
   at |x| in [4, 8)). Tasks 1-7 are not scored yet. Cost: a first frame about
   28 ms, a 16-frame cache update about 340 ms. UMT5 is still run once per
   prompt by the reference's text embeddings (the GPU UMT5 is not started).
4. LIBERO-10 closed loop (`python/lingbot_libero.py`, one seed first). Suite
   protocol per AGENTS.md is 200 episodes per suite (20 per task x 10 tasks);
   the published LingBot-VA number on LIBERO-10 is 98.5 +/- 0.5.

The env is seeded. LIBERO's reset draws from the global numpy RNG and the draws
reach the physics: two fresh envs given the same actions split at frame 70 unless
`np.random` is seeded before creating the env. Without the pin, task 0 episode 0
ran 286, 287, 293 and 346 env steps across runs (the transformer and the VAE are
bitwise deterministic on the same inputs; the trajectories diverged at chunk 5).
`python/lingbot_libero.py` pins the env to 42 per episode (vla.cpp's
`eval/run_libero.sh` env seed), so the noise seeds vary only the model's noise.
With the pin, two runs of task 0 episode 0 give bitwise identical actions (19
chunks, 297 steps, success).

Measured on gfx1151: the closed loop, task 0 episode 0 (seed 0), two processes
at once: 314 s wall, predict 15.3 s mean and cache update 1.1 s, which is about
2x the single-process figure because the GPU is shared. The single-process predict
was 8.4 to 8.9 s (includes the first-frame VAE). The gap to the engine's first
chunks is the KV-cache growth described under LIBERO-10 above, not the loop.

### int8 (W8A16, opt-in: `VLA_HIP_EXPERT_I8=1`)

The FFN pair (`ffn_up`, `ffn_down`) of every block runs int8 at M <= 32 (the action
rows, through `wam_gemm_i8_ld`). Weights are quantized at load: per output row and
128-wide k group, `S = max|W| / 127`, `Q = clamp(rint(W / S))`; the GEMM dequantizes
in registers to `bf16(Q * S)`, so the WMMA and the f32 accumulation are those of the
bf16 kernel (the kernel is bitwise equal to it on the dequantized weights, checked
with random inputs). Activations stay bf16. The bf16 weights stay for the video rows.
Not shared with VLA: the int8 kernels are in `kernels/wam.hip`.

Gate (`tests/run_gate_lingbot.sh`, worst of three predicts per session, bar 0.333
times the noise draw's move, PASS if under it):

| Int8 on | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | |
|---------|----|----|----|----|----|----|----|----|--|
| none (bf16) | 0.172 | 0.274 | 0.172 | 0.222 | 0.093 | 0.295 | 0.178 | 0.259 | PASS |
| all 8 block GEMMs, per row scale | 0.237 | 0.285 | 0.341 | 0.186 | 0.072 | 0.248 | 0.165 | 0.257 | FAIL (t2) |
| all 8, per 128-group scale | 0.236 | 0.280 | 0.246 | 0.192 | 0.085 | 0.390 | 0.184 | 0.260 | FAIL (t5) |
| FFN pair (default) | 0.193 | 0.281 | 0.271 | 0.197 | 0.095 | 0.239 | 0.149 | 0.259 | PASS |

The per-row scale let one outlier set the step of a whole row, so the 128-group
scale replaced it. Even so, quantizing the attention GEMMs as well fails one session,
so only the FFN pair is int8.

Speed (20 chunks on the idle GPU, random inputs; the timing script is not kept in the repo):
predict 11.2 s late in the episode with bf16, 10.9 s with the FFN pair int8, mean
8.8 s and 8.5 s. About 4%: the action GEMMs are not limited by weight bandwidth at
this shape, and the in-register dequantize costs about what the halved bytes save.
A bigger gain would need the stream kernel itself reworked, not the number format.

`VLA_I8_MASK` (hex, bit i = weight i of `qw kw vw ow cqw cow uw dw`, default `c0`)
selects the int8 weights for experiments.

### LIBERO-10, one seed (BF16)

`python/lingbot_libero.py --suite libero_10 --n-episodes 20 --noise-seed 0`
(200 episodes, env seed 42, 800 env timesteps, GPU transformer and VAE):
**196/200 (98.0%)**. Per task: 20, 20, 19, 19, 20, 19, 20, 20, 19, 20. The four
failures all reached the 800-step cap (50 chunks); none crashed. Successful
episodes take 170 to 599 steps (median 256). Mean predict 8.27 s per chunk
(includes the first-frame VAE), cache update 0.60 s, 9.2 h of episode wall
time. Published LingBot-VA on LIBERO-10 is 98.5 +/- 0.5. One seed of 200
episodes cannot separate the two (the binomial standard error alone is about
1%), and this is not yet the AGENTS.md comparison: vla.cpp's CPU engine through
the same loop and the noise floor are still to do. Results and summary are in
`outputs/lingbot/libero_10_seed0/` (`results.jsonl`, `summary.json`).

Seed 1 is the second draw of the same protocol (`outputs/lingbot/libero_10_seed1/`):
**193/200 (96.5%)**. Per task: 20, 19, 20, 19, 19, 19, 20, 20, 17, 20. Mean predict
8.33 s, 9.6 h of episode wall time. One MuJoCo instability warning in the log, no
crash. Both seeds together: **389/400 (97.25%)**, about 1.25 points under the
published 98.5. With 400 episodes the standard error is about 0.8 points, so the
gap is suggestive, not conclusive.

Other suites: the released checkpoint is `lingbot-va-posttrain-libero-long`
(LIBERO-LONG, which is LIBERO-10), and no checkpoint is published for spatial,
object or goal. As for XR1, LIBERO is run on LIBERO-10 only; the other three are
not applicable to this checkpoint.

Predict time is not constant over an episode. Timed on the idle GPU with random
inputs, 20 consecutive chunks: predict 5.1 s on chunk 0, rising to 11.1 s by chunk
13 and flat after that; cache update 0.2 s rising to 0.36 s. The attention over
the KV cache grows until the window is full. The 5.6 s per chunk in the earlier
commit message was an average over the first chunks, not a per-chunk figure. Idle
gaps between predicts make no difference (a 3 s gap per chunk gives the same curve).
The closed loop's 8.3 s mean is this curve averaged over an episode.

Per AGENTS.md's latency rules, the ledger row (vla-hip vs vla.cpp CPU and ROCm
on the same inputs, the phase split, and the int8 path) is not yet written.
