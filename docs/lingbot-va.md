# LingBot-VA (world-action model): reference and plan

LingBot-VA (robbyant/lingbot-va, checkpoint `lingbot-va-posttrain-libero-long`)
is the first WAM here: a Wan2.2-5B video diffusion transformer that denoises
the next video latents and the action chunk with the same weights, over a KV
cache of the episode so far. Per AGENTS.md it is a second graph family and
shares no kernels with the VLA models; the engine is planned as `src/lingbot.c`
with `kernels/wam_*.hip`.

Status (2026-11-25): weights and reference in place. The transformer runs on
the GPU (`src/lingbot.c`, `kernels/wam.hip`, WMMA GEMMs and attention; 4.7 s per
chunk on the first chunk, rising to 5.8 s once the KV cache is full), and so does the
VAE encoder (`src/lingbot_vae.c`, gated on all eight tasks; see Plan) and the UMT5-XXL text
encoder (`src/lingbot_t5.c`, see Text encoder). The LIBERO closed loop
runs in process (`python/lingbot_libero.py`) on LIBERO-10 with two seeds; results
below are the ones measured
so far.

## Text encoder

`src/lingbot_t5.c` (kernels `wam_t5_*` in `kernels/wam.hip`, the GEMMs are the
transformer's `wam_gemm`) is google/umt5-xxl's encoder as the checkpoint's
`text_encoder`: 24 blocks, width 4096, 64 heads of 64, a gated gelu_new FFN of
10240, a relative position bias per block (32 buckets, distance 128, bidirectional),
T5 RMS norms, no 1/sqrt(d) in the attention. It follows transformers' bf16 model, a
rounding after every tensor it materialises (including each op of gelu_new). The
tokenizer stays on the host (`python/lingbot_t5.py`: diffusers' `prompt_clean`, the
checkpoint's T5 tokenizer with its end token, at most 512 tokens). Sequences run
unpadded: the reference pads to 512 and masks the padding, which leaves the real
rows as they are, then zeroes the rows past the tokens, which the copy-out does.

The 9.3 GB of weights are not kept resident. Each layer is copied from the mmapped
GGUF into one 386 MB device buffer, so the engine's memory (the transformer's 10 GB)
is untouched and a call is one pass over the file: with the file in the page cache
(11.4 GB) a call takes about 0.5 s whatever the number of prompts (up to four go in
one call, `LB_T5_NSEQ`, as the prompt and the empty CFG prompt do), 8 s cold. The
encoder runs once per prompt, so `python/lingbot_libero.py --text gpu` encodes a task's
prompt when the task starts.

Gate (`tests/run_gate_lingbot_t5.sh`, in `make test`): against transformers' bf16
embeddings of the ten LIBERO-10 prompts and `""` (`outputs/lingbot/t5`, same tokens),
whole-prompt cosine 0.9897 to 0.99994 (Embodied.cpp's CPU UMT5 is at 0.99938 on task 0's
prompt, this encoder 0.99943; 0.99987 and 0.99994 for `""`). A few tokens fall to a per-token cosine of 0.78 to 0.96:
bf16 UMT5 has tokens whose hidden state is one huge channel, their output rows are small, and
every other channel's rounding shows; two bf16 implementations differ there, and the
actions are what matters. So the gate reruns the eight recorded sessions with the GPU's
embeddings in place of the reference's and scores them as `run_gate_lingbot.sh` does
(worst of three predicts, fraction of a noise draw's move, bar 0.333):

| Text | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | |
|------|----|----|----|----|----|----|----|----|--|
| reference's (bf16 transformers) | 0.172 | 0.274 | 0.172 | 0.222 | 0.093 | 0.295 | 0.178 | 0.259 | PASS |
| GPU UMT5 | 0.216 | 0.267 | 0.310 | 0.263 | 0.075 | 0.281 | 0.143 | 0.286 | PASS |

Closed-loop smoke (`python/lingbot_libero.py --text gpu`, task 7, whose prompt has the lowest
embedding cosine, 0.9897): both episodes succeed (271 and 267 steps), predict 5.3 s.

Not bitwise to transformers (the GEMM accumulation and the softmax sum are in another
order), so there is no bitwise claim; the engine's own outputs do not depend on this
module.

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
2. Gate (done: `tests/run_gate_lingbot.sh`, BF16 and the FFN-int8 path): action
   distance against the reference as a fraction of a noise draw's, video latents
   alongside. Still to do: the noise-floor check on recorded requests
   (`bench/noise_floor.py`).
3. VAE encoder on the GPU (done, `src/lingbot_vae.c`). `tests/gate_lingbot_vae.py`
   scores it against the f32 upstream encoder (`python/lingbot_reference.py
   vae_f32`): cosine >= 0.9999 and the GPU's distance to the bf16 reference at
   most the bf16 reference's own distance to f32. All eight tasks (32 requests,
   a yardstick per session from `vae_f32`, about 10 s each on the CPU) pass:
   worst cosine 0.9999768, worst ratio 0.859, worst max |delta| 0.0508 (task 2;
   one bf16 ulp at |x| in [4, 8) is 0.03125). Cost: a first frame about
   28 ms, a 16-frame cache update about 340 ms.
3b. UMT5-XXL on the GPU (done, `src/lingbot_t5.c`; see Text encoder).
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

With the engine of `bad11d1` (compacted KV, one batch element for actions, fused attention)
the same episode, alone on the GPU: 297 steps, 19 chunks, success, the actions bitwise those
of the recorded trace of the earlier engine (`--trace-dir`), 116 s wall, predict 5.4 s mean
(4.7 s on chunk 0 to 5.8 s when the cache is full), cache update 0.59 s. The engines give
the same actions on every input tried, so the LIBERO-10 counts below, measured with the
earlier one, stand.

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
| `VLA_I8_MASK=f0` (cross q o + FFN) | 0.187 | 0.284 | 0.249 | 0.154 | 0.076 | 0.358 | 0.148 | 0.259 | FAIL (t5) |
| `f8` (+ ow) | 0.192 | 0.281 | 0.206 | 0.238 | 0.077 | 0.286 | 0.232 | 0.261 | PASS |
| `fc` (+ vw) | 0.202 | 0.282 | 0.192 | 0.176 | 0.097 | 0.290 | 0.160 | 0.266 | PASS |

The per-row scale let one outlier set the step of a whole row, so the 128-group
scale replaced it. Even so, quantizing the attention GEMMs as well fails one session,
so only the FFN pair is int8 by default. The score moves by 0.05 or more between masks in
no order (`f0` fails t5 at 0.358 while its superset `f8` passes at 0.286), so a pass with a
margin this thin is weak evidence; `f8` and `fc` pass, and the extra weights buy little
(predict 5.33 s with `c0`, 5.25 s `f8`, 5.22 s `fc` on the same bench), so the default stays.

Speed: see Latency below; with the cache full the FFN pair int8 takes 0.45 s off a
5.79 s predict (7.8%), 11.19 s to 10.86 s (3%) before the KV gather was removed. The
action GEMMs read every weight once per step, so they sit at the memory-bandwidth floor
(profile below) and the FFN pair, 61% of those weights, is the share int8 halves:
0.45 s of the 0.6 s that would give. An earlier version of this paragraph blamed the
dequantize; the 4% was the small share of the predict the action GEMMs were then.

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

### LIBERO-10, int8 FFN (`VLA_HIP_EXPERT_I8=1`), two seeds

The same protocol and noise seeds with the FFN pair in int8 (the engine after the
KV-cache and fused-attention work, so the loop is faster than the BF16 runs above, which
were measured on the earlier engine; the BF16 numerics are bitwise those of that engine,
see Bitwise coverage):

| Run | seed 0 | seed 1 | both | per task (seed 0 / seed 1) | mean predict |
|-----|-------:|-------:|-----:|----------------------------|-------------:|
| BF16 | 196/200 | 193/200 | 389/400 (97.25%) | 20 20 19 19 20 19 20 20 19 20 / 20 19 20 19 19 19 20 20 17 20 | 8.3 s (earlier engine) |
| int8 FFN | 192/200 | 190/200 | 382/400 (95.5%) | 20 20 20 20 20 19 16 20 19 18 / 20 20 19 19 19 19 19 18 19 18 | 4.9 s / 5.1 s |

All 18 int8 failures are runs that hit the 800-step cap; none crashed. int8 is 7 episodes
(1.75 points) under BF16 over 400 episodes each; the standard error of that difference
is about 1.3 points, so it is not separated from noise (two noise seeds of the same
engine differ by 3 episodes in BF16 and 2 in int8). The gate does not show int8 farther from
the reference than BF16 (0.095-0.281 of a noise draw's move against 0.093-0.295), so the
closed loop is the only place a cost could show, and 400 episodes cannot tell. Task 6 has the most failures in seed 0 (16/20); in seed 1 it
has 19. The speed gain is 0.45 s of 5.8 s per predict, which a 1.75-point cost of
success does not obviously pay for: int8 stays opt-in. Per-episode wall time 100-130 s.
Results: `outputs/lingbot/libero_10_int8_seed0/` and `libero_10_int8_seed1/` (the second was
interrupted at episode 122 (the process died with the IDE server restart) and resumed from its `results.jsonl`, which the runner does by
design; its summary.json timings cover the resumed part).

Other suites: the released checkpoint is `lingbot-va-posttrain-libero-long`
(LIBERO-LONG, which is LIBERO-10), and no checkpoint is published for spatial,
object or goal. As for XR1, LIBERO is run on LIBERO-10 only; the other three are
not applicable to this checkpoint.

Predict time is not constant over an episode. Timed on the idle GPU with random
inputs, 20 consecutive chunks, before the KV gather was removed (see Latency): predict
5.1 s on chunk 0, rising to 11.1 s by chunk 13 and flat after that (now 4.7 s rising to
5.8 s); cache update 0.2 s rising to 0.36 s. The attention over
the KV cache grows until the window is full. The 5.6 s per chunk in the earlier
commit message was an average over the first chunks, not a per-chunk figure. Idle
gaps between predicts make no difference (a 3 s gap per chunk gives the same curve).
The closed loop's 8.3 s mean is this curve averaged over an episode.

## Latency

`bench/ab.sh -s lingbot` (`lingbot_2v`, `lingbot_2v_i8`; docs/perf/history.csv):
one `lingbot-hip --bench 10` process runs 15 chunks to fill the KV cache, then 10 timed
chunks, each a predict (21 video steps with CFG on 256 rows, 51 action steps) and a cache
update on its own output, so no VAE and no environment. Task 0's request inputs, 15 s
idle before each run, median of 3 runs, predict p50 in ms with the cache full:

| Build | BF16 | int8 FFN pair | p95 BF16 |
|-------|------|---------------|----------|
| `acf0737` (gather every step) | 11189.7 | 10864.4 | 11195.5 |
| `f7eb76c` (compacted KV, one batch element for actions) | 6652.0 | 6215.2 | 6654.9 |
| `bad11d1` (fused attention) | 5790.5 | 5341.4 | 5795.7 |
| speedup over `acf0737` | 1.93x | 2.03x | |

The first chunk takes 4.7 s (empty cache); a cache update is 0.31 s with the cache full.
The reference on CPU (upstream PyTorch, 16 threads) is 41 to 45 s per predict, so the
BF16 predict is 7.1x to 7.8x faster and int8 7.7x to 8.4x. vla.cpp has no LingBot-VA, so
AGENTS.md's rows against vla.cpp's CPU engine and ROCm backend do not exist for this
model; the same holds for the LIBERO closed loop against it.

What changed between the builds, outputs bitwise unchanged (`tests/bitwise.sh`: the 96 LingBot
outputs of the 8 recorded sessions, BF16 and int8, equal those of `acf0737`'s engine; the 48 gate outputs, and
the FNV sum of 25 chunks of `--bench` with the cache full and evicting, BF16 and int8):

- Every forward gathered all valid cache rows (K, and V transposed) into one buffer:
  1.6 GB of traffic per step at a full cache, 20% of the time in `k_gather_vt` alone. The
  valid list is the same for all steps of a denoise loop, so each block keeps its compacted
  K / V (`kc`, `vc`, 1.6 GB of device memory in all) and a step only writes its own rows at
  their ranks (`wam_scatter_vt`); a changed list (4 times per chunk) rebuilds them.
  11.19 s to 7.23 s.
- An action denoise step computes the conditional prompt's batch element only: guidance is
  1, so the empty prompt's output is unused and its slots are freed. The padding step and
  the cache updates still run both. 7.23 s to 6.65 s.
- Attention in one kernel (`k_attn_fused`, `wam_attention_fused`): the S tile (16 queries x
  one 512-key block), the row softmax, P and P V of the block and the combine across blocks
  run in one workgroup of 16 waves, so S and P never go through memory and both batch
  elements share a launch. It reproduces the three kernels' arithmetic: the same WMMA
  chains, the softmax's f32 sums in the order of 256 virtual threads and the halving
  tree, the same four key slices in P V, the same combine. `tests/test_wam_attn` compares
  it with `wam_attention` bit for bit on 13 shapes (N 16 to 512, L 1 to 2160) and is in
  `make test`. 6.65 s to 5.78 s. Held to 192 VGPRs (8 waves per SIMD, so two workgroups
  per CU) with K loaded one tile at a time: 1.42 to 1.18 ms for N = 128, L = 2160, two
  batch elements.

Where the 5.78 s goes (`rocprofv3 --kernel-trace`, 16 chunks; shares of the profiled run):
action GEMMs (`k_wam_gemm_stream`, 51 steps x 8.6 GB of weights) 38%: 2.0 s per chunk is
430 GB at about 215 GB/s, the bandwidth floor, so only fewer bytes (int8) help; video and
cache-update GEMMs (`k_wam_gemm`, 256 rows and the cache updates' 1024) 34%, 25 to 28
TFLOP/s per shape against the measured 48.8 (`tests/bench_wam_gemm`; the other tile
shapes tried, 128x64, 64x128, 256x64, 256x128, are slower); `k_attn_fused` 18%, 0.95 s per
chunk, mostly the video steps (about 0.6 ms per batch element at N = 128, L = 2160; the
floor is 0.1 ms of K and V reads); the rest (norms, rope, residuals, the 4 cache rebuilds
per chunk) under 10%. The remaining levers are the attention kernel's latency (one
workgroup walks the five 512-key blocks in turn; two fit per CU), the 256-row GEMM, and
fewer weight bytes in the action GEMMs.

`bench/roofline/roofline.py` has `build_lingbot_va` (`python3 bench/roofline/roofline.py
lingbot_va_transformer_bf16.gguf --e2e-ms 5790`): floor 3.53 s (action GEMMs 1.9 s at
the 235 GB/s read bandwidth, video GEMMs 1.0 s, attention 0.4 s, cache update 0.25 s), so
the BF16 predict is at 61% of its roofline (53% before the fused attention). Against
their floors the action GEMMs are at about 100%, the video GEMMs at about 65% and the
attention at about 40%.

Not done: vla-hip rows in the README tables (no vla.cpp columns to fill), a
phase split (the engine has no
vision / prefix / denoise phases), and the noise-floor check on recorded requests (the
changes since the gate were all bitwise, so it would repeat the gate's).
