# LingBot-VA (world-action model): reference and plan

LingBot-VA (robbyant/lingbot-va, checkpoint `lingbot-va-posttrain-libero-long`)
is the first WAM here: a Wan2.2-5B video diffusion transformer that denoises
the next video latents and the action chunk with the same weights, over a KV
cache of the episode so far. Per AGENTS.md it is a second graph family and
shares no kernels with the VLA models; the engine is planned as `src/lingbot.c`
with `kernels/wam_*.hip`.

Status (2026-11-23): weights and reference in place, GPU engine not started.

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

1. Engine: load the transformer GGUF, block forward for both modes (WMMA bf16
   GEMMs, fp16 flash attention over the cache, adaLN and RMSNorm kernels),
   the cache with upstream's slot order and eviction, the two flow-matching
   schedulers (shift 5 and 0.05), CFG; text and VAE latents first taken from
   the reference's requests.
2. Gate `tests/run_gate_lingbot.sh`: replay the recorded requests (several
   tasks and noise draws), action cosine / max|delta| and the video latents
   against the reference, BF16 and int8 (W8A16 on the block GEMMs), graph ==
   eager bitwise.
3. UMT5 and the VAE encoder on the GPU, gated on their own outputs.
4. LIBERO-10 closed loop (the only suite with a checkpoint; published 98.5 +/-
   0.5).

Estimated cost on gfx1151: a video forward is about 2.2 TFLOP (256 rows over
the blocks' 4.9 B parameters; the text's cross-attention K / V are fixed per
prompt), roughly 70-80 ms on the WMMA path; an action forward reads
the 10.2 GB of weights for 32 rows, about 50 ms at the bandwidth the other
engines reach. That is roughly 1.6 s + 2.5 s = 4 s per chunk in BF16 (int8
halves the action half), against 43 s for the CPU reference. A LIBERO-10
episode is up to 800 steps (50 chunks), so the full 500-episode suite is on
the order of a day of GPU time per run.
