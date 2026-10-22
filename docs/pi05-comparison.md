# pi0.5 latency: vla-hip vs FlashRT vs NVIDIA

Measured 2026-10-22 on Strix Halo gfx1151 (Ryzen AI Max+ 395, Radeon 8060S,
ROCm 7.2) with the commit that added this page. FlashRT gfx1151 numbers are
local measurements from the FlashRT project; NVIDIA numbers are FlashRT's
published results and were not remeasured here.

## Summary

On the shape NVIDIA publishes (2×224 cameras, 10 denoise steps, 10 actions)
with FlashRT's 144-token prompt, vla-hip runs pi0.5 in **155 ms BF16** (P95
156 ms) and **145 ms with int8 expert weights**. That is 1.7× faster than
FlashRT's HIP path on the same machine (265 ms) and 3.8× slower than FlashRT
FP8 on Jetson AGX Thor (40.7 ms).

The gap to NVIDIA sits in vision and prefix, which are compute-bound: they
run 3.6–4.7× slower than Thor FP8. gfx1151 has no FP8 WMMA and its IU8 WMMA
runs at the BF16 rate, so lower precision cannot close that part. The denoise
phase streams weights and is at parity once they are 1 byte: 25.8 ms with
int8 expert weights here vs 24.5 ms for Thor FP8's decoder.

Under 100 ms at 10 denoise steps is out of reach on this GPU. At the matched
shape the BF16 roofline floor alone is ~100 ms, and the int8 floor (~87 ms)
would need ~90% of roofline in every phase; vla-hip runs at ~65% today.

## Protocol

| | vla-hip | FlashRT gfx1151 | NVIDIA (FlashRT published) |
|-|---------|-----------------|----------------------------|
| Checkpoint | `pi05-libero.gguf` (vrfai) | `lerobot/pi05_libero_finetuned_quantiles_v044` | LIBERO; Orin uses `pi05_droid` |
| Cameras | 2 × 224×224 | 2 × 224×224 | 2 cameras |
| Denoise steps | 10 (GGUF `pi05.num_steps`) | 10 | 10 |
| Actions | 10 (`VLA_HIP_CHUNK=10`) or 50 (GGUF default); 7 real of 32 padded dims | 10×7 or 50×7 | 10×7 |
| Prompt tokens | 144 (fixture token ids tiled to FlashRT's length) or 50 (fixture) | 144 (`pick up the red block` + state) | Thor: real LIBERO observations; 5090: fixed text, no state token |
| Precision | BF16; opt-in int8 expert weights | BF16 | FP8 / NVFP4 |
| Graph | none (pi05 runs eagerly) | no full-model graph | steady-state CUDA Graph replay |
| Runs | first call + 3 warmups + 50 timed | 3 warmups + 50 timed | Thor 200 + 1000; 5090 30 + 200 |
| Timer | host wall clock around `vla_hip_predict`: input upload, compute, action download | host wall clock around `model.predict()`: preprocessing, transfer, compute, decoding, download | steady-state call |
| Statistic | P50 / P95, linear interpolation | P50 / P95, numpy | P50 (P95 where published) |

Latency depends on the prompt's token count, not its content: the prefix
covers 2 × 256 image tokens plus the prompt, so 144 tokens means 656 prefix
rows vs 562 with the 50-token fixture.

## Same shape: 10 denoise steps × 10 actions

| Hardware | Runtime | Precision | Graph | Prompt | P50 ms | P95 ms | vs vla-hip BF16 (144) |
|----------|---------|-----------|-------|--------|-------:|-------:|-----------------------|
| **gfx1151** | **vla-hip** | **BF16** | no | 144 tok | **155.07** | 156.17 | 1.0× |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 144 tok | 144.71 | 145.52 | 1.07× faster |
| gfx1151 | vla-hip | BF16 | no | 50 tok | 139.48 | 140.78 | shorter prompt |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 50 tok | 129.95 | 131.23 | shorter prompt |
| gfx1151 | FlashRT | BF16 | no | 144 tok | 264.93 | 267.45 | 1.71× slower |
| Jetson AGX Orin | FlashRT (`pi05_droid`) | BF16 / INT8 W8A8 | — | — | 193 / 124 | — | 1.24× slower / 1.25× faster |
| Jetson AGX Thor | FlashRT | FP8 | yes | real LIBERO | 40.71 | — | 3.8× faster |
| Jetson AGX Thor | FlashRT | NVFP4 + FA4 | yes | real LIBERO | 20.33 | — | 7.6× faster |
| RTX 5090 | FlashRT | FP8 | yes | fixed text | 13.10 | 13.18 | 11.8× faster |
| RTX 5090 | FlashRT | NVFP4 | yes | fixed text | 8.75 | 8.78 | 17.7× faster |

## 50-action horizon (the GGUF default)

| Runtime | Prompt | P50 ms | P95 ms |
|---------|--------|-------:|-------:|
| vla-hip BF16 | 144 tok | 164.38 | 165.34 |
| vla-hip BF16 | 50 tok | 147.40 | 152.39 |
| FlashRT BF16 | 144 tok | 317.62 | 319.25 |

At the matched prompt vla-hip is 1.93× faster here. Going from 50 to 10
actions saves vla-hip 9.3 ms (6%) and FlashRT 52.7 ms (17%). The FlashRT page
notes that 50 actions fall outside its native small-M (M ≤ 48) GEMM and
decoder GQA (Q ≤ 16) kernels and fall back to hipBLASLt / SDPA; vla-hip's
packed expert GEMM covers up to 192 rows natively.

## Where the time goes vs Thor FP8

| Phase | Thor FlashRT FP8 | vla-hip BF16 | vla-hip int8 expert | vla-hip BF16 / Thor |
|-------|-----------------:|-------------:|--------------------:|--------------------:|
| Vision (SigLIP, 27 layers) | 6.3 | 22.9 | 23.1 | 3.6× |
| Prefix (Gemma-2B, 18 layers) | 19.8 | 92.2 | 92.2 | 4.7× |
| Denoise (18 layers × 10 steps) | 24.5 | 37.6 | 25.8 | 1.5× (int8: 1.05×) |
| End to end | 44 (current 40.71) | 155.1 | 144.7 | 3.5–3.8× |

vla-hip: `--phase` events at the vision / prefix / denoise boundaries, 144-token
prompt, 10 × 10, mean of 20 runs. Thor: FlashRT `docs/optimization-details.md`
§2.1, from an earlier 44 ms run whose prompt length is not stated.

- **Vision and prefix are compute-bound.** Their ratio tracks matrix
  throughput: FP8 on Thor vs BF16 here. The prefix GEMMs run at 28–35 TFLOP/s,
  60–75% of the ~46 TFLOP/s that BF16 WMMA sustains on random data at the
  ~117 W package power cap. Int8 activations would not help: IU8 WMMA runs at
  the BF16 rate on gfx1151.
- **Denoise is weight-streaming.** Thor reads 1-byte FP8 weights at 273 GB/s;
  gfx1151 reads ~235 GB/s, so int8 weights land at parity and BF16 weights
  (2 bytes) at 1.5×.

## Graph capture

vla-hip's pi05 path has no HIP graph yet; FlashRT's gfx1151 numbers have none
either, and the NVIDIA numbers replay CUDA Graphs. On gfx1151 a graph node
costs ~1.75 µs vs ~1.94 µs per stream launch (`bench/roofline/hw_probe.hip`),
so capturing the ~2,300 kernels of one inference would save at most ~0.5 ms.
The ~4 ms launch floor shrinks only with fusion.

## Can 10 denoise steps go under 100 ms?

All rows eager, 50 timed runs, 10 actions:

| Denoise steps | Prompt | Expert weights | P50 ms | P95 ms | Roofline floor ms |
|--------------:|--------|----------------|-------:|-------:|------------------:|
| 10 | 144 tok | BF16 | 155.1 | 156.2 | ~98–102 |
| 10 | 144 tok | int8 | 144.7 | 145.5 | ~85–89 |
| 10 | 50 tok | BF16 | 139.5 | 140.8 | ~90–94 |
| 10 | 50 tok | int8 | 130.0 | 131.2 | ~77–81 |
| 5 | 144 tok | BF16 | 137.2 | 138.2 | ~82–86 |
| 5 | 144 tok | int8 | 132.0 | 133.5 | ~75–79 |
| 5 | 50 tok | BF16 | 122.0 | 124.4 | ~74–77 |
| 5 | 50 tok | int8 | 114.8 | 120.0 | ~67–71 |

Floors add the per-op roofline of `bench/roofline/roofline.py` (WMMA at 48.8
TFLOP/s nominal or ~46 sustained, DRAM 235 GB/s) and the launch floor: vision
~10 ms, prefix 47–49 ms at 50 tokens or 54–58 ms at 144, denoise ~30 ms BF16 /
~17 ms int8 per 10 steps, launches ~4 ms per 10 steps.

At 10 steps the BF16 floor at the matched prompt is already ~100 ms, so no
BF16 kernel set gets under it. Int8 would need 85–89 ms of floor to run at
~90% of roofline in every phase; the prefix runs at ~60% because of the power
cap and the LDS / VALU work that shares the SIMD with WMMA.

Levers, measured at 10 actions unless marked:

| Lever | Δ P50 | Kind |
|-------|------:|------|
| Prompt 144 → 50 tokens | −15.6 ms | input |
| Int8 expert weights | −10.4 ms | quantization, opt-in; LIBERO success not yet evaluated |
| 10 → 5 denoise steps | −17.9 ms | model behaviour |
| All three together | 155.1 → 114.8 ms | |
| Frame cache, every 2nd call reuses the prefix ([pi05.md](pi05.md#frame-cache-prefix-reuse)) | 93.9 ms mean per call (full 151, reused 36.5) | stale observation on the reused calls |
| Kernel work: prefix GEMM, prefix attention (~4× its WMMA bound), fusion | −5 to −10 ms (estimate) | mostly bitwise |
| HIP graph capture | ≤ −0.5 ms (estimate) | none |

Stacking all of them gives ~105–110 ms at 5 steps. The frame cache brings the
mean per call under 100 ms (93.9 ms), but every other chunk then acts on the
previous observation; the latency of a fresh observation stays at 151 ms.
Getting a fresh observation under 100 ms needs changes outside the kernels:

- fewer or smaller image tokens, since vision and prefix scale with the
  2 × 256 image tokens;
- overlapping inference with action execution: with action chunks, latency
  only has to stay below the executed part of the chunk (executing 10 actions
  at 50 Hz takes 200 ms). FlashRT's asynchronous runners do this and drive
  vla-hip through `python/vla_hip.py` ([python.md](python.md)). With
  10-action chunks at 20 Hz, no control step waited for the model after the
  first chunk and no action had to be repeated. Temporal fusion keeps up to
  ~30 Hz with 10-action chunks, VLASh to 50 Hz;
- hardware with FP8 or a higher BF16 rate.

## Other published pi0.5 numbers (shapes differ)

| Hardware | DRAM | Runtime / precision | Latency | Notes |
|----------|------|---------------------|---------|-------|
| Jetson AGX Orin 64 GB | 204 GB/s | TensorRT FP16 → ZETIC | 215 → 77 ms | [ZETIC](https://zetic.ai/demos/pi-orin/) |
| Jetson AGX Thor | 273 GB/s | openpi JAX, unoptimized | 714 ms | FlashRT comparison |
| Jetson AGX Thor | 273 GB/s | PyTorch BF16 / TensorRT FP8 / FP8 + NVFP4 | 132 / 54 / 49 ms | [Jetson AI Lab](https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/) |
| RTX 4090 | 1008 GB/s | openpi default, **5** denoise steps | 76 ms | [Yotta Labs](https://www.yottalabs.ai/post/vla-inference-gpu-benchmarks) |
| RTX 4090 | 1008 GB/s | LeRobot PyTorch / torch.compile | ~200 / ~40 ms | FlashRT comparison |
| RTX 5060 Ti / L40 | 448 / 864 GB/s | FlashRT FP8 | 41.4 / 26.6 ms | FlashRT community table |
| RTX 5090 | 1792 GB/s | Triton VLA | 26.6 ms | arXiv 2510.26742 |
| H100 / B300 | HBM | openpi JAX | 44.2 / 35.9 ms | Yotta Labs |
| AMD Instinct MI350X | HBM | FlashRT FP8 | 16.4 ms | FlashRT |

At equal BF16 precision and similar DRAM bandwidth, gfx1151 sits between
Orin (FlashRT 193 ms) and Thor (PyTorch 132 ms).

## Reproduce

```bash
make HIP_ARCH=gfx1151 -j$(nproc)
G=/home/amd/HF-MODELS/pi05/pi05-libero.gguf
# 144-token prompt: tile the fixture token ids to FlashRT's prompt length
D=$(mktemp -d)
cp tests/data/pi05_2v/{image0.rgb,image1.rgb,state.f32,noise.f32} "$D"/
python3 -c "import numpy as n; n.resize(n.fromfile('tests/data/pi05_2v/tokens.i32', n.int32), 144).astype(n.int32).tofile('$D/tokens.i32')"
VLA_HIP_CHUNK=10 ./vla-hip --gguf $G --inputs "$D" --bench 50          # P50 / P95
VLA_HIP_CHUNK=10 ./vla-hip --gguf $G --inputs "$D" --bench 20 --phase  # per-phase ms
# VLA_HIP_EXPERT_I8=1: int8 expert weights; VLA_HIP_STEPS=5: 5 denoise steps;
# --inputs tests/data/pi05_2v: the 50-token fixture
```

P50 moves by about ±2 ms between sessions. Min sits 10–12 ms below P50: the
GPU holds ~2.44 GHz until package power reaches ~117 W, then settles near
2.25 GHz.

Sources: FlashRT gfx1151 JSON in FlashRT `results/gfx1151_pi05_20261022/`
(`pi05_libero_native_h10.json`, `pi05_libero_native_h50.json`, commit
`baaf5398`). NVIDIA: FlashRT `README.md`, `docs/thor/pi05.md`,
`docs/pi05_prefix_nvfp4.md`, `examples/blackwell/README.md`,
`docs/deployment_orin.md`, `docs/optimization-details.md`.
