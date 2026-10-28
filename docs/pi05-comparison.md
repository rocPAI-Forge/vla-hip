# pi0.5 latency: vla-hip vs FlashRT, NVIDIA and VLA-HWBench

Measured on Strix Halo gfx1151 (Ryzen AI Max+ 395, Radeon 8060S, ROCm 7.2):
the 50- and 144-token rows on 2026-10-22 with the commit that added this page,
the 13-token rows the same evening by the FlashRT session on `9da2a93` (no C
code has changed since), the VLA-HWBench shapes on 2026-10-28 on `821a2fc`.
FlashRT gfx1151 numbers are local measurements from the FlashRT project;
NVIDIA numbers are FlashRT's published results, and VLA-HWBench numbers are
the paper's. Neither was remeasured here.

## Summary

FlashRT's published NVIDIA numbers use a 13-token prompt (the task text only)
with 2×224 cameras, 10 denoise steps and 10 actions. At that shape vla-hip
runs pi0.5 in **131 ms BF16** (P95 138 ms) and **125 ms with int8 expert
weights**. FlashRT's HIP path on the same machine takes 219 ms (1.7× slower);
FlashRT FP8 on Jetson AGX Thor takes 40.7 ms (3.2× faster than vla-hip).

The gap to NVIDIA sits in vision and prefix, which are compute-bound: they
run 3.5–3.7× slower than Thor FP8. gfx1151 has no FP8 WMMA and its IU8 WMMA
runs at the BF16 rate, so lower precision cannot close that part. The denoise
phase streams weights and is at parity once they are 1 byte: 25.8 ms with
int8 expert weights here vs 24.5 ms for Thor FP8's decoder.

Under 100 ms at 10 denoise steps is out of reach with kernel work. At the
13-token prompt the BF16 roofline floor is ~84 ms, so 100 ms would need ~84% of
roofline in every phase; vla-hip runs at ~64% today. At 144 tokens the floor
alone is ~100 ms.

VLA-HWBench ran LeRobot's PyTorch pi0.5 on a Ryzen AI Max+ PRO 395, the same
gfx1151 chip. Its fastest configuration there (torch.compile, 10 actions, the
prompt padded to 200 tokens) takes 347 ms. vla-hip runs the same work in
165 ms BF16 and 154 ms with int8 expert weights, 2.1× and 2.3× faster; see
[VLA-HWBench](#vla-hwbench-lerobot-pytorch-on-the-same-chip).

## Which prompt length

Latency depends on the prompt's token count, not its content: the prefix
covers 2 × 256 image tokens plus the prompt. Three prompt lengths appear below.

| Prompt | Tokens | Prefix rows | Used by |
|--------|-------:|------------:|---------|
| BOS + task text + newline | 13 | 525 | FlashRT's Thor / RTX numbers. Their OpenPI `pi05_libero` checkpoint does not put the state in the prompt. |
| `Task: …, State: <8 bins>;\nAction: ` | ~51 | ~563 | vla-hip's GGUF as vla.cpp's LIBERO client and `python/vla_hip.py` tokenize it; the test fixture has 50 |
| the same template, state padded to 32 dims before binning | 144 | 656 | FlashRT's local LeRobot checkpoint (`lerobot/pi05_libero_finetuned_quantiles_v044`) |
| LeRobot's prompt padded to its maximum length | 200 | 712 | VLA-HWBench's LeRobot runs; the paper puts a fifth of the 712 prefix rows down to padding |

vla-hip's GGUF is `vrfai/pi05-libero-gguf`, converted from
`lerobot/pi05_libero_base`. Its model card puts the state in the prompt, so
for this GGUF the 13-token shape is for timing only; without the state its
actions are meaningless. The 13-token rows compare equal work with Thor, and
the 144-token rows compare equal work with FlashRT's gfx1151 measurement.

## Protocol

| | vla-hip | FlashRT gfx1151 | NVIDIA (FlashRT published) |
|-|---------|-----------------|----------------------------|
| Checkpoint | `pi05-libero.gguf` (vrfai, from `lerobot/pi05_libero_base`) | `lerobot/pi05_libero_finetuned_quantiles_v044` | OpenPI `pi05_libero`; Orin uses `pi05_droid` |
| Cameras | 2 × 224×224 | 2 × 224×224 | 2 cameras |
| Denoise steps | 10 (GGUF `pi05.num_steps`) | 10 | 10 |
| Actions | 10 (`VLA_HIP_CHUNK=10`) or 50 (GGUF default); 7 real of 32 padded dims | 10×7 or 50×7 | 10×7 |
| Prompt tokens | 13 (Thor's ids), 50 (fixture) or 144 (fixture ids tiled) | 13 or 144 | Thor: 13 (`examples/thor/pi05.py`, no state); 5090: task text, no state |
| Precision | BF16; opt-in int8 expert weights | BF16 | FP8 / NVFP4 |
| Graph | none (pi05 runs eagerly) | no full-model graph | steady-state CUDA Graph replay |
| Runs | first call + 3 warmups + 50 timed | 3 warmups + 50 (13 tok: 30) timed | Thor 200 + 1000; 5090 30 + 200 |
| Timer | host wall clock around `vla_hip_predict`: input upload, compute, action download | host wall clock around `model.predict()`: preprocessing, transfer, compute, decoding, download | steady-state call |
| Statistic | P50 / P95, linear interpolation | P50 / P95, numpy | P50 (P95 where published) |

## Same shape: 10 denoise steps × 10 actions

| Hardware | Runtime | Precision | Graph | Prompt | P50 ms | P95 ms | vs vla-hip BF16, same prompt |
|----------|---------|-----------|-------|--------|-------:|-------:|------------------------------|
| **gfx1151** | **vla-hip** | **BF16** | no | 13 tok | **131.32** | 137.59 | 1.0× |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 13 tok | 125.29 | 128.11 | 1.05× faster |
| gfx1151 | FlashRT | BF16 | no | 13 tok | 218.76 | 220.78 | 1.67× slower |
| Jetson AGX Thor | FlashRT | FP8 | yes | 13 tok | 40.71 | — | 3.2× faster |
| Jetson AGX Thor | FlashRT | NVFP4 + FA4 | yes | 13 tok | 20.33 | — | 6.5× faster |
| RTX 5090 | FlashRT | FP8 | yes | task text | 13.10 | 13.18 | 10× faster |
| RTX 5090 | FlashRT | NVFP4 | yes | task text | 8.75 | 8.78 | 15× faster |
| gfx1151 | vla-hip | BF16 | no | 50 tok | 139.48 | 140.78 | |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 50 tok | 129.95 | 131.23 | |
| gfx1151 | vla-hip | BF16 | no | 144 tok | 155.07 | 156.17 | 1.0× |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 144 tok | 144.71 | 145.52 | 1.07× faster |
| gfx1151 | FlashRT | BF16 | no | 144 tok | 264.93 | 267.45 | 1.71× slower |
| Jetson AGX Orin | FlashRT (`pi05_droid`) | BF16 / INT8 W8A8 | — | — | 193 / 124 | — | different checkpoint |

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

## VLA-HWBench: LeRobot PyTorch on the same chip

[VLA-HWBench](https://arxiv.org/html/2610.34717v2) (NUS and 0G Labs) times
18 VLA models stage by stage on a Jetson AGX Thor and on a Ryzen AI Max+ PRO
395 (40 CUs, the same gfx1151 chip; ROCm 7.2, PyTorch 2.14). Every
configuration sees one LIBERO-10 observation: two 256×256 images, the state and
the instruction. The timer runs from the host observation to the host action
chunk, over 20 warmups and up to 100 timed calls, and the paper reports the
median. pi0.5 runs on LeRobot 0.6.1, which pads the prompt to 200 tokens. On the
AMD platform only torch.compile is available; the paper runs FlashRT and
TensorRT on Thor only.

Same work, 10 denoise steps, ms:

| Shape | Paper AMD eager | Paper AMD torch.compile | vla-hip BF16 | vla-hip int8 expert | vla-hip vs torch.compile |
|-------|----------------:|------------------------:|-------------:|--------------------:|-------------------------:|
| 10 actions, 2 image slots, 200-token prompt (712 prefix rows; the paper's "FlashRT workload") | 631 | 347 | 165 | 154 | 2.1× / 2.3× |
| 50 actions, 3 image slots, 200-token prompt (968 rows; LeRobot's LIBERO setup) | 781 | 442 | 229 | 218 | 1.9× / 2.0× |

On Thor the first row goes from 318 ms eager to 128 ms compiled, then 72.8 ms on
FlashRT FP16, 47.9 ms on FP8 and 44.4 ms on NVFP4. The second row is 405 ms
eager and 159 ms compiled. vla-hip at its own 50-token prompt (562 rows, no
padding) takes 134–140 ms BF16 at 10 actions, ~3× Thor's 44.4 ms at FlashRT's
574 rows.

Stages of the first row (paper Table 15; vla-hip `--phase` means):

| Stage | Paper AMD torch.compile | vla-hip BF16 | vla-hip int8 expert | Thor FlashRT NVFP4 | Time / bound: paper AMD, vla-hip BF16, Thor |
|-------|------------------------:|-------------:|--------------------:|-------------------:|---------------------------------------------|
| Vision | 123.6 (FP32) | 22.8 | 23.3 | 5.66 (FP8) | 8.4×, 3.1×, 3.7× |
| Prefix | 115.9 | 100.5 | 100.3 | 15.20 (574 rows) | 2.4×, 2.1×, 3.7× |
| Denoise, per step | 8.09 | 3.83 | 2.69 | 1.92 (FP8) | 3.3×, 1.5×, 1.6× |
| End to end | 347 | 165 | 154 | 44.4 | |

The bound is max(F/P, W/B), with the paper's F and W (vision 439.7 GFLOP;
prefix 2896.8 GFLOP and 3964 MB; one denoise step 636 MB of BF16 weights) and
its peaks (59.4 TFLOP/s BF16, derived from the CU count and clock, and
256 GB/s). Against the measured ~46 TFLOP/s and ~235 GB/s, vla-hip's ratios
are lower.

- **Vision, 5.4×.** LeRobot runs the SigLIP tower in FP32, which has no WMMA
  on RDNA 3.5; vla-hip runs it on BF16 WMMA.
- **Prefix, 1.15×.** Both are compute-bound, at 42% (PyTorch) and 49%
  (vla-hip) of the 59.4 TFLOP/s peak, and the prefix is 61% of vla-hip's call
  here. vla-hip's prefix GEMMs run at 63–79% of the ~46 TFLOP/s that WMMA
  sustains at the package power cap, which is where the rest of the gap to the
  59.4 TFLOP/s peak goes. Dropping LeRobot's padding (50 tokens, 562 rows)
  brings vla-hip's prefix to 72–73 ms.
- **Denoise, 2.1× (int8: 3.1×).** Each step reads its weights once. vla-hip
  BF16 runs at 1.5× the weight-read bound, close to FlashRT on Thor (1.6×).
- **Actions.** The paper finds that torch.compile flips a pi0.5 gripper
  command on the AMD platform (max|Δ| 2.0 vs eager, worst cosine 0.967), and
  FlashRT NVFP4 on Thor has a worst cosine of 0.934 vs its FP16 output. vla-hip's
  gate against the vla.cpp CPU reference, with the same noise, is at worst
  cosine 0.99994 and max|Δ| 1.75e-2 over 8 inputs in both modes.

vla-hip rows: p50 of 50 consecutive calls, with no other process on
`/dev/kfd` before or after each row; the slower of two runs with the
one-buffer prefix tiles (`821a2fc` gave 167 / 156 and 235 / 220 ms, prefix
103.3 ms). A 30-call run gives a p50 up to ~8 ms
lower: more of its calls finish before package power reaches the ~117 W cap.
The 200-token prompt is 200
real ids (the fixture tiled) instead of padding plus a mask, which costs the
same compute. The third image slot is a copy of the first view. vla-hip's
timer leaves out CPU preprocessing and postprocessing, which the paper measured
at 0.8 ms on the AMD platform.

## Where the time goes vs Thor FP8

| Phase | Thor FlashRT FP8 | vla-hip BF16, 13 tok | vla-hip BF16, 144 tok | vla-hip int8 expert, 144 tok | vla-hip BF16 / Thor (13 tok) |
|-------|-----------------:|---------------------:|----------------------:|-----------------------------:|-----------------------------:|
| Vision (SigLIP, 27 layers) | 6.3 | 22.3 | 22.9 | 23.1 | 3.5× |
| Prefix (Gemma-2B, 18 layers) | 19.8 | 73.1 | 92.2 | 92.2 | 3.7× |
| Denoise (18 layers × 10 steps) | 24.5 | 36.4 | 37.6 | 25.8 | 1.5× (int8: 1.05×) |
| End to end | 44 (current 40.71) | 131.3 | 155.1 | 144.7 | 3.2× |

vla-hip: `--phase` events at the vision / prefix / denoise boundaries, 10 ×
10, mean of 20 runs. Thor: FlashRT `docs/optimization-details.md` §2.1, from an
earlier 44 ms run whose encoder sequence is 522 (a 10-token prompt).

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

All rows eager, 10 actions:

| Denoise steps | Prompt | Expert weights | P50 ms | P95 ms | Roofline floor ms |
|--------------:|--------|----------------|-------:|-------:|------------------:|
| 10 | 13 tok | BF16 | 131.3 | 137.6 | ~84 |
| 10 | 13 tok | int8 | 125.3 | 128.1 | ~71 |
| 10 | 50 tok | BF16 | 139.5 | 140.8 | ~90–94 |
| 10 | 50 tok | int8 | 130.0 | 131.2 | ~77–81 |
| 10 | 144 tok | BF16 | 155.1 | 156.2 | ~98–102 |
| 10 | 144 tok | int8 | 144.7 | 145.5 | ~85–89 |
| 5 | 50 tok | BF16 | 122.0 | 124.4 | ~74–77 |
| 5 | 50 tok | int8 | 114.8 | 120.0 | ~67–71 |
| 5 | 144 tok | BF16 | 137.2 | 138.2 | ~82–86 |
| 5 | 144 tok | int8 | 132.0 | 133.5 | ~75–79 |

Floors add the per-op roofline (WMMA at 48.8 TFLOP/s nominal or ~46
sustained, DRAM 235 GB/s) and the launch floor. Vision is ~10 ms. The prefix
is 43 ms at 13 tokens, 47–49 ms at 50 and 54–58 ms at 144. Denoise is ~27–30
ms BF16 or ~14–17 ms int8 per 10 steps, and launches ~4 ms per 10 steps. The
13-token floors come from the FlashRT session's roofline (80.0 ms BF16, 66.7 ms
with int8 expert weights) plus the launch floor.

At 144 tokens no BF16 kernel set gets under 100 ms: the floor is already ~100
ms. At 13 tokens it is ~84 ms, so 100 ms would need ~84% of roofline in every
phase. vla-hip reaches ~64% (BF16) and ~56% (int8) today. The prefix runs at
~60% because of the power cap and the LDS / VALU work that shares the SIMD
with WMMA.

Levers, measured at 10 actions unless marked:

| Lever | Δ P50 | Kind |
|-------|------:|------|
| Prompt 144 → 50 tokens | −15.6 ms | input |
| Prompt 50 → 13 tokens (timing only for this GGUF) | −8.2 ms | input |
| Int8 expert weights | −6 to −10 ms | quantization, opt-in; LIBERO success not yet evaluated |
| 10 → 5 denoise steps | −17.9 ms | model behaviour |
| Frame cache, every 2nd call reuses the prefix ([pi05.md](pi05.md#frame-cache-prefix-reuse)) | 93.9 ms mean per call at 144 tokens (full 151, reused 36.5) | stale observation on the reused calls |
| Kernel work: prefix GEMM, prefix attention (~4× its WMMA bound), fusion | −5 to −10 ms (estimate) | mostly bitwise |
| HIP graph capture | ≤ −0.5 ms (estimate) | none |

At 5 steps with int8 and a 50-token prompt it is 114.8 ms; the kernel work
might bring that to ~105–110 ms. The frame cache brings the mean per call
under 100 ms, but every other chunk then acts on the previous observation; the
latency of a fresh observation does not change. Getting a fresh observation
under 100 ms at 10 steps needs changes outside the kernels:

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
D=$(mktemp -d)
cp tests/data/pi05_2v/{image0.rgb,image1.rgb,state.f32,noise.f32} "$D"/
# Thor's 13-token prompt: BOS + "pick up the black bowl and place it on the plate" + newline
python3 -c "import numpy as n; n.array([2,18075,908,573,2656,14581,578,2040,665,611,573,8811,108], n.int32).tofile('$D/tokens.i32')"
# or FlashRT gfx1151's 144 tokens: tile the fixture ids
#   python3 -c "import numpy as n; n.resize(n.fromfile('tests/data/pi05_2v/tokens.i32', n.int32), 144).astype(n.int32).tofile('$D/tokens.i32')"
# or VLA-HWBench's 200 (LeRobot's padded length): replace 144 with 200;
# for its 3 image slots add a third view: cp tests/data/pi05_2v/image0.rgb "$D"/image2.rgb
VLA_HIP_CHUNK=10 ./vla-hip --gguf $G --inputs "$D" --bench 50          # P50 / P95
VLA_HIP_CHUNK=10 ./vla-hip --gguf $G --inputs "$D" --bench 20 --phase  # per-phase ms
# VLA_HIP_EXPERT_I8=1: int8 expert weights; VLA_HIP_STEPS=5: 5 denoise steps;
# --inputs tests/data/pi05_2v: the 50-token fixture
```

P50 moves by about ±2 ms between sessions. Min sits 10–12 ms below P50: the
GPU holds ~2.44 GHz until package power reaches ~117 W, then settles near
2.25 GHz. Other GPU jobs on the machine move the numbers far more; check
`lsof /dev/kfd` before measuring.

Sources: FlashRT gfx1151 JSON in FlashRT `results/gfx1151_pi05_20261022/`
(`pi05_libero_native_h10.json`, `pi05_libero_native_h50.json`, commit
`baaf5398`); the 13-token vla-hip console log and token ids in the llm-wiki
evidence `my-projects/flashrt/evidence/2026-10-22/pi05-roofline/`. NVIDIA:
FlashRT `README.md`, `docs/thor/pi05.md`, `docs/pi05_prefix_nvfp4.md`,
`examples/blackwell/README.md`, `docs/deployment_orin.md`,
`docs/optimization-details.md`. GGUF provenance: the
[vrfai/pi05-libero-gguf](https://huggingface.co/vrfai/pi05-libero-gguf) model
card. VLA-HWBench: [arXiv 2610.34717v2](https://arxiv.org/html/2610.34717v2),
Tables 3, 7, 9, 12, 14 and 15.
