# pi0.5 latency: vla-hip vs FlashRT, NVIDIA and VLA-HWBench

Measured on Strix Halo gfx1151 (Ryzen AI Max+ 395, Radeon 8060S, ROCm 7.2).
All vla-hip rows were refreshed on 2026-10-28 on `6dee57a` (the one-buffer
prefix tiles and one-wave prefix attention): each is the mean of two p50s over
50 calls, with no other process on `/dev/kfd`. In the same session the
2026-10-22 build `821a2fc` was measured on the shapes that existed before, as a
reference ([below](#same-shape-10-denoise-steps--10-actions)). FlashRT gfx1151
numbers are local measurements from the FlashRT project (2026-10-22,
`baaf5398`); NVIDIA numbers are FlashRT's published results, and VLA-HWBench numbers come from
VLA-HWBench's tables. Neither was remeasured here.

## Summary

FlashRT's published NVIDIA numbers use a 13-token prompt (the task text only)
with 2×224 cameras, 10 denoise steps and 10 actions. At that shape vla-hip
runs pi0.5 in **134 ms BF16** (P95 137 ms) and **123 ms with int8 expert
weights**. FlashRT's HIP path on the same machine takes 219 ms (1.6× slower);
FlashRT FP8 on Jetson AGX Thor takes 40.7 ms (3.3× faster than vla-hip). At
the 574 prefix rows of FlashRT's own VLA-HWBench run on Thor, vla-hip takes
136 ms BF16 / 125 ms int8 against FlashRT's 72.8 / 47.9 / 44.4 ms in FP16 / FP8 /
NVFP4.

The gap to NVIDIA sits in vision and prefix, which are compute-bound: they
run 3.6× slower than Thor FP8. gfx1151 has no FP8 WMMA and its IU8 WMMA
runs at the BF16 rate, so lower precision cannot close that part. The denoise
phase streams weights and is at parity once they are 1 byte: 25.2 ms with
int8 expert weights here vs 24.5 ms for Thor FP8's decoder.

Under 100 ms at 10 denoise steps is out of reach with kernel work. At the
13-token prompt the BF16 roofline floor is ~84 ms, so 100 ms would need ~84% of
roofline in every phase; vla-hip runs at ~63% today. At 144 tokens the floor
alone is ~100 ms.

VLA-HWBench ran LeRobot's PyTorch pi0.5 on a Ryzen AI Max+ PRO 395, the same
gfx1151 chip. Its fastest configuration there (torch.compile, 10 actions, the
prompt padded to 200 tokens) takes 347 ms. vla-hip runs the same work in
165 ms BF16 and 154 ms with int8 expert weights, 2.1× and 2.3× faster; see
[VLA-HWBench](#vla-hwbench-lerobot-pytorch-on-the-same-chip).

## Which prompt length

Latency depends on the prompt's token count, not its content: the prefix
covers 2 × 256 image tokens plus the prompt. These prompt lengths appear below.

| Prompt | Tokens | Prefix rows | Used by |
|--------|-------:|------------:|---------|
| BOS + task text + newline | 13 | 525 | FlashRT's Thor / RTX numbers. Their OpenPI `pi05_libero` checkpoint does not put the state in the prompt. |
| `Task: …, State: <8 bins>;\nAction: ` | ~51 | ~563 | vla-hip's GGUF as vla.cpp's LIBERO client and `python/vla_hip.py` tokenize it; the test fixture has 50 |
| FlashRT's own prompt in VLA-HWBench's FlashRT run on Thor | 62 | 574 | VLA-HWBench's FlashRT rows (its Table 15: 574 prefix tokens); vla-hip tiles the fixture ids |
| the same template, state padded to 32 dims before binning | 144 | 656 | FlashRT's local LeRobot checkpoint (`lerobot/pi05_libero_finetuned_quantiles_v044`) |
| LeRobot's prompt padded to its maximum length | 200 | 712 | VLA-HWBench's LeRobot runs; VLA-HWBench puts a fifth of the 712 prefix rows down to padding |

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
| Prompt tokens | 13 (Thor's ids), 50 (fixture), or 62 / 144 / 200 (fixture ids tiled) | 13 or 144 | Thor: 13 (`examples/thor/pi05.py`, no state); 5090: task text, no state |
| Precision | BF16; opt-in int8 expert weights | BF16 | FP8 / NVFP4 |
| Graph | none (pi05 runs eagerly) | no full-model graph | steady-state CUDA Graph replay |
| Runs | first call + 3 warmups + 50 timed | 3 warmups + 50 (13 tok: 30) timed | Thor 200 + 1000; 5090 30 + 200 |
| Timer | host wall clock around `vla_hip_predict`: input upload, compute, action download | host wall clock around `model.predict()`: preprocessing, transfer, compute, decoding, download | steady-state call |
| Statistic | P50 / P95, linear interpolation | P50 / P95, numpy | P50 (P95 where published) |

## Same shape: 10 denoise steps × 10 actions

| Hardware | Runtime | Precision | Graph | Prompt | P50 ms | P95 ms | vs vla-hip BF16, same prompt |
|----------|---------|-----------|-------|--------|-------:|-------:|------------------------------|
| **gfx1151** | **vla-hip** | **BF16** | no | 13 tok | **134.3** | 136.5 | 1.0× |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 13 tok | 122.6 | 126.5 | 1.10× faster |
| gfx1151 | FlashRT, run here by the FlashRT project | BF16 | no | 13 tok | 218.76 | 220.78 | 1.63× slower |
| Jetson AGX Thor | FlashRT, published by FlashRT | FP8 | yes | 13 tok | 40.71 | — | 3.3× faster |
| Jetson AGX Thor | FlashRT, published by FlashRT | NVFP4 + FA4 | yes | 13 tok | 20.33 | — | 6.6× faster |
| RTX 5090 | FlashRT, published by FlashRT | FP8 | yes | task text | 13.10 | 13.18 | 10× faster |
| RTX 5090 | FlashRT, published by FlashRT | NVFP4 | yes | task text | 8.75 | 8.78 | 15× faster |
| gfx1151 | vla-hip | BF16 | no | 50 tok | 135.0 | 137.7 | |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 50 tok | 124.7 | 127.6 | |
| **gfx1151** | **vla-hip** | **BF16** | no | 62 tok (574 rows) | **135.9** | 138.1 | 1.0× |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 62 tok (574 rows) | 124.9 | 128.2 | 1.09× faster |
| Jetson AGX Thor | FlashRT, run by VLA-HWBench | FP16 / FP8 / NVFP4 | yes | 574 rows | 72.8 / 47.9 / 44.4 | — | 1.9× / 2.8× / 3.1× faster |
| gfx1151 | vla-hip | BF16 | no | 144 tok | 153.1 | 155.0 | 1.0× |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 144 tok | 142.4 | 144.8 | 1.08× faster |
| gfx1151 | FlashRT, run here by the FlashRT project | BF16 | no | 144 tok | 264.93 | 267.45 | 1.73× slower |
| Jetson AGX Orin | FlashRT (`pi05_droid`) | BF16 / INT8 W8A8 | — | — | 193 / 124 | — | different checkpoint |

The 574-row rows match the prefix that FlashRT ran on Thor in VLA-HWBench
(10 actions, two image slots, its own unpadded prompt): 2 × 256 image tokens
plus 62 prompt tokens.

In the same session the `821a2fc` build gave 131.4 / 136.2 ms BF16 and
123.9 / 126.1 ms int8 at 13 tokens (two runs), and 154.3 / 155.3 and
143.4 / 144.5 ms at 144 tokens. A 50-call p50 depends on how many calls finish
before the package reaches its ~117 W cap, so faster kernels can show a
higher p50: over 200 consecutive calls at 13 tokens BF16, `6dee57a` gives
136.8 / 136.9 ms and `821a2fc` 139.0 / 139.6 ms. The rows of 2026-10-22, on
`821a2fc`: 131.32 / 125.29 (13 tokens), 139.48 / 129.95 (50), 155.07 /
144.71 ms (144).

## 50-action horizon (the GGUF default)

| Runtime | Prompt | P50 ms | P95 ms |
|---------|--------|-------:|-------:|
| vla-hip BF16 | 144 tok | 163.3 | 164.5 |
| vla-hip BF16 | 50 tok | 144.7 | 146.2 |
| FlashRT BF16, run here by the FlashRT project | 144 tok | 317.62 | 319.25 |

At the matched prompt vla-hip is 1.95× faster here (the 144-token row is one
run; `821a2fc` gave 165.1 ms in the same session). Going from 50 to 10
actions saves vla-hip about 10 ms (7%) and FlashRT 52.7 ms (17%). The FlashRT page
notes that 50 actions fall outside its native small-M (M ≤ 48) GEMM and
decoder GQA (Q ≤ 16) kernels and fall back to hipBLASLt / SDPA; vla-hip's
packed expert GEMM covers up to 192 rows natively.

## VLA-HWBench: LeRobot PyTorch on the same chip

[VLA-HWBench](https://arxiv.org/html/2610.34717v2) (NUS and 0G Labs) times
18 VLA models stage by stage on a Jetson AGX Thor and on a Ryzen AI Max+ PRO
395 (40 CUs, the same gfx1151 chip; ROCm 7.2, PyTorch 2.14). Every
configuration sees one LIBERO-10 observation: two 256×256 images, the state and
the instruction. The timer runs from the host observation to the host action
chunk, over 20 warmups and up to 100 timed calls, and VLA-HWBench reports the
median. pi0.5 runs on LeRobot 0.6.1, which pads the prompt to 200 tokens. On the
AMD platform only torch.compile is available; VLA-HWBench runs FlashRT and
TensorRT on Thor only.

Same work, 10 denoise steps, ms:

| Shape | VLA-HWBench, Halo, eager | VLA-HWBench, Halo, torch.compile | vla-hip BF16 | vla-hip int8 expert | vla-hip vs VLA-HWBench's torch.compile |
|-------|----------------:|------------------------:|-------------:|--------------------:|-------------------------:|
| 10 actions, 2 image slots, 200-token prompt (712 prefix rows; VLA-HWBench's "FlashRT workload") | 631 | 347 | 165 | 154 | 2.1× / 2.3× |
| 50 actions, 3 image slots, 200-token prompt (968 rows; LeRobot's LIBERO setup) | 781 | 442 | 227 | 216 | 1.9× / 2.0× |

On Thor the first row goes from 318 ms eager to 128 ms compiled, then 72.8 ms on
FlashRT FP16, 47.9 ms on FP8 and 44.4 ms on NVFP4. FlashRT runs it without
LeRobot's padding, at 574 prefix rows. At those 574 rows (62 prompt tokens)
vla-hip takes 135.9 ms BF16 and 124.9 ms int8: FlashRT on Thor is 1.9×
faster in FP16, 2.8× in FP8 and 3.1× in NVFP4. The second row is 405 ms
eager and 159 ms compiled on Thor.

Stages of the first row (VLA-HWBench Table 15; vla-hip `--phase` means):

| Stage | VLA-HWBench, Halo, torch.compile | vla-hip BF16 | vla-hip int8 expert | VLA-HWBench, Thor, FlashRT NVFP4 | Time / bound: VLA-HWBench Halo, vla-hip BF16, VLA-HWBench Thor |
|-------|------------------------:|-------------:|--------------------:|-------------------:|---------------------------------------------|
| Vision | 123.6 (FP32) | 22.8 | 23.3 | 5.66 (FP8) | 8.4×, 3.1×, 3.7× |
| Prefix | 115.9 | 100.5 | 100.3 | 15.20 (574 rows) | 2.4×, 2.1×, 3.7× |
| Denoise, per step | 8.09 | 3.83 | 2.69 | 1.92 (FP8) | 3.3×, 1.5×, 1.6× |
| End to end | 347 | 165 | 154 | 44.4 | |

The bound is max(F/P, W/B), with VLA-HWBench's F and W (vision 439.7 GFLOP;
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
- **Actions.** VLA-HWBench finds that torch.compile flips a pi0.5 gripper
  command on the AMD platform (max|Δ| 2.0 vs eager, worst cosine 0.967), and
  that FlashRT NVFP4 on Thor has a worst cosine of 0.934 vs its FP16 output. vla-hip's
  gate against the vla.cpp CPU reference, with the same noise, is at worst
  cosine 0.99994 and max|Δ| 1.75e-2 over 8 inputs in both modes.

vla-hip rows: p50 of 50 consecutive calls, with no other process on
`/dev/kfd` before or after each row; the mean of two runs on `6dee57a`
(`821a2fc` gave 167 / 156 and 235 / 220 ms, prefix 103.3 ms). The stage
columns come from 50-call `--phase` runs of the same kernels (`48a2b83`; at
712 rows the prefix attention keeps the pair kernel). A 30-call run gives a p50 up to ~8 ms
lower: more of its calls finish before package power reaches the ~117 W cap.
The 200-token prompt is 200
real ids (the fixture tiled) instead of padding plus a mask, which costs the
same compute. The third image slot is a copy of the first view. vla-hip's
timer leaves out CPU preprocessing and postprocessing, which VLA-HWBench
measured at 0.8 ms on the AMD platform.

## Where the time goes vs Thor FP8

| Phase | Thor FlashRT FP8 | vla-hip BF16, 13 tok | vla-hip BF16, 144 tok | vla-hip int8 expert, 144 tok | vla-hip BF16 / Thor (13 tok) |
|-------|-----------------:|---------------------:|----------------------:|-----------------------------:|-----------------------------:|
| Vision (SigLIP, 27 layers) | 6.3 | 22.5 | 22.6 | 22.8 | 3.6× |
| Prefix (Gemma-2B, 18 layers) | 19.8 | 71.2 | 87.6 | 87.8 | 3.6× |
| Denoise (18 layers × 10 steps) | 24.5 | 36.4 | 37.1 | 25.2 | 1.5× (int8: 1.03×) |
| End to end | 44 (current 40.71) | 134.3 | 153.1 | 142.4 | 3.3× |

vla-hip: `--phase` events at the vision / prefix / denoise boundaries, 10 ×
10, mean of 20 runs on `6dee57a` (2026-10-22 on `821a2fc`: prefix 73.1 ms at
13 tokens and 92.2 at 144); end to end from the table above. Thor: FlashRT `docs/optimization-details.md` §2.1, from an
earlier 44 ms run whose encoder sequence is 522 (a 10-token prompt).

- **Vision and prefix are compute-bound.** Their ratio tracks matrix
  throughput: FP8 on Thor vs BF16 here. The prefix GEMMs run at 29–36 TFLOP/s,
  63–79% of the ~46 TFLOP/s that BF16 WMMA sustains on random data at the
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
| 10 | 13 tok | BF16 | 134.3 | 136.5 | ~84 |
| 10 | 13 tok | int8 | 122.6 | 126.5 | ~71 |
| 10 | 50 tok | BF16 | 135.0 | 137.7 | ~90–94 |
| 10 | 50 tok | int8 | 124.7 | 127.6 | ~77–81 |
| 10 | 144 tok | BF16 | 153.1 | 155.0 | ~98–102 |
| 10 | 144 tok | int8 | 142.4 | 144.8 | ~85–89 |
| 5 | 50 tok | BF16 | 116.3 | 119.8 | ~74–77 |
| 5 | 50 tok | int8 | 110.7 | 115.1 | ~67–71 |
| 5 | 144 tok | BF16 | 134.4 | 137.1 | ~82–86 |
| 5 | 144 tok | int8 | 128.9 | 132.4 | ~75–79 |

Floors add the per-op roofline (WMMA at 48.8 TFLOP/s nominal or ~46
sustained, DRAM 235 GB/s) and the launch floor. Vision is ~10 ms. The prefix
is 43 ms at 13 tokens, 47–49 ms at 50 and 54–58 ms at 144. Denoise is ~27–30
ms BF16 or ~14–17 ms int8 per 10 steps, and launches ~4 ms per 10 steps. The
13-token floors come from the FlashRT session's roofline (80.0 ms BF16, 66.7 ms
with int8 expert weights) plus the launch floor.

At 144 tokens no BF16 kernel set gets under 100 ms: the floor is already ~100
ms. At 13 tokens it is ~84 ms, so 100 ms would need ~84% of roofline in every
phase. vla-hip reaches ~63% (BF16) and ~58% (int8) today. The prefix runs at
60–68% of its floor because of the power cap and the LDS / VALU work that shares the SIMD
with WMMA. Its GEMMs work in 64- or 96-row tiles, so 13 to 62 prompt tokens
(525–574 rows) fill the same 576 rows and cost about the same.

Levers, measured at 10 actions unless marked:

| Lever | Δ P50 | Kind |
|-------|------:|------|
| Prompt 144 → 50 tokens | −18.1 ms | input |
| Prompt 50 → 13 tokens (timing only for this GGUF) | −0.7 ms (same GEMM tiles) | input |
| Int8 expert weights | −10 to −13 ms | quantization, opt-in; libero_object success as BF16's ([pi05.md](pi05.md#libero-closed-loop)) |
| 10 → 5 denoise steps | −18.7 ms | model behaviour |
| Frame cache, every 2nd call reuses the prefix ([pi05.md](pi05.md#frame-cache-prefix-reuse)) | 93.9 ms mean per call at 144 tokens (full 151, reused 36.5) | stale observation on the reused calls |
| Kernel work done on 2026-10-28: one-buffer prefix GEMM tiles, one-wave prefix attention | −1.6 to −3.7 ms (same-session A/B) | bitwise |
| Further kernel work: prefix attention at 144–200 tokens, norm fusion | −1 to −3 ms (estimate); the prefix sits at the power cap | mostly bitwise |
| HIP graph capture | ≤ −0.5 ms (estimate) | none |

At 5 steps with int8 and a 50-token prompt it is 110.7 ms; further kernel
work might bring that to ~108 ms. The frame cache brings the mean per call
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
# or 62 (the 574 prefix rows of FlashRT's VLA-HWBench run on Thor), or
# VLA-HWBench's 200 (LeRobot's padded length): replace 144 with 62 or 200;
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

The VLA-HWBench and FlashRT tables of this page, with the SmolVLA rows, also
exist as a Cursor canvas (2026-10-28 data):
[canvas/vla-hwbench-halo-baseline.canvas.tsx](canvas/vla-hwbench-halo-baseline.canvas.tsx).
Cursor renders a canvas only from its managed directory: copy the file to
`~/.cursor/projects/<workspace>/canvases/` on the machine that runs the agent
(the remote host under Remote SSH) and open it there.
