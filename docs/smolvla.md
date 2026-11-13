# SmolVLA on gfx1151: design notes and performance ledger

Model: `smolvla-libero.gguf` (vla.cpp / vrfai packaging). Hardware: Strix Halo
(Radeon 8060S, gfx1151, 40 CUs, LPDDR5X, 32 MB MALL), ROCm 7.2.1. CPU baseline is
`vla-oracle` (vla.cpp CPU, 16 threads) on the same inputs.

## Results

Times are in ms, batch 1, and exclude model load. The GPU phases are eager
runs on `3695357` (`vla-hip --phase`, 20 iterations, median of 3 runs); the
CPU split comes from `bench/vlacpp.sh` (vla.cpp `47685d4`, 2026-11-09, median
of 3 runs). A "view" is one camera image: `front` uses one real
front-camera frame, and `rand2v` uses two random images through the two-camera path.

### End-to-end latency

This is what a caller of `vla_hip_predict` waits for: one HIP graph replay of
vision, prefix and denoise. It is the p50 over 30 runs after 3 warmups.

| case | cameras | GPU (HIP graph) | GPU, int8 expert | vla.cpp CPU (16 threads) | vla.cpp ROCm | speedup vs CPU / vs ROCm |
|------|---------|-----------------|------------------|--------------------------|--------------|--------------------------|
| front  | 1 | **34.9** | 32.7 | 318.4 | 250.3 | **9.1x** / 7.2x |
| rand2v | 2 | **46.8** | 44.4 | 511.2 | 378.5 | **10.9x** / 8.1x |

The int8 column is the opt-in `VLA_HIP_EXPERT_I8=1` (W8A16 expert GEMMs, same
gate bar; see the gate table below); the speedups are the BF16 default's.
vla.cpp: `bench/vlacpp.sh` on 2026-11-09 at `47685d4`, means of 5 CPU and 20
ROCm calls, median of 3 runs. vla.cpp ROCm is its own GPU backend (ggml-hip,
ROCm 7.2.1); its actions land at cos 0.9999989 / max|d| 2.6e-3 (`front`) and
0.9999974 / 1.3e-2 (`rand2v`) from the CPU reference. vla.cpp's CPU time moves
between sessions and builds on this machine: `front` has measured 255-324 ms
and `rand2v` 499-555 ms, and at `47685d4` `front` takes 318 ms where `8b86c0c`
took 266 ms, the two alternating on 2026-11-08 with the same actions. Over
those ranges the speedup is 7.3-9.3x for one camera and 10.7-11.9x for two.
GPU: 2026-11-09 on `3695357` (v0.2.4's code), p50 of 30 replays with no
other process on `/dev/kfd` and the GPU idle for 15 s before each run (median
of 3 runs; they agree within 0.4 ms): `bench/ab.sh`, all four models in one
session against v0.2.3.

### Phase breakdown

How each side is split:

- **GPU.** A graph replay is a single submission and cannot be timed per
  phase, so the GPU columns come from an eager run with events at the phase
  boundaries. Their sum is the eager total. The graph total is lower by the
  per-kernel launch overhead that graph replay removes.
- **CPU.** The split uses `VLA_TIMING_SPLIT=1` on a vla.cpp build with
  `tools/vla.cpp-timing-split.patch` applied (`bench/vlacpp.sh`'s `split`
  engine; the patch applies to `47685d4`). That runs the same cached graph
  as two node ranges with a timestamp between them. The actions stay bitwise
  identical to `ref.f32`, and the total matches the unsplit run within noise
  (313.5 / 511.8 ms against 318.4 / 511.2).
  vla.cpp's own `TimingDetail::PHASE` is not used: it rebuilds and reallocates
  the graph on every call and drops the language padding, and it measured
  about 4x slower than the default path.
- **Phase boundaries** are the same on both sides. Prefix covers the VLM layers
  and the reprojection of the prefix K/V for the cross-attention layers.
  Denoise is the 10 flow-matching steps.

| phase | GPU, 1 cam | CPU, 1 cam | speedup | GPU, 2 cams | CPU, 2 cams | speedup |
|-------|-----------:|-----------:|--------:|------------:|------------:|--------:|
| vision (SigLIP) | 8.3 (24%) | 161.2 (51%) | 19.4x | 16.6 (35%) | 323.6 (63%) | 19.5x |
| prefix (LM over image + text + state) | 6.7 (19%) | 43.0 (14%) | 6.4x | 9.8 (21%) | 63.4 (12%) | 6.5x |
| denoise (10 flow-matching steps) | 20.4 (58%) | 109.2 (35%) | 5.4x | 20.8 (44%) | 124.6 (24%) | 6.0x |
| **sum of phases** | **35.4** | **313.4** | 8.8x | **47.2** | **511.6** | 10.8x |
| graph launch saving | -0.5 | | | -0.5 | | |
| **end-to-end (HIP graph)** | **34.9** | | **9.1x** | **46.8** | | **10.9x** |

With the int8 expert the denoise phase is 18.1 ms (1 camera) and 18.6 ms (2
cameras); vision and prefix do not change.

How to read it:

- **Vision** is compute bound and grows with the number of cameras: about
  8.3 ms per camera on GPU and about 160 ms per camera on CPU. It is the
  largest phase on CPU and gets the largest speedup, about 19x.
- **Prefix** grows with the token count: each camera adds 64 image tokens, so
  1 camera gives 113 tokens and 2 cameras give 177. Both sides scale the same
  way, so the speedup stays at about 6.4-6.5x.
- **Denoise** is the largest phase on GPU but gets the smallest speedup,
  5.4-6.0x. It barely depends on the cameras, because they only lengthen the
  KV cache it attends to. It streams about 1.87 GB of bf16 expert weights per
  forward; with a ~240 GB/s read ceiling the floor is about 8 ms. The T = 50
  GEMMs stay well short of it (cold weights; see "Where the time goes"), so
  this phase still has the most headroom.
- Adding a camera costs the GPU about 12 ms and the CPU about 190 ms. The
  speedup therefore rises with the camera count.

Numeric gate (`tests/run_gate.sh`, 7 real action dims, 50 x 7 chunk, vs CPU
`ref.f32`): bar is cos >= 0.9999 and max|d| <= 3e-2, for the BF16 default and
for the opt-in int8 expert alike.

| case | cos | max abs delta | mean abs delta |
|------|-----|---------------|----------------|
| front  | 0.9999987 | 2.2e-3 | 4.3e-4 |
| rand2v | 0.9999989 | 5.2e-3 | 3.4e-4 |
| front, int8 expert  | 0.9999977 | 3.4e-3 | 5.6e-4 |
| rand2v, int8 expert | 0.9999963 | 9.1e-3 | 7.0e-4 |

Graph replay and eager execution are bitwise identical (no atomics, fixed
reduction orders), and the gate checks that on every case.

### vs LeRobot PyTorch on the same chip (VLA-HWBench)

[VLA-HWBench](https://arxiv.org/html/2610.34717v2) runs LeRobot 0.6.1's
SmolVLA on a Ryzen AI Max+ PRO 395 (the same gfx1151 chip, ROCm 7.2, PyTorch
2.14) and on a Jetson AGX Thor, with 3 camera slots, 50 actions and 10 denoise
steps. VLA-HWBench reports the median over up to 100 calls, timed from the host
observation to the host action chunk.

| VLA-HWBench configuration | VLA-HWBench, Halo | VLA-HWBench, Thor | vla-hip, 3 cameras, vs VLA-HWBench Halo |
|---------------|----------:|-----------:|------------------------------------:|
| eager (reference) | 140 | 191 | 2.40x |
| torch.compile reduce-overhead | 109 | 66.4 | 1.87x |
| torch.compile max-autotune | 77.7 | 71.9 | 1.33x |
| vla-hip, HIP graph, LeRobot's 48-token prompt | **58.3** (int8 expert 56.1) | | |

| phase, ms | vision | prefix | denoise | total |
|-----------|-------:|-------:|--------:|------:|
| VLA-HWBench, Halo, eager | 40.8 | 10.9 | 87.5 | 140 |
| vla-hip, eager with phase events | 25.3 | 12.3 | 21.3 | 58.9 |
| vla-hip, same, int8 expert | 25.5 | 12.4 | 19.0 | 56.8 |

- On this chip vla-hip is 33% faster than torch.compile and beats
  VLA-HWBench's best Thor number (66.4 ms) by 14% (18% with the int8 expert).
  Vision is still the weakest phase: for 3 cameras it is only 1.6x faster
  than PyTorch eager. Its GEMMs (`vk_gemm_packed_wide`, see "Kernel
  choices") run at about 32 TFLOP/s against the ~46 TFLOP/s that WMMA
  sustains.
  (pi0.5's vision is 5.5x faster than LeRobot's, but LeRobot runs that tower
  in FP32.)
- The prefix / denoise boundary differs between the two: vla-hip reprojects
  the prefix K/V for the cross-attention layers once, in the prefix phase, and
  LeRobot does it in every denoise step. Compare vision and the totals only.
- The prompt is LeRobot's padded length, 48 tokens (the 11 `rand2v` ids
  tiled): the same time as at 11 tokens (60.8 ms both on `39332b5`), since
  the prefix stays in the same GEMM tiles. vla-hip's timer leaves out CPU preprocessing (0.7 ms
  in VLA-HWBench's Halo run).

vla-hip: 2026-11-09 on `3695357` (v0.2.4's code), p50 of 30 graph replays
with no other process on `/dev/kfd` and the GPU idle for 15 s before each run
(median of 3 runs); phases from 20 eager runs (`bench/ab.sh`, cases
`smol_3v*`; the int8 phases by hand the same way, as `bench/ab.sh` has no
int8 phase case for SmolVLA). The third camera is a copy of the first
`rand2v` image. On 2026-11-08 v0.2.2's code (`68e3208`) measured 59.0 ms
(int8 expert 56.1) the same way, on 2026-11-05 `5862f02` 58.5 ms (56.1),
on 2026-10-31 `87163f8` 58.5 ms (56.2), and the build before
that (`ba2cc82`) 60.1 ms (57.7). On 2026-10-29, keeping only runs with no other
process on `/dev/kfd` but without the idle time (min of 3 runs), `39332b5`
measured 60.8 ms (58.6) and `6dee57a` 65.6 ms; the 69.4 ms recorded for
`6dee57a` on 2026-10-28 was taken while other GPU jobs came and went on this
machine.

### LIBERO closed loop

vla.cpp's LIBERO client against `python/vla_hip_server.py`
(`ARCH=smolvla bench/libero.sh`): libero_object, tasks 0-9 × 20 episodes, 10
of each 50-action chunk replayed, env seed 42, as vla.cpp's
`eval/run_libero.sh` for SmolVLA. The setup and the `--oracle` comparison are
as for GR00T N1.7 ([roofline.md](roofline.md#libero-closed-loop)); the client
resizes the 256 px views to 512 with bilinear interpolation and sends float
pixels, which reach the model unrounded.

| engine | noise seed 0 | seed 1 | both |
|--------|-------------:|-------:|-----:|
| vla-hip BF16 | 171/200 | 176/200 | 347/400 (86.75%) |
| vla-hip int8 expert | 178/200 | 172/200 | 350/400 (87.5%) |
| vla.cpp CPU, same harness | 178/200 | | (89.0%) |
| vla.cpp on an RTX 3090 (its `docs/benchmark/libero.md`, noise not seeded) | | | 179/200 (89.5%) |

At ~87% success the binomial spread over 200 episodes is about 4.8 episodes
(1σ); two seeds of one engine differ by up to 6, and vla.cpp's one run (178)
sits under 1σ above the mean of vla-hip's four (174.25). On 8 recorded
requests with the same float views and noise the two engines' arm actions
differ by a median 5.7e-3 (max|Δ|). Runs cover partly different initial
states (a success makes the env skip one;
[roofline.md](roofline.md#libero-closed-loop)); the failures move with the
noise: of the 68 that all four vla-hip runs ran, 26 failed in some run, 21 in
one only.
Tomato sauce (task 5) is the hard task in every run, vla.cpp's included
(9-12 of 20), with a third of all failures. Int8 expert weights cost nothing
measurable.

#### libero_spatial, libero_goal, libero_10

The same harness on the other three suites (2026-11-02), with the client's
500-step limit in every suite. vla.cpp publishes SmolVLA numbers only for
libero_object.

| suite | vla-hip BF16, seed 0 / 1 | vla-hip int8 expert, seed 0 / 1 | vla.cpp CPU, same harness, seed 0 |
|-------|-------------------------:|--------------------------------:|----------------------------------:|
| libero_spatial | 128 / 127 | 128 / 126 | 132 |
| libero_goal | 153 / 151 | 148 / 154 | 148 |
| libero_10 | 88 / 85 | 89 / 92 | 76 |

vla.cpp's run sits 0.70σ above, 0.58σ below and 1.78σ below the mean of
vla-hip's four (1σ = 6.1-7.0 episodes). On 40 requests recorded per suite, 3
noise draws each, the two engines' arm actions differ by a median 4.7e-3 to
6.8e-3 (max|Δ|), and two noise draws of one engine by 0.47-0.80; one gripper
sign differs in the replayed steps of the 360 chunks. The libero_10 gap is
the seed and trajectory spread, not the numerics. Of the 66 / 65 / 101
initial states all four vla-hip runs ran, 56 / 33 / 89 failed in some run,
21 / 13 / 16 in one only and 5 / 2 / 38 in all four. The hard tasks are the same in
every run, vla.cpp's included: the black bowl from the table center
(libero_spatial task 2, 8-12 of 20), the wine bottle on the rack
(libero_goal task 9, 6-9) and the two mugs on two plates (libero_10 task 4,
0-2). Int8 expert weights cost nothing measurable.

## Latency history (1 view / 2 views)

| step | 1 view | 2 views |
|------|--------|---------|
| hipBLAS everywhere, f32 attention | 226 ms | - |
| hipBLASLt via env | 147 | - |
| WMMA skinny GEMM, fp16 flash attention, HIP graph | 102 | - |
| fused RoPE / K-V store, fp16 K/V caches, split-KV attention | 70 | - |
| fragment-major packed weights for the denoise expert | 55.5 | - |
| tuned packed configs, LDS-staged short-T f32 GEMM | 52 | 74 |
| packed prefix LM and `mm_fc`, tiled vision GEMM configs | 46.3 | 69.8 |
| vision: fused GEMM epilogues, fp16-input flash attention | 45.0 | 62.0 |
| tiled GEMM: no scratch, 64x64 BK64 configs for vision shapes | 44.2 | 60.4 |
| packed GEMM: double-buffered unconditional loads, half-size LDS reduction (bitwise) | 43.0 | 58.2 |
| vision attention: K and transposed V staged with 16-byte loads, `lds_v16x` operands, DPP row reductions, one LDS buffer (bitwise) | 40.8 | 54.3 |
| vision GEMMs: one-LDS-buffer tiles chosen per shape and camera count (bitwise) | 39.8 | 53.0 |
| denoise: attention with per-wave transposed V in LDS and the next tile's K / V / mask prefetched; expert GEMM epilogues for SwiGLU (gate / up rows interleaved by 8) and RoPE + q / K / V / fp16 stores (q / k rows reordered per head); f32 GEMM epilogues for the bias / SiLU / Euler steps; 8x8 f32 patch-embed tile (all bitwise) | 36.2 | 48.8 |
| opt-in int8 expert (`VLA_HIP_EXPERT_I8=1`, W8A16, gated) | 34.0 | 46.4 |
| tiled GEMM epilogue: one store loop per output kind, no read of Y at beta = 0 (bitwise) | 36.1 | 48.1 |
| the same with the int8 expert | 33.8 | 45.7 |
| vision GEMMs on `vk_gemm_packed_wide`: packed weights read straight into registers, rocWMMA's lane order (bitwise) | 35.2 | 47.1 |
| the same with the int8 expert | 32.8 | 44.5 |
| prefix LM / `mm_fc` chunks of 65-128 rows on the mid-T GEMM in the packed kernel's summation order (bitwise) | 35.2 | 47.2 |
| the same with the int8 expert | 32.9 | 44.8 |

Rows from the denoise round on were measured with the clean-run check
(2026-10-29); the previous build measures 39.8 / 53.0 the same way, as
recorded above it. The epilogue rows (2026-10-31) also idle the GPU for 15 s
before each run; the build before measures 36.3 / 48.8 that way. The wide
GEMM rows were measured alongside the build before them: 36.2 / 48.3 (int8
33.9 / 45.9). The mid-T rows (2026-11-02, `bench/ab.sh -s smolvla`) too: the
build before measures 35.4 / 47.4 / 59.2 ms at 1 / 2 / 3 cameras that day
and this one 35.2 / 47.2 / 58.9 (int8 33.1 / 44.8 / 56.5 and 32.9 / 44.8 /
56.4); the prefix phase drops 0.12-0.20 ms. That session ran 0.2-0.7 ms
slower than the one behind the headline figures of the time for both builds.
The headline figures now come from the v0.2.4 release session, all four
models against v0.2.3 (2026-11-09, `3695357`): 34.9 / 46.8 / 58.3 ms at 1 / 2 /
3 cameras (int8 32.7 / 44.4 / 56.1); v0.2.2's session (2026-11-08, `68e3208`)
measured 35.1 / 47.2 / 59.0 (32.7 / 44.9 / 56.1), and the 2026-11-05 session
on `5862f02` 35.1 / 47.3 / 58.5 (32.8 / 44.5 / 56.1). The 2026-11-12 session
(`bbca9b4`, v0.3.1's engine, all four models, `outputs/ab/v0.3.1-20261112.log`)
measured 34.9 / 46.8 / 58.3 (32.8 / 44.5 / 56.1): the same within run to run.

## Where the time goes (1 view, rocprofv3, `bench/prof.sh`)

| kernel | ms/run | calls | note |
|--------|--------|-------|------|
| `k_gemm_bf16_packed<8,4,1>`, f32 out | 5.1 | 641 | denoise o / down GEMMs (N = 480), 8 us each |
| `k_gemm_bf16_packed<8,4,1>`, SwiGLU epilogue | 4.7 | 320 | denoise gate / up (N = 2560), 14.6 us |
| `k_gemm_bf16_wide<2,2,4,*,1>` | 4.9 | 48 | vision qkv / o / fc1 / fc2, ~35 TFLOP/s (on the tiled kernel 6.0 ms, ~29) |
| `k_gemm_bf16_packed<8,4,1>`, RoPE epilogue | 2.9 | 320 | denoise q (cross) / qkv (self), 9.1 us |
| `k_gemm_bf16_packed<4,8,*>` | 4.6 | 125 | prefix LM (T = 113) |
| `k_attn_kv16<8>` | 2.7 | 351 | denoise self / cross attention, 7.7 us (was 10) |
| `k_flash_attn16<8>` | 2.2 | 12 | vision attention, 1024 x 1024 x 12 heads, ~19 TFLOP/s |
| `k_rmsnorm` | 1.6 | 713 | |
| `k_gemm_f32_rows<8,4>` | 1.1 | 73 | action / time MLP (with bias / SiLU / Euler epilogues), prefix K/V reprojection |

The prefix LM row predates the mid-T chunks (now `k_gemm_bf16_mid<8,*,4,1,5>`);
the phase timer puts that switch at -0.2 ms at 1 view.

2772 kernel launches per forward (3847 before the epilogue fusions). Denoise
is 10 Euler steps x 32 expert layers (16 self-, 16 cross-attention) at T = 50:
~1.87 GB of bf16 weight reads per forward. The packed GEMMs reach 115-160
GB/s against a ~240 GB/s read ceiling. They are short (0.9-2.5 MB each) and
read cold weights: the same GEMMs run 35-40% faster when their weights sit in
the 32 MB MALL (`tests/test_kernels --bench-i8-smol` with `BENCH_COPIES=4..12`),
which is also why the int8 expert gains only ~2.3 ms here.

## Kernel choices

- **Packed weights** (`vk_pack_bf16`, `vk_gemm_bf16_packed`). LM, expert and
  `mm_fc` weights are repacked at load into a fragment-major layout. Each
  16 x 16 WMMA B fragment is one contiguous 512 B read, and the tiles of one
  column block are adjacent. Rows go in chunks of 128 (two 128-row passes beat
  one 192-row pass, because the second pass hits the MALL).
- **Prefix LM and `mm_fc` chunks of 65-128 rows** (`vk_gemm_bf16_packed_mid`).
  The packed kernel's block owns 16-32 columns over all rows, so every block
  reads all of X again. These chunks run on GR00T's mid-T GEMM
  ([roofline.md](roofline.md)): a block owns 2 column tiles (4 from 256 tiles
  up, i.e. gate|up), X passes through LDS 64 columns at a time, and each
  tile's 4 waves take the k16 tiles kt = w, w + 4, ... and are added in wave
  order without a K rotation. That is the packed kernel's summation, so the
  outputs are bitwise equal. Chunks of up to 64 rows (8 waves per tile in the
  packed kernel) stay on it. Per 128-row chunk on cold weights (us):

  | shape (N x K) | qkv 1600 x 960 | o 960 x 960 | gate\|up 5120 x 960 | down 960 x 2560 | `mm_fc` 960 x 12288 |
  |---|---:|---:|---:|---:|---:|
  | packed | 24.2 | 17.1 | 74.0 | 39.8 | 203 |
  | mid | 23.1 | 16.8 | 57.6 | 34.3 | 139 |

  qkv and o are too short to gain: 1.8-3 MB of weights per call.
- **Vision GEMMs** (`vk_gemm_packed_wide` with `xo = 1`). The tower's
  weights are packed at load like the LM's. A block of 4 waves owns 32 rows x
  128 columns and each wave 2 x 2 output fragments; X goes through LDS 64
  columns at a time and feeds the four waves, and the weights go from memory
  straight into registers two k16 tiles ahead (the tiled kernel staged both
  operands in LDS). The X fragments come through `lds_v16x` and the weight
  loads swap the lane halves' 16-byte reads, so every operand keeps
  rocWMMA's lane order and the outputs equal the tiled kernel's bit for bit:
  the tower's K (768 / 3072) is not a power of two, so the tiled kernel never
  rotated its K start. 32 x 32 waves were the fastest over a layer at every
  camera count: 408 / 899 / 1362 us for 1 / 2 / 3 cameras against 504 /
  1003 / 1491 on the tiled kernel. The epilogue takes a bias and writes one
  of: f32 with residual (`Y + (acc + b)`, the CPU graph's order), GELU-tanh
  to bf16, or fp16. The tower uses all three and skips the separate bias /
  GELU passes. `VLA_HIP_BLAS` and `VLA_HIP_ATTN_F32` keep the unpacked
  weights on the tiled kernel (`k_gemm_bf16_tiled`, one LDS buffer for these
  shapes).
- **Vision attention** (`vk_flash_attn16`). fp16 Q/K/V straight from the qkv
  GEMM epilogue. Each 64-key tile is staged once per block: K with 16-byte
  copies, V transposed (lanes walk keys, so the 2-byte stores are contiguous),
  in one LDS buffer so three blocks fit per WGP. Q lives in registers, the
  K / P / V^T operands come from LDS through `lds_v16x`, and the row max / sum
  use DPP. 8 waves (128 queries) per block, f32 online softmax with exact
  `expf`. Every operand keeps rocWMMA's lane order, so the output matches the
  rocWMMA kernel it replaced bit for bit.
- **Denoise attention** (`vk_attn_kv16`). A block owns 16 queries of one head;
  its 8 waves take interleaved 16-key tiles of the fp16 K/V caches and merge
  (max, sum, O) through LDS. K comes from global memory as each lane's 8 dims
  plus `v_permlanex16`; V is loaded with 16-byte reads and stored transposed
  into the wave's own LDS tile (the rocWMMA load it replaced issued 32 strided
  2-byte loads per lane and tile). The next tile's K, V and mask go out into
  the other of two register sets before the current tile's math, all loads
  unconditional so no branch forces an early `vmcnt(0)`. Max / sum use DPP,
  and the merge takes one `expf` per (wave, row). Same tile split, operand
  lane order and arithmetic as before: bitwise equal, 1.2-1.6x faster.
- **Expert GEMM epilogues** (T <= 64, `m->fused`). The weights are reordered
  at load so a 16-column tile holds what the following elementwise kernel
  pairs up: gate / up rows interleaved by 8 (`vk_gemm_packed_swiglu` writes
  bf16 `silu(g) * u`), and per 64-dim head the q / k rows of dims 8g..8g+7
  and 32+8g..32+8g+7 together (`vk_gemm_packed_rope` applies
  `k_qkv_store_d`'s RoPE and writes q, K, V and the fp16 K/V copies). The
  sums are the same as the f32 store would hold, the epilogue repeats the
  removed kernel's expressions, and `tests/test_kernels` checks both against
  the unfused path bit for bit (bf16 and int8). Per layer that leaves rmsnorm,
  q(kv) GEMM, attention, o GEMM, rmsnorm, gate / up GEMM, down GEMM.
- **Int8 expert** (`VLA_HIP_EXPERT_I8=1`, same as pi0.5): `vk_quant_pack_i8`
  per-row symmetric weights at load, `vk_gemm_i8_packed` widens them to bf16
  in registers (activations stay bf16), so W8A16. 1.87 -> 0.94 GB per forward,
  -2.2 to -2.3 ms of denoise; gated with the BF16 bar.
- **F32 weights** (action/state/time projections, patch embed) stay in f32
  through `k_gemm_f32_rows` (T <= 256, K <= 1024), whose `vk_gemm_f32_epi`
  variant also applies the bias, bias + SiLU or the Euler update, or the
  128 x 128 `k_gemm_f32` (8 x 8 outputs per thread) for the patch embedding.
  The time embedding of each step sits in the second half of a per-step
  `[chunk][2E]` input buffer set at load.

## Fidelity notes

- The gripper dimension (dim 6) carries most of the residual error at the row
  where the gripper toggles. In rand2v row 6 the CPU gives -0.9637, hipBLAS
  f32 GEMMs give -0.9602, and the WMMA path gave -0.9465 before the fused
  epilogues. The two GPU paths differ from each other by as much as each
  differs from the CPU. The model is steep there, so this reflects input
  sensitivity rather than an engine bug. Watch that dim when changing numerics.
- Adding the bias before the residual (as ggml does) instead of after cut
  rand2v max|d| from 8.4e-3 to 5.2e-3.
- `--gelu-fp16` mimics ggml-cpu's fp16 GELU table. It is off by default; both
  settings pass.

## Tried and dropped

- Split-K across blocks for the T = 50 GEMMs: slower at every denoise shape
  (`VLA_HIP_KSPLIT` keeps it opt-in).
- Deeper weight prefetch (U > 1) in the streaming kernel, NF = 2 for small N.
- Non-temporal weight loads in the prefix's mid-T row blocks, as GR00T N1.7's
  prefix loads them ([roofline.md](roofline.md)): 1 view 35.08 -> 34.90 ms,
  but 2 views 46.81 -> 47.86 ms (prefix 9.80 -> 11.08) and 3 views
  58.36 -> 59.10. Past 128 rows the packed GEMM reads the same weights again
  for the remaining rows right after.
- Warming the MALL with the next expert layer from a low-priority second stream:
  46 -> 52-56 ms. The prefetch blocks take CUs from the GEMMs, and the extra
  graph edges add overhead. Re-tried 2026-10-29 with 1-16 prefetch blocks
  touching one dword per 64 bytes, 1-3 layers ahead: the GEMMs did run 1.3-2x
  faster, but 3 cameras went 64 -> 68-75 ms. In eager mode the GEMM running
  next to the prefetch waits behind its flood of read requests (5 -> 20 us);
  in a graph the executor puts the prefetch node on the queue of the GEMM
  before it, and the next node waits for that queue to drain.
- A 3- or 4-deep register ring of weight / activation fragments per wave in
  the T <= 64 packed GEMM (instead of 2): no faster cold (D = 3) or spills to
  scratch (D = 4, 256 VGPRs). Cold weights are not bound by per-wave load depth.
- RMSNorm folded into the o / down GEMM (N = 480): a grid barrier after the
  stores, then one wave per row reproduces `k_rmsnorm`'s 256-thread reduction
  tree (bitwise). The tail costs ~2.5 us of the ~3.4 us it saves: 3 cameras
  60.8 -> 60.7 ms, not worth a barrier that needs all blocks resident. Doing
  the tail in the last block alone (no barrier) was 20 ms slower overall.
- `k_gemm_f32_rows` with 16 rows per block (fewer W re-reads): slower at every
  shape; the 128 x 128 f32 tile with each thread's rows contiguous (16-byte
  LDS reads): 1.4x slower than rows 16 apart.
- 4-wave vision flash attention: 1.2 ms (1 view) to 4 ms (2 views) slower than 8 waves.
  After the rewrite 4 waves are still 5% slower (492 vs 470 us at 3 views).
- Vision attention variants at 3 views (per call): a double-buffered LDS tile
  (55 KB, two blocks per WGP) 515 us vs 470 us; the lane-half swap in the
  load addresses instead of `v_permlanex16` (twice the LDS bytes) 530 us. The
  kernel is bound by VALU: exact `expf` is ~10 instructions and runs 40 times
  per 64-key tile, next to 32 WMMAs.
- Grouped block order in the tiled GEMM (8 row tiles per group, so resident
  blocks share X and W tiles in L2): at most 3% at the vision shapes. MALL
  traffic is not the limit there; LDS is (busy 77-90% of the kernel).
- The wide vision GEMM with k in order in both lane halves (`xo = 0`, as
  GR00T's tower runs it, where it is 20-25% faster per GEMM than `xo = 1`):
  not bitwise, and on 24 chunks from recorded LIBERO requests (8 requests x 3
  noise seeds, `bench/noise_floor.py`) the arm actions moved twice as far from vla.cpp's (1 - cos
  3.8e-5 vs 1.9e-5, worst max|d| 2.4e-2 vs 1.6e-2), as far as from the tiled
  kernel's.
- Other ways to keep rocWMMA's lane order for X, timed on GR00T's shapes:
  both lane halves reading the same 32 bytes and swapping with `v_cndmask`
  (`lds_v16`) spilled the 64 x 64 waves (qkv 328 vs 116 us); swapping the
  halves' load addresses (no LDS broadcast) was no faster than `lds_v16x` on
  qkv and 1.7x slower on the 1024-wide GEMMs.

- The flash kernels' softmax `expf` as the bare `v_exp_f32` on
  `x * log2(e)` (2026-11-10): 47.5 -> 46.5-46.8 ms with 2 cameras (vision
  16.7 -> 16.0-16.3 ms), but on the recorded LIBERO requests (40 per suite,
  3 noise seeds) libero_10 moved further from vla.cpp (1 - cos 6.9e-5 ->
  1.1e-4, worst max|d| 5.9e-2 -> 1.1e-1) and further from the old build
  than the old build is from vla.cpp (1.6e-4), and libero_spatial had a
  second gripper flip.
- A persistent kernel for the expert's T = 50 GEMMs (`proto/megakernel`
  branch, bitwise): 160 layers of qkv / o / gate|up / down (width 480) in
  6.93 ms as separate launches, 6.30 ms in one launch of 40 resident
  blocks, about 1 us a stage less. The expert's ~2,400 kernels would gain
  2-3 ms if every one of them, norms and attention included, became a stage
  of such a kernel. At N = 480 a call is latency-bound: 5.8 us at K = 480,
  13.4 us for four times the columns.

## Next candidates

- Vision GEMMs (32-36 TFLOP/s on `vk_gemm_packed_wide`): with the weights
  out of LDS, the 4 `v_permlanex16` per X fragment that keep rocWMMA's lane
  order take VALU issue slots next to the WMMAs. X staged in LDS already
  swapped per lane half would need per-half addresses (no broadcast, twice
  the LDS bytes). Bitwise as long as the lane order and the k order stay.
- fc2-style long-K vision GEMMs: in-block split-K (two wave groups on halves of
  each K tile, LDS reduction) to raise arithmetic intensity per LDS load. It
  changes the summation order.
- Vision LayerNorm (25 calls, 1.5 ms at 3 cameras) runs at about DRAM speed;
  a one-wave-per-row kernel has to keep the block reduction order to stay
  bitwise.
- Prefix LM GEMMs (T = 113-241): the 65-128-row chunks run the mid-T GEMM in
  the packed kernel's order (above), 0.12-0.20 ms off the prefix phase in
  the model, a tenth to a third of what the cold-weight table adds up to
  (0.70-0.75 ms per 128-row chunk over the 32 layers). At 2 cameras the last 49
  rows still go through the packed kernel's 8-wave order; one 177-row mid-T
  pass would read the weights once but sums those rows in the 4-wave order,
  so it is not bitwise. qkv and o (1.8-3 MB per call) are latency-bound.
- Cold expert weights: the T = 50 GEMMs would be 35-40% faster from the MALL.
  Getting them there needs a prefetch that does not starve the GEMM running
  next to it (see "Tried and dropped"), e.g. issued from inside the preceding
  kernels at a bounded rate, or a persistent per-layer kernel.

## Runtime switches

| env | effect |
|-----|--------|
| `VLA_HIP_EXPERT_I8=1` | int8 expert GEMM weights (W8A16), gated with the BF16 bar |
| `VLA_HIP_BLOCKING_SYNC=1` | every model: wait for the GPU on an interrupt instead of spinning, one CPU core less while predicting (same outputs; [pi05-comparison.md](pi05-comparison.md#graph-capture)) |
| `VLA_HIP_BLAS=1` | all GEMMs through hipBLAS (reference path) |
| `VLA_HIP_ATTN_F32=1` | f32 attention (hipBLAS strided GEMM + softmax) |
| `VLA_HIP_PACKED_CFG=1..3` | alternate packed-GEMM tile shapes for T <= 64 |
| `VLA_HIP_SMOL_PMID=0` | prefix LM / `mm_fc` chunks of 65-128 rows back on `vk_gemm_bf16_packed` (same outputs) |
| `VLA_HIP_PMID_NTB=1/2/4` | column tiles per block in `vk_gemm_bf16_packed_mid` (default 4 from 256 tiles up, else 2) |
| `VLA_HIP_WIDE_CFG=1..4` | force the vision GEMM's wave tile (`vk_gemm_packed_wide`: 64x64, 64x32, 32x32, 64x16 outputs) |
| `VLA_HIP_TILED_CFG=1..29` | force a tiled-GEMM config (`vk_gemm_bf16_ldw`; 1-4: 64x128, 128x64, 128x128, 64x64; 24-29 use one LDS buffer) |
| `VLA_HIP_ATTN_WAVES=4/8/12` | waves per block in `vk_attn_kv16` |
| `VLA_HIP_FA_WAVES=4` | 4-wave blocks in `vk_flash_attn16` (default 8) |
| `VLA_HIP_KSPLIT=N` | split-K for the T <= 64 unpacked GEMM |
| `VLA_HIP_GEMM_SKINNY=1` | the first-generation skinny WMMA GEMM |
| `VLA_HIP_MID_CFG=1/2` | K chunk of the 65-256-row mid-T GEMM: 1 = 32 k, 2 = 64 k (default 2 for N >= 12288 or K >= 8192, else 1) |
| `VLA_HIP_MID_ROT=0/1` | K-start rotation by column group in the mid-T GEMM (default on when K is a power of two) |
| `VLA_HIP_KROT=0/1` | K-start rotation in `vk_gemm_bf16_ldw` (default on when the weights are unpadded and K >= 2048 is a power of two) |
| `VLA_HIP_ATTN_SPLIT=N` | split S into N parts in `vk_flash_attn_wide` (default: one head and batch 1 split up to ~2 blocks per CU) |
| `VLA_HIP_ATTN_KVT=0` | pi0.5: the attention before `vk_flash_attn_kvt` ([pi05.md](pi05.md)) |
| `VLA_HIP_KVT_BK=16/32`, `VLA_HIP_KVT_WAVES=N`, `VLA_HIP_KVT_SPLIT=N`, `VLA_HIP_KVT_PAIR=1` | `vk_flash_attn_kvt`: key block (default 16), waves per block (default 4), S split (default up to ~36 blocks), and the wave-pair kernel for the unsplit prefix |
| `VLA_HIP_CHUNK=N`, `VLA_HIP_STEPS=N` | bench only: a shorter action chunk (pi0.5) or fewer denoise steps (pi0.5, GR00T N1.7, VLA-JEPA) than the GGUF's |
| `VLA_HIP_VIT_FLASH=0/1` | GR00T N1.7 / VLA-JEPA: the ViT attention on fp16 WMMA (default on for VLA-JEPA, off for GR00T N1.7; not bitwise, [roofline.md](roofline.md#fp16-vit-attention-v030)) |
| `VLA_HIP_GR00T_I8_FFN=1` | with `VLA_HIP_EXPERT_I8=1`: int8 on the DiT's FFN weights only ([gr00t-sonic.md](gr00t-sonic.md)) |
| `VLA_GR00T_EMBODIMENT=NAME\|ID` | GR00T N1.7: the embodiment's projector slot (default `libero_sim`; [gr00t-sonic.md](gr00t-sonic.md)) |
| `VLA_HIP_GR00T_MAX_SEQ=N` | GR00T N1.7 / VLA-JEPA: cap on the prefix buffers' sequence length (default 512; 0 = the GGUF's maximum) |
| `VLA_HIP_GR00T_DUMP=DIR` | GR00T N1.7 / VLA-JEPA: write the stage tensors vla.cpp's dump writes, for a stage-by-stage comparison ([roofline.md](roofline.md)) |

The Python binding's `VLA_HIP_LIB` and `VLA_HIP_SPM` are in [python.md](python.md).

## Reproduce

```bash
make HIP_ARCH=gfx1151 -j$(nproc) vla-hip vla-oracle tests/test_kernels
make HIP_ARCH=gfx1151 test        # kernel unit checks + numeric gate
./bench/bench.sh                  # graph / eager / CPU table above
bench/ab.sh -w 3600 -s smolvla ./vla-hip   # the latency rows as the ledger measures them
# CPU prefix / denoise split: patch the vla.cpp oracle tree once and rebuild
#   git -C $VLA_CPP_DIR am $PWD/tools/vla.cpp-timing-split.patch
#   cmake --build $VLA_CPP_DIR/build-cpu -j && make HIP_ARCH=gfx1151 vla-oracle
./bench/prof.sh tests/data/front  # per-kernel breakdown
VLA_HIP_EXPERT_I8=1 ./vla-hip --gguf $M --inputs tests/data/front --bench 30   # int8 expert
./tests/test_kernels --bench-attn-kv16                  # denoise attention, T = 50, S = 113-291
./tests/test_kernels --bench-i8-smol                    # expert GEMMs bf16 / int8, cold weights
BENCH_COPIES=8 ./tests/test_kernels --bench-i8-smol     # the same with the weights in the MALL
```

Another GPU job on the machine moves these numbers by several ms; check
`lsof /dev/kfd` before and after each run and keep only runs with no other
process.
