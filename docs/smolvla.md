# SmolVLA on gfx1151: design notes and performance ledger

Model: `smolvla-libero.gguf` (vla.cpp / vrfai packaging). Hardware: Strix Halo
(Radeon 8060S, gfx1151, 40 CUs, LPDDR5X, 32 MB MALL), ROCm 7.2.1. CPU baseline is
`vla-oracle` (vla.cpp CPU, 16 threads) on the same inputs.

## Results

Times are in ms, batch 1, and exclude model load. The phase breakdown comes
from one `bench/bench.sh` run on `39332b5`, before the tiled GEMM epilogue fix
(end to end 36.2 / 48.8 ms then). A "view" is one camera image: `front` uses one real
front-camera frame, and `rand2v` uses two random images through the two-camera path.

### End-to-end latency

This is what a caller of `vla_hip_predict` waits for: one HIP graph replay of
vision, prefix and denoise. It is the p50 over 30 runs after 3 warmups.

| case | cameras | GPU (HIP graph) | GPU, int8 expert | CPU (vla.cpp, 16 threads) | speedup |
|------|---------|-----------------|------------------|---------------------------|---------|
| front  | 1 | **36.1** | 33.8 | 267.7 | **7.4x** |
| rand2v | 2 | **48.1** | 45.7 | 548.4 | **11.4x** |

The int8 column is the opt-in `VLA_HIP_EXPERT_I8=1` (W8A16 expert GEMMs, same
gate bar; see the gate table below); the speedup column is the BF16 default.
The CPU figure is the mean of 5 runs. It varies by up to ~15% between sessions
on this machine: `front` has measured 266-316 ms and `rand2v` 499-555 ms. Over
those ranges the speedup is 7.4-8.8x for one camera and 10.4-11.5x for two.
GPU: 2026-10-31 on `e799277`, p50 of 30 replays with no other process on
`/dev/kfd` and the GPU idle for 15 s before each run (median of 3 runs; they
agree within 0.1 ms).

### Phase breakdown

How each side is split:

- **GPU.** A graph replay is a single submission and cannot be timed per
  phase, so the GPU columns come from an eager run with events at the phase
  boundaries. Their sum is the eager total. The graph total is lower by the
  per-kernel launch overhead that graph replay removes.
- **CPU.** The split uses `VLA_TIMING_SPLIT=1` on a vla.cpp build with
  `tools/vla.cpp-timing-split.patch` applied. That runs the same cached graph
  as two node ranges with a timestamp between them. The actions stay bitwise
  identical to `ref.f32`, and the total matches the unsplit run within noise.
  vla.cpp's own `TimingDetail::PHASE` is not used: it rebuilds and reallocates
  the graph on every call and drops the language padding, and it measured
  about 4x slower than the default path.
- **Phase boundaries** are the same on both sides. Prefix covers the VLM layers
  and the reprojection of the prefix K/V for the cross-attention layers.
  Denoise is the 10 flow-matching steps.

| phase | GPU, 1 cam | CPU, 1 cam | speedup | GPU, 2 cams | CPU, 2 cams | speedup |
|-------|-----------:|-----------:|--------:|------------:|------------:|--------:|
| vision (SigLIP) | 9.6 (26%) | 135.6 (51%) | 14.1x | 18.6 (38%) | 342.4 (62%) | 18.4x |
| prefix (LM over image + text + state) | 6.8 (18%) | 32.3 (12%) | 4.8x | 9.7 (20%) | 67.7 (12%) | 7.0x |
| denoise (10 flow-matching steps) | 20.3 (55%) | 99.7 (37%) | 4.9x | 20.8 (42%) | 138.1 (25%) | 6.6x |
| **sum of phases** | **36.8** | **267.6** | 7.3x | **49.1** | **548.2** | 11.2x |
| graph launch saving | -0.6 | | | -0.3 | | |
| **end-to-end (HIP graph)** | **36.2** | | **7.4x** | **48.8** | | **11.2x** |

With the int8 expert the denoise phase is 18.1 ms (1 camera) and 18.6 ms (2
cameras); vision and prefix do not change.

How to read it:

- **Vision** is compute bound and grows with the number of cameras: about
  9-10 ms per camera on GPU and 140-210 ms per camera on CPU. It is the
  largest phase on CPU and gets the largest speedup, 14-19x.
- **Prefix** grows with the token count: each camera adds 64 image tokens, so
  1 camera gives 113 tokens and 2 cameras give 177. Both sides scale the same
  way, so the speedup stays at about 5-6x.
- **Denoise** is the largest phase on GPU but gets the smallest speedup,
  4.9-6.6x. It barely depends on the cameras, because they only lengthen the
  KV cache it attends to. It streams about 1.87 GB of bf16 expert weights per
  forward; with a ~240 GB/s read ceiling the floor is about 8 ms. The T = 50
  GEMMs stay well short of it (cold weights; see "Where the time goes"), so
  this phase still has the most headroom.
- Adding a camera costs the GPU about 12 ms and the CPU about 280 ms. The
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
| eager (reference) | 140 | 191 | 2.30x |
| torch.compile reduce-overhead | 109 | 66.4 | 1.79x |
| torch.compile max-autotune | 77.7 | 71.9 | 1.28x |
| vla-hip, HIP graph, LeRobot's 48-token prompt | **60.8** (int8 expert 58.6) | | |

| phase, ms | vision | prefix | denoise | total |
|-----------|-------:|-------:|--------:|------:|
| VLA-HWBench, Halo, eager | 40.8 | 10.9 | 87.5 | 140 |
| vla-hip, eager with phase events | 28.1 | 12.3 | 21.2 | 61.6 |
| vla-hip, same, int8 expert | 28.1 | 12.3 | 18.9 | 59.3 |

- On this chip vla-hip is 28% faster than torch.compile and now also beats
  VLA-HWBench's best Thor number (66.4 ms) by 9% (13% with the int8 expert).
  Vision is still the weakest phase: for 3 cameras it is only 1.45x faster
  than PyTorch eager. Its tiled GEMMs run at about 27 TFLOP/s against the
  ~46 TFLOP/s that WMMA sustains, with LDS busy for most of each GEMM.
  (pi0.5's vision is 5.5x faster than LeRobot's, but LeRobot runs that tower
  in FP32.)
- The prefix / denoise boundary differs between the two: vla-hip reprojects
  the prefix K/V for the cross-attention layers once, in the prefix phase, and
  LeRobot does it in every denoise step. Compare vision and the totals only.
- The prompt is LeRobot's padded length, 48 tokens (the 11 `rand2v` ids
  tiled): the same time as at 11 tokens (60.8 ms both), since the prefix stays
  in the same GEMM tiles. vla-hip's timer leaves out CPU preprocessing (0.7 ms
  in VLA-HWBench's Halo run).

vla-hip: 2026-10-29 on `39332b5`, p50 of 50 graph replays, each run kept only
if no other process had `/dev/kfd` open from start to end (min of 3 such runs;
they agree within 0.1 ms); phases from 20 eager runs. The third camera is a
copy of the first `rand2v` image. The same protocol puts the previous build,
`6dee57a`, at 65.6 ms: the 69.4 ms recorded for it on 2026-10-28 was taken
without the per-run check while other GPU jobs came and went on this machine,
so the like-for-like gain of the 2026-10-29 work is 65.6 -> 60.8 ms (-7%),
58.6 ms with the int8 expert (-11%).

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
differ by a median 5.7e-3 (max|Δ|). The failures move with the noise: of the
72 initial states that failed in the four vla-hip runs, 48 failed once.
Tomato sauce (task 5) is the hard task in every run, vla.cpp's included
(9-12 of 20), with a third of all failures. Int8 expert weights cost nothing
measurable.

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

Rows from the denoise round on were measured with the clean-run check
(2026-10-29); the previous build measures 39.8 / 53.0 the same way, as
recorded above it. The epilogue rows (2026-10-31) also idle the GPU for 15 s
before each run; the build before measures 36.3 / 48.8 that way.

## Where the time goes (1 view, rocprofv3, `bench/prof.sh`)

| kernel | ms/run | calls | note |
|--------|--------|-------|------|
| `k_gemm_bf16_packed<8,4,1>`, f32 out | 5.1 | 641 | denoise o / down GEMMs (N = 480), 8 us each |
| `k_gemm_bf16_packed<8,4,1>`, SwiGLU epilogue | 4.7 | 320 | denoise gate / up (N = 2560), 14.6 us |
| `k_gemm_bf16_tiled<64,64,32,16,64,0>` | 4.3 | 36 | vision qkv / o / fc1, one LDS buffer |
| `k_gemm_bf16_packed<8,4,1>`, RoPE epilogue | 2.9 | 320 | denoise q (cross) / qkv (self), 9.1 us |
| `k_gemm_bf16_packed<4,8,*>` | 4.6 | 125 | prefix LM (T = 113) |
| `k_attn_kv16<8>` | 2.7 | 351 | denoise self / cross attention, 7.7 us (was 10) |
| `k_flash_attn16<8>` | 2.2 | 12 | vision attention, 1024 x 1024 x 12 heads, ~19 TFLOP/s |
| `k_gemm_bf16_tiled<128,128,64,32,64,0>` | 2.1 | 12 | vision fc2 (K = 3072); with the vision row above ~28 TFLOP/s |
| `k_rmsnorm` | 1.6 | 713 | |
| `k_gemm_f32_rows<8,4>` | 1.1 | 73 | action / time MLP (with bias / SiLU / Euler epilogues), prefix K/V reprojection |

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
- **Tiled GEMM** (`k_gemm_bf16_tiled`). LDS double buffer by default; the
  SmolVLA tower uses the one-buffer variant (`DB = 0`: half the LDS, so more
  blocks per WGP, for one extra barrier per K step), which is 13-17% faster
  there. Tiles per shape: qkv and fc1 96 x 128 from T = 2048, 64 x 64 / BK 64
  below; o 64 x 64 / BK 64; fc2 (K = 3072, N = 768) 128 x 128 / BK 64 at
  T = 1024 and 64 x 128 / BK 64 above, because with that long K and narrow N
  the block count sets the time. The epilogue takes a bias and writes one of: f32 with residual
  (`Y + (acc + b)`, the CPU graph's order), GELU-tanh to bf16, or fp16. The
  vision tower uses all three and skips the separate bias / GELU passes.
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

## Next candidates

- Vision GEMM main loop (about 27 TFLOP/s): LDS is the limit. With the old
  64 x 64 / 32 x 16 tiles it was busy for 77-90% of each GEMM, about 40% of
  that counted as bank-conflict cycles (`SQC_LDS_IDX_ACTIVE`,
  `SQC_LDS_BANK_CONFLICT`). Wave tiles that reuse each LDS operand for more
  WMMAs need registers that cost blocks per WGP at T = 1024-3072. Bitwise as
  long as the k order stays.
- fc2-style long-K vision GEMMs: in-block split-K (two wave groups on halves of
  each K tile, LDS reduction) to raise arithmetic intensity per LDS load. It
  changes the summation order.
- Vision LayerNorm (25 calls, 1.5 ms at 3 cameras) runs at about DRAM speed;
  a one-wave-per-row kernel has to keep the block reduction order to stay
  bitwise.
- Prefix LM GEMMs (T = 113-241: 8.8 ms at 3 cameras, 16-18 TFLOP/s): the
  packed T > 64 kernel streams the activations once per 16-32 columns. The
  tiled GEMM is ~2 ms faster at 3 cameras but sums k in a different order; a
  tiled kernel that keeps the packed kernel's 4 interleaved k-residue sums
  (4 accumulators per output tile, added in wave order) would stay bitwise.
- Cold expert weights: the T = 50 GEMMs would be 35-40% faster from the MALL.
  Getting them there needs a prefetch that does not starve the GEMM running
  next to it (see "Tried and dropped"), e.g. issued from inside the preceding
  kernels at a bounded rate, or a persistent per-layer kernel.

## Runtime switches

| env | effect |
|-----|--------|
| `VLA_HIP_EXPERT_I8=1` | int8 expert GEMM weights (W8A16), gated with the BF16 bar |
| `VLA_HIP_BLAS=1` | all GEMMs through hipBLAS (reference path) |
| `VLA_HIP_ATTN_F32=1` | f32 attention (hipBLAS strided GEMM + softmax) |
| `VLA_HIP_PACKED_CFG=1..3` | alternate packed-GEMM tile shapes for T <= 64 |
| `VLA_HIP_TILED_CFG=1..29` | force a tiled-GEMM config (`vk_gemm_bf16_ldw`; 1-4: 64x128, 128x64, 128x128, 64x64; 24-29 use one LDS buffer) |
| `VLA_HIP_ATTN_WAVES=4/8/12` | waves per block in `vk_attn_kv16` |
| `VLA_HIP_FA_WAVES=4` | 4-wave blocks in `vk_flash_attn16` (default 8) |
| `VLA_HIP_KSPLIT=N` | split-K for the T <= 64 unpacked GEMM |
| `VLA_HIP_GEMM_SKINNY=1` | the first-generation skinny WMMA GEMM |

## Reproduce

```bash
make HIP_ARCH=gfx1151 -j$(nproc) vla-hip vla-oracle tests/test_kernels
make HIP_ARCH=gfx1151 test        # kernel unit checks + numeric gate
./bench/bench.sh                  # graph / eager / CPU table above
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
