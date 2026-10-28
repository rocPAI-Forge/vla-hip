# SmolVLA on gfx1151: design notes and performance ledger

Model: `smolvla-libero.gguf` (vla.cpp / vrfai packaging). Hardware: Strix Halo
(Radeon 8060S, gfx1151, 40 CUs, LPDDR5X, 32 MB MALL), ROCm 7.2.1. CPU baseline is
`vla-oracle` (vla.cpp CPU, 16 threads) on the same inputs.

## Results

All numbers below come from one `bench/bench.sh` run. Times are in ms, batch 1,
and exclude model load. A "view" is one camera image: `front` uses one real
front-camera frame, and `rand2v` uses two random images through the two-camera path.

### End-to-end latency

This is what a caller of `vla_hip_predict` waits for: one HIP graph replay of
vision, prefix and denoise. It is the p50 over 30 runs after 3 warmups.

| case | cameras | GPU (HIP graph) | CPU (vla.cpp, 16 threads) | speedup |
|------|---------|-----------------|---------------------------|---------|
| front  | 1 | **39.8** | 267.7 | **6.7x** |
| rand2v | 2 | **53.0** | 548.4 | **10.3x** |

The CPU figure is the mean of 5 runs. It varies by up to ~15% between sessions
on this machine: `front` has measured 266-316 ms and `rand2v` 499-555 ms. Over
those ranges the speedup is 6.7-7.9x for one camera and 9.4-10.5x for two. The
GPU varies by about 1-2 ms.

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
| vision (SigLIP) | 9.7 (24%) | 135.6 (51%) | 14.0x | 18.4 (34%) | 342.4 (62%) | 18.6x |
| prefix (LM over image + text + state) | 7.1 (17%) | 32.3 (12%) | 4.6x | 10.8 (20%) | 67.7 (12%) | 6.3x |
| denoise (10 flow-matching steps) | 23.9 (59%) | 99.7 (37%) | 4.2x | 25.6 (47%) | 138.1 (25%) | 5.4x |
| **sum of phases** | **40.7** | **267.6** | 6.6x | **54.7** | **548.2** | 10.0x |
| graph launch saving | -0.9 | | | -1.7 | | |
| **end-to-end (HIP graph)** | **39.8** | | **6.7x** | **53.0** | | **10.3x** |

How to read it:

- **Vision** is compute bound and grows with the number of cameras: about
  9-10 ms per camera on GPU and 140-210 ms per camera on CPU. It is the
  largest phase on CPU and gets the largest speedup, 14-19x.
- **Prefix** grows with the token count: each camera adds 64 image tokens, so
  1 camera gives 113 tokens and 2 cameras give 177. Both sides scale the same
  way, so the speedup stays at about 5-6x.
- **Denoise** is the largest phase on GPU but gets the smallest speedup,
  4.2-5.4x. It barely depends on the cameras, because they only lengthen the
  KV cache it attends to. It is bound by weight bandwidth: about 1.87 GB of
  bf16 expert weights per forward. With a ~240 GB/s read ceiling the floor is
  about 8 ms, so this phase has the most headroom left.
- Adding a camera costs the GPU about 13 ms and the CPU about 280 ms. The
  speedup therefore rises with the camera count.

Numeric gate (`tests/run_gate.sh`, 7 real action dims, 50 x 7 chunk, vs CPU
`ref.f32`): bar is cos >= 0.9999 and max|d| <= 3e-2.

| case | cos | max abs delta | mean abs delta |
|------|-----|---------------|----------------|
| front  | 0.9999987 | 2.2e-3 | 4.3e-4 |
| rand2v | 0.9999989 | 5.2e-3 | 3.4e-4 |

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
| eager (reference) | 140 | 191 | 2.02x |
| torch.compile reduce-overhead | 109 | 66.4 | 1.57x |
| torch.compile max-autotune | 77.7 | 71.9 | 1.12x |
| vla-hip, HIP graph, LeRobot's 48-token prompt | **69.4** (75.3 before the vision attention / GEMM work) | | |

| phase, ms | vision | prefix | denoise | total |
|-----------|-------:|-------:|--------:|------:|
| VLA-HWBench, Halo, eager | 40.8 | 10.9 | 87.5 | 140 |
| vla-hip, eager with phase events | 28.5 | 13.9 | 26.6 | 70.2 |

- On this chip vla-hip is 12% faster than torch.compile; it tied (75.3 ms)
  before the vision attention and GEMM work. Thor's best (66.4 ms) is 4%
  faster. Vision is still the weakest phase: for 3 cameras it is only 1.43x
  faster than PyTorch eager. Its tiled GEMMs run at about 27 TFLOP/s against
  the ~46 TFLOP/s that WMMA sustains, with LDS busy for most of each GEMM.
  (pi0.5's vision is 5.5x faster than LeRobot's, but LeRobot runs that tower
  in FP32.)
- The prefix / denoise boundary differs between the two: vla-hip reprojects
  the prefix K/V for the cross-attention layers once, in the prefix phase, and
  LeRobot does it in every denoise step. Compare vision and the totals only.
- The prompt is LeRobot's padded length, 48 tokens (the 11 `rand2v` ids
  tiled): the same time as at 11 tokens (69.4 ms both), since the prefix stays
  in the same GEMM tiles. vla-hip's timer leaves out CPU preprocessing (0.7 ms
  in VLA-HWBench's Halo run).

vla-hip: 2026-10-28 on `6dee57a`, no other process on `/dev/kfd`, p50 of 50
graph replays (69.3 and 69.4 ms in two runs; 68.6–69.4 ms at 11 tokens across
the day; 75.3 ms on `821a2fc`); phases from 30 eager runs. The third camera is
a copy of the first `rand2v` image.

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

## Where the time goes (1 view, rocprofv3, `bench/prof.sh`)

| kernel | ms/run | calls | note |
|--------|--------|-------|------|
| `k_gemm_bf16_packed<8,4,1>` | 12.3 | 1281 | denoise expert GEMMs, ~10 us each |
| `k_gemm_bf16_tiled<64,64,32,16,64,0>` | 4.2 | 36 | vision qkv / o / fc1, one LDS buffer |
| `k_gemm_bf16_tiled<128,128,64,32,64,0>` | 2.1 | 12 | vision fc2 (K = 3072); with the row above ~28 TFLOP/s |
| `k_attn_kv16<8>` | 3.5 | 351 | denoise self/cross attention |
| `k_gemm_bf16_packed<4,8,*>` | 4.5 | 125 | prefix LM (T = 113) |
| `k_flash_attn16<8>` | 2.1 | 12 | vision attention, 1024 x 1024 x 12 heads, ~19 TFLOP/s |
| `k_rmsnorm` | 1.6 | 713 | |

Denoise is 10 Euler steps x 16 expert layers at T = 50 and is weight-streaming
bound: ~1.87 GB of bf16 weight reads per forward. Packed GEMMs reach 112-150
GB/s against a ~240 GB/s measured read ceiling, and each one pays ~2.25 us of
fixed cost.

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
- **Denoise attention** (`vk_attn_kv16`). Split-KV over fp16 K/V caches read
  directly from global memory. 8 waves merged through LDS.
- **F32 weights** (action/state/time projections, patch embed) stay in f32
  through `k_gemm_f32_rows` (T <= 256, K <= 1024) or the 64 x 64 `k_gemm_f32`.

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
  graph edges add overhead.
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
- Fewer, larger denoise kernels: the ~2.25 us fixed cost x ~1300 GEMMs is ~3 ms.
  Merging q/k/v-style sibling GEMMs that share an input, or a persistent
  per-layer kernel, would cut it.
- RMSNorm (713 calls, 1.6 ms) folded into the following packed GEMM's
  activation load.

## Runtime switches

| env | effect |
|-----|--------|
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
```
