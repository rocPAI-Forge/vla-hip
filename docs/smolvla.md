# SmolVLA on gfx1151: design notes and performance ledger

Model: `smolvla-libero.gguf` (vla.cpp / vrfai packaging). Hardware: Strix Halo
(Radeon 8060S, gfx1151, 40 CUs, LPDDR5X, 32 MB MALL), ROCm 7.2.1. CPU baseline is
`vla-oracle` (vla.cpp CPU, 16 threads) on the same inputs.

## Results

`bench/bench.sh` (p50 over 30 runs, HIP graph; phases from an eager run):

| case | views | HIP graph | vision | prefix | denoise | CPU | speedup |
|------|-------|-----------|--------|--------|---------|-----|---------|
| front  | 1 | 45.2 ms | 16.1 | 6.6  | 23.7 | 265.5 ms | 5.9x |
| rand2v | 2 | 62.0 ms | 28.9 | 10.6 | 24.9 | 548.5 ms | 8.8x |

Numeric gate (`tests/run_gate.sh`, 7 real action dims, 50 x 7 chunk, vs CPU
`ref.f32`): bar is cos >= 0.9999 and max|d| <= 3e-2.

| case | cos | max abs delta | mean abs delta |
|------|-----|---------------|----------------|
| front  | 0.9999987 | 2.2e-3 | 4.3e-4 |
| rand2v | 0.9999989 | 5.2e-3 | 3.4e-4 |

Graph replay and eager execution are bitwise identical (no atomics, fixed
reduction orders), and the gate checks that on every case.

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

## Where the time goes (1 view, rocprofv3, `bench/prof.sh`)

| kernel | ms/run | calls | note |
|--------|--------|-------|------|
| `k_gemm_bf16_packed<8,4,1>` | 12.9 | 1281 | denoise expert GEMMs, ~10 us each |
| `k_gemm_bf16_tiled<128,128>` | 6.8 | 36 | vision qkv / o / fc1, ~21 TFLOP/s |
| `k_gemm_bf16_tiled<64,64>` | 4.3 | 12 | vision fc2 (K = 3072), ~14 TFLOP/s |
| `k_attn_kv16<8>` | 3.5 | 351 | denoise self/cross attention |
| `k_flash_attn16<8>` | 3.5 | 12 | vision attention, 1024 x 1024 x 12 heads |
| `k_gemm_bf16_packed<4,8,*>` | 4.4 | 125 | prefix LM (T = 113) |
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
- **Tiled GEMM** (`k_gemm_bf16_tiled`). 8 waves, BK = 32, LDS double buffer.
  Uses 128 x 128 tiles for T >= 512 and 64 x 64 when K >= 2048. The epilogue
  takes a bias and writes one of: f32 with residual (`Y + (acc + b)`, the CPU
  graph's order), GELU-tanh to bf16, or fp16. The vision tower uses all three
  and skips the separate bias / GELU passes.
- **Vision attention** (`vk_flash_attn16`). fp16 Q/K/V straight from the qkv
  GEMM epilogue, 64-key tiles staged with 16-byte loads and double buffered.
  8 waves (128 queries) per block. f32 online softmax with exact `expf`.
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

## Next candidates

- fc2-style long-K vision GEMMs: in-block split-K (two wave groups on halves of
  each K tile, LDS reduction) to raise arithmetic intensity per LDS load.
  Expect about 1.5 ms per view.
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
| `VLA_HIP_TILED_CFG=1..4` | force a tiled-GEMM tile shape (64x128, 128x64, 128x128, 64x64) |
| `VLA_HIP_ATTN_WAVES=4/8/12` | waves per block in `vk_attn_kv16` |
| `VLA_HIP_FA_WAVES=4` | 4-wave blocks in `vk_flash_attn16` (default 8) |
| `VLA_HIP_KSPLIT=N` | split-K for the T <= 64 unpacked GEMM |
| `VLA_HIP_GEMM_SKINNY=1` | the first-generation skinny WMMA GEMM |

## Reproduce

```bash
make HIP_ARCH=gfx1151 -j$(nproc) vla-hip vla-oracle tests/test_kernels
make HIP_ARCH=gfx1151 test        # kernel unit checks + numeric gate
./bench/bench.sh                  # graph / eager / CPU table above
./bench/prof.sh tests/data/front  # per-kernel breakdown
```
