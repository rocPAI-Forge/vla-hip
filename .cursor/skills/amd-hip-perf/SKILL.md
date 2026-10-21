---
name: amd-hip-perf
description: Roofline-driven performance analysis and HIP kernel optimization for AMD GPUs, tuned on gfx1151 (Strix Halo, RDNA 3.5, wave32, WMMA) with CDNA notes. Use when profiling or speeding up HIP kernels, GEMM / flash attention / WMMA / rocWMMA code, reading AMDGPU ISA, checking VGPR / scratch / occupancy / LDS usage, building a roofline for a new model, or when the user mentions ROCm performance, rocprofv3, gfx1151, gfx11, MFMA, or Strix Halo.
---

# AMD HIP performance (gfx1151 first)

Measured ceilings and per-model rooflines live in the project, not in this
skill: `bench/roofline/` (vla-hip.c) or the copies in [scripts/](scripts/).
Hardware numbers: [gfx1151.md](gfx1151.md). Source-backed rules and links from
ROCm docs, AMD blogs and GitHub: [reference.md](reference.md).

## Workflow

```
- [ ] 1. Ceilings: run hw_probe (or reuse gfx1151.json if same machine)
- [ ] 2. Roofline: per-op FLOPs / bytes / floor for the model
- [ ] 3. Profile: per-kernel time and launch count (rocprofv3)
- [ ] 4. Pick the op with the largest (measured - floor) gap
- [ ] 5. Kernel report: VGPR / scratch / occupancy / LDS + ISA instruction mix
- [ ] 6. Fix one thing; verify bitwise (or gate) and re-measure the kernel
- [ ] 7. Re-run roofline + e2e; log the step in the perf ledger
```

**1. Ceilings.** `hipcc -O3 --offload-arch=gfx1151 -o /tmp/hw_probe scripts/hw_probe.hip && /tmp/hw_probe --json > gfx1151.json`.
Measures DRAM / MALL / L2 read, write, copy, LDS, WMMA BF16 / F16 / IU8, FP32 FMA,
launch overhead. Re-measure after driver / ROCm / power-profile changes.

**2. Roofline.** `python3 scripts/roofline.py MODEL.gguf --hw gfx1151.json --measure tests/test_kernels --e2e-ms N --kernels LAUNCHES --svg out.svg`.
Add a `build_<arch>()` for each new model. An op is compute-bound above the
ridge (~200 FLOP/B vs DRAM, ~46 vs MALL on gfx1151).

**3. Profile.** `rocprofv3 --kernel-trace --stats -d OUT -o run --output-format csv -- ./app ...`
then sum `*kernel_stats.csv` per run. Always record **launches per run**: on
gfx1151 every kernel costs ≥1.7 µs even inside a hipGraph.

**5. Kernel report.** `scripts/kernel_report.sh SRC.hip 'MangledNameRegex' gfx1151 -- -Iinclude ...`
prints resource usage and counts of ds_* / global_* / scratch_* / v_wmma /
s_waitcnt per kernel. Read the hot loop in the `.s` when counts look wrong.

**6. Verify.** Compare outputs with `cmp` against the pre-change build first;
bitwise-identical changes need no numeric review. If not bitwise, run the
project's numeric gate and say so explicitly in the commit.

## Red flags in a kernel report (each cost 10–50% in practice)

| Symptom | Cause | Fix |
|---------|-------|-----|
| `ScratchSize > 0` with VGPRs well under 256 | arrays of HIP `uint4` / `float4` (`HIP_vector_type`, a union) not promoted to registers | use `ext_vector_type` (`typedef unsigned v4u __attribute__((ext_vector_type(4)))`) for register arrays |
| `global_load` immediately followed by `s_waitcnt vmcnt(0)` in the loop | prefetch defeated (scratch round trip, or scheduler sank the loads) | remove scratch first; then `__builtin_amdgcn_sched_barrier(0)` if still sunk |
| many `ds_swizzle_b32` next to `ds_load_b128` | rocWMMA `load_matrix_sync` from LDS on gfx11 (8 elems / lane + 4 swizzles) | load the 16 operand elements per lane directly (2× `ds_load_b128`, both lane halves read the same address) — see WMMA section |
| many `ds_load_u16` | WMMA operand strided in LDS (e.g. V as row-major B) | store it transposed in LDS so each lane reads 16 contiguous elements |
| `ds_bpermute_b32` in reductions | `__shfl_xor` | DPP: `__builtin_amdgcn_mov_dpp(v, 0x160 | mask, 0xf, 0xf, false)` (row_xmask, mask < 16) |
| Occupancy 1–2 waves/SIMD on a latency-bound kernel | VGPR > 128 or LDS > ~40 KB/block | shrink tiles, move operands from LDS to registers or vice versa, split work |
| Rate halves at K = 2048 / 16384 | power-of-two row strides alias DRAM channels | pad rows (+64 elements) or stagger the K start per block |
| only 1–3 `global_load` in a staging loop that should issue 8–32 | `for (i = tid; i < N; i += NT)` has a `tid`-dependent trip count, so it is not unrolled and each iteration waits on its own load | loop over a constant `u < N / NT` with `idx = tid + u * NT`, loads into a register array, then the stores |
| LDS transposed store (`s[d * LD + r]`) slow | lanes walk `d` fastest: 2-byte stores 4 rows apart land on the same banks (8-way) | map lanes key/row-fastest (`r = idx % BK`, `d = idx / BK * 4`) so 16 lanes store 32 contiguous bytes |

Do **not** replace rocWMMA loads from *global* memory with two 16-byte loads
per lane: it doubles VMEM instructions and was slower (307 → 338 µs).
Do **not** fold the lane-half swap into per-lane LDS addresses (upper lanes
read `p+8` first) to save the `v_cndmask`: the two halves then stop sharing
addresses, LDS loses the broadcast and the GEMM got 1.1–1.7× slower.

## WMMA on gfx11 (RDNA3 / 3.5), wave32

- One shape: 16×16×16; `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32(a, b, c)`
  with `a, b` = 16 halves (`v16h` / `v16s`), `c` = `v8f`. Also `f16_16x16x16_f16`
  (f16 accumulate, same speed) and `i32_16x16x16_iu8` (same rate as BF16 on gfx1151).
- Operands: lane `l` holds row (A) / column (B) `l & 15`, 16 consecutive k;
  lanes 16–31 must carry the same data. Accumulator: element `e` of lane `l`
  is row `2e + (l >> 4)`, column `l & 15`.
- The hardware computes the odd output rows from lanes 16–31, so the k
  order inside those lanes changes rounding. rocWMMA's swizzle leaves lanes
  16–31 with k 8..15 then 0..7; to stay bitwise identical to rocWMMA load
  both halves from the same address and swap them in registers for `lane >= 16`.
- One WMMA per SIMD every ~32 clocks at peak: ~49 TFLOP/s on 40 CUs at ~2.45 GHz.
  Budget ≤ ~2 LDS instructions per WMMA in GEMM inner loops.

## gfx1151 numbers to remember

WMMA BF16 ~48–50 TFLOP/s; DRAM read ~240 GB/s (LPDDR5X-8000, 256 bit);
MALL (≤32 MB working set) ~1.0 TB/s; L2 (≤2 MB) ~4 TB/s; LDS ~7.4 TB/s;
launch ≥1.7 µs/kernel; `multiProcessorCount` reports 20 (WGPs), not 40 CUs;
no FP8 WMMA; clock under sustained load varies ~5% (compare back-to-back).

**Power cap.** ~2.44 GHz until package power reaches ~117 W, then ~2.25 GHz
(read `freq1_input` / `power1_input` in the amdgpu `hwmon` dir at 10 Hz while
benchmarking). WMMA on register operands alone stays at ~46.6 TFLOP/s; the
watts go to data movement. So:
- benchmark GEMMs with **random** operands: constant fills (`0x3c00`) ran the
  same kernel 25% faster (2.57 vs 3.24 ms) than real-valued data;
- a kernel that is faster in isolation can be flat end to end when the
  neighbouring kernels drop clock; for compute-bound phases count bytes moved
  (LDS + L2 + DRAM), not just issue slots.

## Project pitfalls (vla-hip.c and siblings)

- `make -j` builds only the default target: rebuild test / bench binaries
  explicitly (`make HIP_ARCH=gfx1151 vla-hip tests/test_kernels`) before benchmarking.
- p50 under graph replay drifts with clock; judge small changes by rocprofv3
  kernel totals, large ones by e2e p50 over 2–3 runs.
- Tile-config changes keep bitwise output only when the k accumulation
  order does not depend on the tile (no per-block K rotation).
- Flash attention: the key-tile size (online-softmax rescale points) and the
  split-S count fix the summation order; changing either is a numerics
  change. Staging, operand loads and lane mapping are free.
- hipBLAS / hipBLASLt on gfx1151 (ROCm 7.2) can pick non-WMMA Tensile
  kernels (`MT64x32x8`, ~5× slower); never assume the vendor library is the
  ceiling — measure it.
- Fusion that only removes a launch is still worth ~1.7 µs × calls; fusing a
  residual add into the following row-norm keeps bitwise output when each
  thread keeps the same columns and the block reduction is unchanged.
