# AMD HIP optimization reference (RDNA 3 / 3.5 first, CDNA notes)

Distilled from ROCm docs, AMD blogs, LLVM sources and third-party
measurements (October 2026), checked against vla-hip.c measurements on
gfx1151 where marked **[ours]**. Labels: **[off]** official AMD / ROCm / LLVM,
**[meas]** third-party measurement, **[unv]** not confirmed.

## Contents

1. Hardware facts that change code
2. Memory access
3. LDS
4. Occupancy and registers
5. WMMA on gfx11
6. Scheduling, waits, dual issue
7. GEMM
8. Attention
9. Fusion, launches, graphs
10. APU memory (gfx1151)
11. Profiling and ISA
12. CDNA differences
13. Tried in vla-hip.c (what did not help)
14. Links

## 1. Hardware facts that change code

- 40 CUs = 20 WGPs; 2 SIMD32 per CU; max 16 waves / SIMD; wave32 only in HIP
  on RDNA (`-mwavefrontsize64` unsupported) [off].
- VGPR file 1536 / SIMD (the gfx1100/1151 "1.5×" file), granule 24, ≤ 256 per
  wave [off: LLVM AMDGPUUsage `FeatureGFX11FullVGPRs`]. Build for
  `--offload-arch=gfx1151`, never `gfx11-generic` (caps VGPRs to the smallest
  gfx11 part) [off].
- LDS 128 KiB per WGP, **≤ 64 KiB per workgroup** (static `__shared__` above
  64 KiB is a compile error) [off, ours].
- L2 2 MiB; MALL (Infinity Cache) 32 MiB, ~1 TB/s, cliff above 32 MiB [off,
  meas, ours].
- DRAM LPDDR5X-8000 × 256 bit = 256 GB/s theoretical, 235–240 GB/s streaming
  reads [ours].
- WMMA BF16 / F16 / IU8: 512 FLOP / clk / CU. 59.4 TFLOP/s at 2.9 GHz on paper;
  48–50 TFLOP/s measured because the sustained clock is ~2.44 GHz [ours].
- **Power limit** ~117 W package (shared with the CPU; Framework Desktop
  120 W sustained / 140 W boost [meas]). Under dense GEMM the clock settles at
  ~2.25 GHz [ours].
- No FP8 / BF8, no TF32, no MFMA "Matrix Cores"; WMMA runs on the SIMD
  itself [off: HIP hardware_features]. FP8 WMMA starts with gfx12.
- FP32 atomics work on coarse-grained memory only; on fine-grained memory
  they may silently do nothing [off: gpu-atomics doc].

## 2. Memory access

- One wave instruction with 16 B / lane = 512 B = 4 × 128 B lines; use
  `global_load_b128` (vector types on 16 B-aligned pointers) [off: AMD RDNA
  FP16 GEMM blog, vectorised loads 72 → 43 ms at 8192³].
- Uniform base in SGPRs + VGPR offset saves VGPRs and VALU address math; keep
  wave-uniform values uniform (`__builtin_amdgcn_readfirstlane`) [meas: seb-v].
- Buffer loads with a resource descriptor return 0 out of bounds, removing
  edge branches: `__builtin_amdgcn_make_buffer_rsrc(p, 0, bytes, 0x31004000)` +
  `__builtin_amdgcn_raw_buffer_load_b128` [off: AMD blog; flags word for
  RDNA3/4 only].
- Writes: aim for 16 B contiguous per lane / 256 B per wave [off: GPUOpen
  RDNA guide]; avoid scattered 2-byte stores.
- Power-of-two row strides (K = 2048, 16384) alias DRAM channels: pad rows
  (+64 elements) or stagger the K start per block [ours].
- Loops `for (i = tid; i < N; i += NT)` have a `tid`-dependent trip count and
  are not unrolled: one load in flight per iteration. Use a constant
  `u < N / NT` loop with loads into a register array [ours].

## 3. LDS

- 32 banks × 4 B per 64 KiB half [meas: Chips and Cheese]; ~7.4 TB/s with
  conflict-free `ds_load_b128` [ours].
- Pad rows (+4 dwords for b128 reads) or XOR-swizzle columns to break
  conflicts [meas: seb-v; CK practice].
- Transposed stores (`s[d * LD + r]`): map lanes `r`-fastest so 16 lanes write
  32 contiguous bytes; `d`-fastest was an 8-way conflict [ours].
- When both WMMA lane halves read the same address, LDS broadcasts it; giving
  them different addresses costs the broadcast [ours].
- Bank-conflict counters on gfx11: `SQC_LDS_BANK_CONFLICT` /
  `SQC_LDS_IDX_ACTIVE`, plus `SQ_WAIT_INST_LDS` [off: rocprofiler-sdk gfx11
  counter defs].
- `-mcumode` (CU mode) is used in AMD's gfx1151 GEMM blog [off], but it was
  slower for every vla-hip kernel (GEMM 2.93 → 3.42 ms) [ours]. Measure.

## 4. Occupancy and registers

- Waves / SIMD = min(16, ⌊1536 / roundup(VGPR, 24)⌋, LDS limit, workgroup
  limit), VGPRs rounded up to a multiple of 24: ≤ 96 VGPR → 16, 128 → 10,
  192 → 8, 256 → 5. The `Occupancy [waves/SIMD]` remark is authoritative (it
  also applies the LDS limit: 56 KB / block gave 2 waves / SIMD).
- GEMMs on RDNA3 run fine at 2–6 waves / SIMD with big register tiles; AMD's
  40.6 TFLOP/s FP16 GEMM uses ~250 VGPRs at 2 waves / SIMD [off].
- `__launch_bounds__(threads, min_waves_per_EU)`: the second argument is
  waves per EU, not CUDA's blocks per SM [off: HIP C++ language extensions;
  the HIP performance guide's comment is wrong]. Without launch bounds the
  compiler assumes 1024 threads and caps at 96 VGPRs → spills [meas: seb-v].
- `ScratchSize > 0` is always a red flag. HIP `uint4` / `float4` arrays
  (`HIP_vector_type`) can land in scratch; use `ext_vector_type` [ours].

## 5. WMMA on gfx11

- Builtins: `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32(a, b, c)`,
  `_f16_16x16x16_f16_w32(a, b, c, opsel)`, `_bf16_16x16x16_bf16_w32`,
  `_i32_16x16x16_iu8_w32(sa, a, sb, b, c, clamp)`, `_iu4` [off: RDNA3 WMMA
  builtins handbook].
- Layout: lane `l` holds row (A) / column (B) `l % 16`, 16 k values; lanes
  16–31 **replicate** lanes 0–15. f32 C/D: element `g` of lane `l` is row
  `2g + l/16`, column `l % 16` [off: handbook, GPUOpen WMMA on RDNA3]. gfx12
  drops the replication: do not reuse gfx11 load code there.
- f16 / bf16 accumulators cost the same 8 VGPRs as f32 (opsel halves); keep
  f32 accumulation for robot-critical numerics.
- Register budget: per 16×16 output tile 8 VGPRs C; per operand 8 VGPRs.
  4×2 tiles per wave = 64 acc + 48 operand VGPRs.
- Hazards: a WMMA reading the previous WMMA's D as A/B gets a `v_nop`; a
  dependent C chain stalls. Round-robin over ≥ 2–4 independent accumulators
  [off: LLVM GCNHazardRecognizer].
- Upper lanes' k order changes rounding (hardware sums odd rows from lanes
  16–31): to stay bitwise identical to rocWMMA, load both halves from one
  address and swap in registers for `lane >= 16` [ours].
- `__builtin_amdgcn_s_setprio(1)` around WMMA bursts [off: AMD blog] —
  within noise for vla-hip's tiled GEMM [ours].
- rocWMMA docs list gfx1100–1103, not gfx1151; it builds and works on
  gfx1151 in ROCm 7.2 [ours]. From LDS its `load_matrix_sync` costs 4
  `ds_swizzle` per fragment on gfx11; from global it is the better path [ours].
- AMD's gfx1151 FP16 GEMM progression at 8192³ [off]: naive 335 ms → LDS
  tiling 88 → vector loads 43 → double buffer 31 → final 27 ms (40.6 TFLOP/s,
  68% of 59.4, 1.04× hipBLASLt).

## 6. Scheduling, waits, dual issue

- Counters: `vmcnt` (vector loads), `vscnt` (stores, separate since gfx10),
  `lgkmcnt` (LDS / scalar / messages), `expcnt` [unv detail]. A
  `global_load` followed by `s_waitcnt vmcnt(0)` in the same iteration means
  the prefetch is defeated.
- Double-buffered LDS: global → registers (next tile) while computing the
  current LDS tile, one barrier per K step [off: AMD blog, 43 → 31 ms].
- `sched_barrier` / `sched_group_barrier` only as a last resort [off: LLVM];
  no effect in vla-hip once scratch was gone [ours].
- VOPD (`v_dual_*`): two VALU ops per instruction in wave32, only 2-source
  ops (`v_dual_fmac_f32` yes, 3-input FMA no), source VGPR banks (`vgpr % 4`)
  must differ, one even and one odd dst [meas: Chips and Cheese, seb-v]. The
  compiler emits it unreliably; matters for FP32 VALU kernels (softmax,
  norms, RoPE), not WMMA GEMMs. Check with `grep -c v_dual_`.
- ~5-cycle ALU latency: a wave needs ≥ 5 independent ops in flight or more
  waves [meas].

## 7. GEMM

- Large M (prefix / vision): 64–128 × 64–128 block tiles, 32×32 or 64×32
  wave tiles, BK 32–64, K-contiguous padded LDS rows, double buffer. In
  vla-hip the best configs per shape were 128×128 / 64×32 waves (wide N),
  64×64 BK 64 (N ≤ 4352), 64×64 BK 64 / 32×32 waves for K = 16384; bigger
  tiles (128×256, 256×128) were slower [ours].
- Small M (denoise, T ≈ 50): DRAM-bound (AI ≈ M FLOP/B, ridge ~200 FLOP/B);
  stream weights once per call, prepack fragment-major at load; split-K only
  when tiles < 2–4 × CUs [off/derived; ours: packed path at 71–95% of DRAM].
- Group-M block swizzle helps when an operand exceeds L2 [off: CK
  `BlockToCTileMap_M00_N0_M01Adapt`].
- Working sets ≤ ~24–28 MiB re-read every step can live in MALL (~1 TB/s).
- hipBLAS / hipBLASLt are not a ceiling on gfx1151: ROCm 7.2 hipBLAS picked
  non-WMMA Tensile kernels (`MT64x32x8`, ~5× slower) for vla-hip shapes
  [ours]; library quality varies by ROCm release [meas]. Tuning flow:
  `HIPBLASLT_LOG_MASK=32`, `hipblaslt-bench`, `HIPBLASLT_TUNING_OVERRIDE_FILE`
  [off].
- CK has gfx11 WMMA device ops (`DeviceGemmWmma_CShuffle`), far behind its
  MFMA coverage [off/unv per release].
- Benchmark with random operands: constant data reads ~25% faster because
  it draws less power [ours].

## 8. Attention

- Libraries on RDNA3: aotriton (PyTorch SDPA; lists gfx1151), ROCm
  flash-attention Triton backend (`FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`);
  the CK backend is CDNA-only [meas/off]. llama.cpp's rocWMMA FA regresses on
  gfx1151 at long context [meas].
- Hand-written: Q 16 rows per wave, S in f32 accumulators, online softmax in
  the D layout (a row's 16 columns are 16 lanes of one half: reduce with DPP
  `row_xmask` 1, 2, 4, 8 — `__shfl_xor` compiles to `ds_bpermute` [ours]).
- P·V needs P in A layout: one LDS round trip per key block; store V
  transposed in LDS so B operands are contiguous [ours].
- Short denoise SDPA (50 queries × few hundred keys) is latency bound:
  flash-decoding style split over keys + combine. The key-tile size and
  split count fix the summation order (numerics) [ours].
- exp: `v_exp_f32` is base 2; folding log2(e) into the scale saves a multiply
  but changes bits versus `expf`.

## 9. Fusion, launches, graphs

- ≥ 1.7 µs per kernel on gfx1151 even in a hipGraph [ours]. Fuse norm into
  the next GEMM's A load, bias / activation / residual into epilogues, RoPE
  into the QKV store, the Euler update into the last GEMM [off/derived].
- Capture the per-step sequence once (`hipStreamBeginCapture` →
  `hipGraphInstantiate` → `hipGraphLaunch`); pass step scalars through device
  buffers, not kernel args. No host sync or D→H copies inside the loop.
- Persistent kernels with grid barriers: no cooperative-launch guarantee
  under MES [unv]; prefer graphs.

## 10. APU memory (gfx1151)

- `hipMalloc` uses the BIOS UMA carve-out; for more, raise GTT
  (`ttm.pages_limit`, `amdgpu.gttsize`) [meas].
- Coarse-grained (`hipMalloc`) is cached in L2 / MALL; fine-grained
  (`hipHostMalloc`, coherent managed) is slow and breaks FP atomics [off].
  Host-pointer buffers missed the MALL in OpenCL tests [meas]. Keep weights,
  KV and activations in `hipMalloc`.
- `hipMemset` on the null stream is not ordered with a non-blocking stream:
  sync after it [ours].
- CPU memory traffic during predict steals from the same 256 GB/s.

## 11. Profiling and ISA

```bash
rocprofv3 --kernel-trace --stats --output-format csv -d prof -o run -- ./app
rocprofv3 --sys-trace --output-format pftrace -d prof -- ./app      # Perfetto
sudo amd-smi set --gpu 0 --perf-level STABLE_STD   # needed for counters on gfx11
rocprofv3-avail info --pmc
rocprofv3 --pmc SQ_WAVES SQ_BUSY_CYCLES SQ_INSTS_VALU SQ_INSTS_LDS -- ./app
rocprofv3 --pmc SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE -- ./app
rocprofv3 --att -d att -- ./app     # thread trace; view in rocprof-compute-viewer
hipcc -O3 --offload-arch=gfx1151 --save-temps -Rpass-analysis=kernel-resource-usage -c k.hip
```

- `kernel_trace.csv` has grid size, LDS, VGPR per dispatch: split one kernel's
  time by grid to separate call sites [ours].
- `__amd_rocclr_fillBufferAligned` in a profile is `hipMemset` (load-time
  zeroing here), not predict work [ours].
- Clock / power: `hwmon/*/freq1_input` (Hz), `power1_input` (µW) under the
  amdgpu device, sample at 10 Hz [ours].
- Counter groups may not co-schedule; one or two counters per pass.

## 12. CDNA differences (gfx90a / gfx942)

| | gfx1151 | gfx942 (MI300X) |
|-|---------|-----------------|
| wave | 32 | 64 (`warpSize` is runtime; never hardcode) |
| matrix | WMMA on SIMD, replicated operands | MFMA on matrix cores, AGPR accumulators, 512 regs / lane (VGPR + AGPR) |
| BF16 shapes | 16×16×16 | `mfma_f32_32x32x8bf16_1k` (32 cyc), `16x16x16bf16_1k` (16 cyc) |
| FP8 | no | yes (`mfma_f32_16x16x32_fp8_fp8`) |
| peak BF16 | ~49 TFLOP/s measured | 1307 TFLOP/s |
| LDS | 64 KiB / workgroup, 128 KiB / WGP | 64 KiB / CU (gfx950: 160 KiB) |
| caches | 2 MiB L2, 32 MiB MALL | 4 MiB L2 per XCD, 256 MiB Infinity Cache |
| DRAM | 256 GB/s | 5.3 TB/s |

- Separate fragment code per family; check layouts with
  `amd_matrix_instruction_calculator`.
- MFMA co-execution: VALU (softmax exp) overlaps in-flight MFMA.
- MI300X: consecutive workgroups round-robin over 8 XCDs with private L2;
  swizzle so neighbouring tiles share an XCD [off].
- On CDNA, CK / hipBLASLt / aotriton are well tuned: use them as the baseline.

## 13. Tried in vla-hip.c on gfx1151 (did not help)

| Idea | Result |
|------|--------|
| `-mcumode` | all GEMM / attention kernels 5–17% slower |
| `s_setprio(1)` around WMMA | within noise |
| lane-half swap via per-lane LDS addresses | 1.1–1.7× slower (loses broadcast) |
| direct 16 B operand loads from global (vs rocWMMA) | 307 → 338 µs |
| 128×256 / 256×128 GEMM tiles, BK 64 at 128×128 | slower / > 64 KiB LDS |
| `sched_barrier` around the prefetch | no effect |
| LDS row pad 16 / 24 | slower |
| fully unrolled flash K/V staging with loads above the barrier | prefix attention slower |
| hipBLAS / hipBLASLt default heuristics | 4–6× slower than tuned WMMA kernels |

## 14. Links

Official:
- GPU specs table: https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
- HIP hardware features: https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hardware_features.html
- HIP performance guidelines: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html
- HIP C++ extensions (`__launch_bounds__`): https://rocm.docs.amd.com/projects/HIP/en/latest/reference/cpp_language_extensions.html
- Unified memory: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/unified_memory.html
- Atomics vs memory type: https://rocm.docs.amd.com/en/docs-6.4.2/reference/gpu-atomics-operation.html
- RDNA3 WMMA builtins: https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-wmma-builtins.html
- CDNA3 MFMA builtins: https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cdna/cdna3-dense-mfma-builtins.html
- AMD blog "Optimizing FP16 GEMM on AMD RDNA" (gfx1151, 40.6 TFLOP/s): https://rocm.blogs.amd.com/
- CDNA matrix cores: https://rocm.blogs.amd.com/software-tools-optimization/matrix-cores-cdna/README.html
- CDNA register pressure: https://rocm.blogs.amd.com/software-tools-optimization/register-pressure/README.html
- MI300X workload tuning: https://rocm.docs.amd.com/en/latest/how-to/tuning-guides/mi300x/workload.html
- rocprofv3: https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html
- hipBLASLt: https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/
- rocWMMA: https://rocm.docs.amd.com/projects/rocWMMA/en/latest/
- LLVM AMDGPU usage: https://llvm.org/docs/AMDGPUUsage.html
- LLVM hazard recognizer: https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/GCNHazardRecognizer.cpp
- GPUOpen WMMA on RDNA3: https://gpuopen.com/learn/wmma_on_rdna3/
- GPUOpen RDNA performance guide: https://gpuopen.com/learn/rdna-performance-guide/

GitHub:
- https://github.com/ROCm/rocWMMA, https://github.com/ROCm/composable_kernel,
  https://github.com/ROCm/hipBLASLt, https://github.com/ROCm/aotriton,
  https://github.com/ROCm/flash-attention, https://github.com/ggml-org/llama.cpp,
  https://github.com/ROCm/amd_matrix_instruction_calculator,
  https://github.com/ROCm/rocprof-compute-viewer,
  https://github.com/kyuz0/amd-strix-halo-toolboxes

Third party:
- seb-v RDNA3 SGEMM deep dive: https://seb-v.github.io/optimization/update/2025/01/20/Fast-GPU-Matrix-multiplication.html
- Chips and Cheese RDNA3 microbenchmarks: https://chipsandcheese.com/p/microbenchmarking-amds-rdna-3-graphics-architecture
- Chips and Cheese Strix Halo overview: https://chipsandcheese.com/p/amds-chiplet-apu-an-overview-of-strix-halo
- Strix Halo community ledger: https://llm-tracker.info/_TOORG/Strix-Halo
