# Roofline model for gfx1151 (Strix Halo)

Measured ceilings, the per-model roofline tool, and what they say about the
current SmolVLA and pi05 graphs and the planned GR00T N1.7 port. Use this
before optimizing a new model: it
tells you which ops are compute-bound, which are bandwidth-bound, and how far
each is from its floor.

## Tools

```bash
# 1. Measure the ceilings of this GPU (writes the JSON roofline.py reads)
hipcc -O3 --offload-arch=gfx1151 -o /tmp/hw_probe bench/roofline/hw_probe.hip
/tmp/hw_probe              # human-readable
/tmp/hw_probe --json > bench/roofline/gfx1151.json

# 2. Per-op roofline of a model, from its GGUF metadata
make HIP_ARCH=gfx1151 tests/test_kernels
python3 bench/roofline/roofline.py MODEL.gguf --views 2 \
    --measure tests/test_kernels --e2e-ms 145 --svg docs/img/MODEL_roofline.svg
```

`roofline.py` builds the GEMM and attention list from GGUF keys (one
`build_<arch>()` per architecture; add one per new model). For each op it
prints FLOPs, minimum bytes, arithmetic intensity (AI), whether the op is
compute- or memory-bound, and its floor time. `--measure` times each GEMM
shape through `tests/test_kernels`: `--bench-shape` (tiled path, prefix rows
padded by 64) for T > 64, `--bench-packed` (weight streaming, cache-cold) for
denoise shapes. Elementwise ops are left out of the floor; `--kernels N` adds
N × launch cost.

## Measured ceilings (`bench/roofline/gfx1151.json`)

| Ceiling | Measured | Theoretical / note |
|---------|----------|--------------------|
| WMMA BF16 → f32 | 48–50 TFLOP/s | 40 CU × 512 FLOP/clk × ~2.4–2.5 GHz sustained (2.9 GHz max) |
| WMMA BF16, random operands, 2 s sustained | 46.6 TFLOP/s | register-only; not power-capped by itself |
| WMMA F16 → f32 / F16 → f16 | 48–50 TFLOP/s | f16 accumulate is not faster on gfx11 |
| WMMA IU8 → i32 | 49–51 TOP/s | same rate as BF16: INT8 only saves bytes |
| FP32 FMA (VALU) | 16.8 TFLOP/s | 25.6 with perfect VOPD dual issue |
| DRAM read | 238–240 GB/s | LPDDR5X-8000 × 256 bit = 256 GB/s |
| DRAM write / copy | 220 / 211 GB/s | copy counts read + write bytes |
| MALL (4–32 MB working set) | ~1.04 TB/s | 32 MB Infinity Cache; cliff above 32 MB |
| L2 (≤ 1–2 MB working set) | ~4.3 TB/s | 2 MB L2 |
| LDS | 7.4 TB/s | ds_read_b128, conflict-free |
| Kernel launch (graph or stream) | 1.72 µs | back-to-back empty kernels; graphs remove host cost, not this |

Ridge point (WMMA peak / DRAM): **~200 FLOP/byte**. With weights in MALL
the ridge drops to ~46 FLOP/byte.

Reported `multiProcessorCount` is 20: in WGP mode HIP reports WGPs (2 CUs
each). There is no FP8 WMMA on gfx1151.

## pi05 (2 views, 50 tokens, 10 steps): 145 ms measured (133 with int8 expert), 87 ms floor

![pi05 roofline](img/pi05_roofline.svg)

GEMM columns from `--bench-shape` / `--bench-packed` with random operands
(see "Power" below for why constant operands read ~25% faster).

| Phase | Floor ms | Measured GEMMs ms | Bound | GEMM efficiency |
|-------|---------:|------------------:|-------|-----------------|
| vision (SigLIP 27L, 512 tokens) | 9.7 | 16.5 | compute | 23–30 TFLOP/s (47–62%) |
| prefix (Gemma-2B 18L, T=562) | 46.6 | 74.1 | compute / power | 28–35 TFLOP/s (57–71%) |
| denoise (expert 18L × 10, T=50) | 30.6 (int8: ~17) | 31.8 (int8: 19.4) | DRAM | 75–90% of 235 GB/s; int8 also compute-limited at T=50 (see [pi05.md](pi05.md#int8-expert-weights-opt-in-vla_hip_expert_i81)) |
| attention (all phases) | 3.3 | ~12 (profile) | mixed | latency-bound |
| launch (~2,330 kernels) | 4.1 | | | |

`--measure` times plain f32-output GEMMs at the GGUF shapes, so it overstates
two prefix / vision ops relative to the model: gate\|up runs with the fused
GeGLU epilogue and 96×256 tiles (41.9 ms in the profile), and fc2 runs
K-padded to 4352 on the tiled path (~5 ms).

End to end is at 60% of the floor (87 ms) and 57% with the launch floor added.
Before the roofline pass it was 219 ms; the fixes it led to are in the pi05
ledger. Where the remaining gap is:

1. **Prefix and vision GEMMs, ~32 ms over floor.** With random data the
   package holds ~2.1–2.4 GHz at its ~117 W cap and plain WMMA sustains ~46
   TFLOP/s; the prefix GEMMs reach 31–35 of that. Removing the MMAs from the
   down GEMM left 54% of its time (LDS traffic plus VALU, which shares the
   SIMD with WMMA), and the two barely overlap. Reading each WMMA operand at
   half the LDS bytes (`lds_v16x`) took 8% off; the rest is the operand
   fetch / store path per k step.
2. **Attention, ~9 ms over floor.** The LM / expert kernel reads fp16 K and a
   pre-transposed V^T written by the RoPE kernel; two waves share 16 query
   rows and each accumulates half of D=256. The prefix call is still ~4× its
   WMMA bound (16-key tiles, two barriers each).
3. **Denoise GEMMs, ~4 ms over floor.** Already near DRAM bandwidth; only
   fewer bytes (INT8 weights, out of scope for v0) would move it.
4. **Elementwise and launch, ~8 ms.** ~2,330 kernels per inference × 1.75 µs
   ≈ 4 ms is pure launch floor (`bench/prof.sh` prints `kernel launches/run`);
   only fusion removes it.

### Power: the dense prefix is power-capped

`hwmon` (`freq1_input`, `power1_input` under the amdgpu device) sampled at
10 Hz during `--bench`: the GPU holds ~2.44 GHz until package power reaches
~117 W, then settles at ~2.25 GHz while the prefix GEMMs run. Two
consequences:

- WMMA on register operands does not hit the limit by itself
  (`wmma_bf16_rand_sustained` = 46.6 TFLOP/s, ~2 s of random-bit operands).
  The power goes into moving data: the same tiled GEMM with constant operands
  runs 2.57 ms on the gate/up shape, with random operands 3.24 ms.
- Always benchmark GEMMs with random data (`tests/test_kernels` does), and
  compare kernel variants back to back: a faster kernel that moves the same
  bytes can end up at the same end-to-end time because the clock drops (the
  K=16384 config change is 1.83 → 1.41 ms in isolation, within noise end to
  end).

### What the roofline pass found (all bitwise identical outputs)

| Finding | Fix | Effect |
|---------|-----|--------|
| `uint4` (HIP_vector_type) prefetch arrays were placed in scratch: the loop waited on every global load, then round-tripped it through scratch | `ext_vector_type(4)` registers | tiled GEMM 21 → 27 TFLOP/s |
| rocWMMA `load_matrix_sync` from LDS on gfx11 = 1 `ds_load_b128` + 4 `ds_swizzle_b32` per fragment; LDS issue bound | two `ds_load_b128` per lane (upper lanes swap halves to keep rocWMMA's k order) | 27 → 30–32 TFLOP/s; pi05 219 → 186 ms |
| flash attention: V as a row-major B operand = 16 strided `ds_load_u16`; softmax `__shfl_xor` = `ds_bpermute` | V transposed in LDS, direct operand loads, DPP `row_xmask` reductions, vectorised split combine | attention 27 → 20 ms |
| one tile config for all padded / vision shapes | 64×64 BK 64 for N ≤ 2048 and vision, 64×64 for N ≤ 4096; 64×64 BK 64 with 32×32 waves for K=16384 | −3 ms pi05, −2.4 ms SmolVLA 1 view |
| flash attention staging loops had `tid`-dependent trip counts (one load in flight); K/V staged d-fastest = 8-way bank conflict on the transposed V store | Q staging in batches of 8 constant-index loads; K/V staged key-fastest | prefix attention 311 → 288 µs, denoise 55 → ~48 µs |
| 16 launches per denoise layer | residual gated-add fused into adaRMS with bf16 output; RoPE cos/sin table + one q/k/v store | ~1,000 fewer launches, RoPE 3.6 → 1.2 ms |

Tried and reverted: direct 32-byte operand loads from *global* memory in the
untiled WMMA kernel (2× VMEM instructions; 307 → 338 µs), LDS row pad 16/24,
an explicit `sched_barrier` around the prefetch (no effect once scratch was gone),
the WMMA lane-half swap via per-lane LDS addresses instead of `v_cndmask`
(breaks the LDS broadcast between the two lane halves: 1.1–1.7× slower),
128×256 / 256×128 tiles for gate/up (slower).

## SmolVLA (2 views, 48 tokens, 10 steps): 48.8 ms measured, 32 ms floor

![smolvla roofline](img/smolvla_roofline.svg)

Every SmolVLA phase except vision is memory-bound (AI 40–130 FLOP/byte), and
the model is small enough that launch count and per-kernel latency dominate:
the figure was drawn at 53.0 ms with 4,189 kernels per inference × 1.75 µs ≈
7 ms of launch floor (floor 24 ms + 7 ms launch = 58% of roofline). The
2026-10-29 epilogue fusions cut that to 2,901 kernels (≈ 5 ms) and the time to
48.8 ms (66% of roofline); the figure itself was not regenerated.
The prefix GEMMs (T=177) run at 17–26% of roof. The roofline tool times them
through the generic tiled / packed paths, not the exact SmolVLA kernels, so
treat SmolVLA "measured" columns as indicative.

## GR00T N1.7 (2 views, 148 tokens, 40 actions, 4 steps): port planned, 50 ms floor

![gr00t n1.7 roofline](img/gr00tn1d7_roofline.svg)

Model: `vrfai/gr00tn1d7-libero-gguf` (`libero_object`, BF16, 5.86 GiB, arch
`gr00t_n1_7`), run as vla.cpp's `src/models/gr00tn1d7.cpp` does: a Qwen3-VL
vision tower (24 layers, 1024 wide, 256 px views, 64 tokens per view after the
2x2 merge, deepstack taps at layers 5 / 11 / 17), 16 Qwen3-VL LM layers (2048
wide, 16 q / 8 kv heads x 128, interleaved multi-section RoPE, per-head q / k
RMSNorm), 4 VL self-attention layers, then a 32-layer AlternateVLDiT (1536
wide, 32 heads x 48) for each of 4 flow steps over 1 state + 40 action
tokens. The adaLN modulation of every (step, layer) and the cross-attention
K/V are computed once per inference. 148 tokens is the LIBERO chat template
with 2 images and a task string.

| part | weights (BF16) | floor | GEMMs, current kernels | bound |
|------|---------------:|------:|------------------------:|-------|
| vision (24 ViT layers + 4 mergers, 2 views) | 769 MiB | 8.1 ms | 14.4 ms | compute (ViT GEMMs at 34-57% of WMMA) |
| prefix (16 LM layers, 4 VL self-attention layers, DiT cross K/V) | 2.1 GiB | 11.1 ms | 14.7 ms | weights at T = 148 (62-93% of roof) |
| denoise (4 steps x 32 DiT layers) | 1.55 GiB, read every step | 31.1 ms | 33.5 ms | DRAM (87-95% of roof) |
| **total** | | **50.3 ms** | **62.6 ms** | |

`python3 bench/roofline/roofline.py <gguf> --views 2 --measure tests/test_kernels`
(GEMMs only; attention and elementwise ops add a few ms). With these kernels
a straight port would land near 70 ms in BF16; int8 DiT weights (W8A16, as
the other two models) would take about 16 ms off the denoise phase.

For reference, on the same work: VLA-HWBench measured the authors' PyTorch on
this chip at 297 ms eager and 258 ms with torch.compile (vision 99.5 ms,
prefill 49.8 ms, 24.2 ms per step, horizon 16), and FlashRT on a Jetson AGX
Thor at 80.7 / 60.9 / 45.6 ms (FP16 / FP8 / NVFP4). vla.cpp on this CPU (16
threads) takes 528 ms (vision 213 ms).

What the port needs beyond the kernels SmolVLA and pi0.5 already use:
2D RoPE for the vision tower and a GELU-erf GEMM epilogue for the mergers;
the LM's interleaved multi-section RoPE fused with the per-head q / k RMSNorm,
causal GQA attention at head dim 128, and the deepstack adds after LM layers
0-2; DiT attention at head dim 48 (41 queries over 20 text, 128 image or 41
action keys) and the adaLN modulate (`LN(x) * (1 + scale) + shift`); the
embodiment state / action encoders and decoder as short f32 GEMMs (vla.cpp
widens those weights to f32). The DiT GEMMs are T = 41, so the packed
weight-streaming path and its fused epilogues carry over from SmolVLA.

Gate plan: `vla-oracle` (vla.cpp CPU) on the same images, tokens, state and
noise; compare the 40 x 7 LIBERO action dims (cos, max|delta|), the gripper
by sign as for pi0.5, and graph == eager bitwise.

## Reading the numbers

- `floor` is `max(FLOPs / WMMA peak, bytes / DRAM bandwidth)` per op, with bytes
  = weights + inputs + outputs read or written once. It ignores re-reads, so
  it is a lower bound, not a target.
- A compute-bound op at 40–50% of peak is a kernel problem (tiling, LDS
  traffic, instruction issue), not a memory problem.
- A memory-bound op near 90% of DRAM bandwidth can only get faster by moving
  fewer bytes: fusion, MALL residency (< 32 MB working set), or narrower types.
- Clock varies by ~5% under sustained load (WMMA measured 47.9–49.7 TFLOP/s
  across runs) and drops further at the ~117 W package limit; compare
  optimizations with back-to-back runs.
