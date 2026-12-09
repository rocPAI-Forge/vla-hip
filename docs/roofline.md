# Roofline model for gfx1151 (Strix Halo)

Measured ceilings, the per-model roofline tool, and what they say about the
current SmolVLA, pi05, GR00T N1.7 and VLA-JEPA graphs (the GR00T and
VLA-JEPA sections are also their performance ledgers). Use this before
optimizing a new model: it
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

# 3. The end-to-end latency for --e2e-ms (sets smolvla, pi05, gr00t, vlajepa)
bench/ab.sh -w 3600 -s gr00t ./vla-hip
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

## pi05 (2 views, 50 tokens, 10 steps): 130.0 ms measured (117.3 with int8 expert), 87 ms floor

![pi05 roofline](img/pi05_roofline.svg)

GEMM columns from `--bench-shape` / `--bench-packed` with random operands
(see "Power" below for why constant operands read ~25% faster).

| Phase | Floor ms | Measured GEMMs ms | Bound | GEMM efficiency |
|-------|---------:|------------------:|-------|-----------------|
| vision (SigLIP 27L, 512 tokens) | 9.7 | 12.5 (engine) | compute | ~34 TFLOP/s (72%) on `vk_gemm_packed_wide`; 16.5 / 23–30 on the tiled kernel |
| prefix (Gemma-2B 18L, T=562) | 46.6 | 74.1 | compute / power | 28–35 TFLOP/s (57–71%) |
| denoise (expert 18L × 10, T=50) | 30.6 (int8: ~17) | 31.8 (int8: 19.4) | DRAM | 75–90% of 235 GB/s; int8 also compute-limited at T=50 (see [pi05.md](pi05.md#int8-expert-weights-opt-in-vla_hip_expert_i81)) |
| attention (all phases) | 3.3 | ~12 (profile) | mixed | latency-bound |
| launch (~1,890 kernels) | 3.3 | | | |

`--measure` times plain f32-output GEMMs at the GGUF shapes, so it overstates
two prefix / vision ops relative to the model: gate\|up runs with the fused
GeGLU epilogue and 96×256 tiles (41.9 ms in the profile), and fc2 runs
K-padded to 4352 on the tiled path (~5 ms).

End to end (130.0 ms, idle runs; see [pi05.md](pi05.md)) is at 67% of the
floor (87 ms), 69% with the launch floor added. Before the roofline pass it
was 219 ms; the fixes it led to are in the pi05 ledger. Where the remaining
gap is:

1. **Prefix and vision GEMMs, ~30 ms over floor.** With random data the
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
4. **Elementwise and launch, ~7 ms.** ~1,890 kernels per inference × 1.75 µs
   ≈ 3.3 ms is pure launch floor (`bench/prof.sh` prints `kernel launches/run`);
   only fusion removes it. v0.2.5 folded the expert's GeGLU and RoPE into its
   GEMMs, 360 kernels fewer.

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

## SmolVLA (2 views, 48 tokens, 10 steps): 46.8 ms measured, 32 ms floor

![smolvla roofline](img/smolvla_roofline.svg)

Every SmolVLA phase except vision is memory-bound (AI 40–130 FLOP/byte), and
the model is small enough that launch count and per-kernel latency dominate:
the figure was drawn at 53.0 ms with 4,189 kernels per inference × 1.75 µs ≈
7 ms of launch floor (floor 24 ms + 7 ms launch = 58% of roofline). The
2026-10-29 epilogue fusions cut that to 2,901 kernels (≈ 5 ms) and the time to
48.8 ms (66% of roofline), and the wide vision GEMM (2026-10-31) to 47.1 ms
(68%); the mid-T prefix chunks (2026-11-02) took about 0.2 ms more in an
alternating A/B; the sessions of all four models measured 47.3 ms on
2026-11-05, 47.2 ms on v0.2.2's code (2026-11-08) and 46.8 ms on v0.2.4's
(2026-11-09). The figure was not regenerated. "Measured" is the 2-camera
ledger figure (`rand2v`, 11 tokens); the floor assumes 48.
The prefix GEMMs (T=177) run at 17–26% of roof. The roofline tool times them
through the generic tiled / packed paths, not the exact SmolVLA kernels, so
treat SmolVLA "measured" columns as indicative.

## GR00T N1.7 (2 views, 148 tokens, 40 actions, 4 steps): 69.0 ms measured (53.5 with int8 DiT), 50 ms floor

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

| part | weights (BF16) | floor | GEMMs, plan | measured, BF16 / int8 DiT | bound |
|------|---------------:|------:|------------:|--------------------------:|-------|
| vision (24 ViT layers + 4 mergers, 2 views) | 769 MiB | 8.1 ms | 14.4 ms | 14.8 ms | compute (ViT GEMMs ~71% of WMMA; f32 attention 2.9 ms) |
| prefix (16 LM layers, 4 VL self-attention layers, DiT cross K/V) | 2.1 GiB | 11.1 ms | 14.7 ms | 15.3 ms | weights and X staging (mid-T GEMMs at 130-190 GB/s) |
| denoise (4 steps x 32 DiT layers) | 1.55 GiB, read every step | 31.1 ms | 33.5 ms | 38.3 / 22.5 ms | DRAM (packed GEMMs at 191-209 GB/s) |
| **total** | | **50.3 ms** | **62.6 ms** | **69.0 / 53.5 ms** | |

Floor and plan: `python3 bench/roofline/roofline.py <gguf> --views 2 --measure
tests/test_kernels` (GEMMs only; the plan column timed the prefix shapes on
warm, row-padded weights). Measured: phases from `vla-hip --phase` (eager),
total from the HIP graph (runs with no other `/dev/kfd` user, p50 of 30
iterations, median of 3 runs, 15 s idle before each run: `bench/ab.sh -s
gr00t`). With 1 view (82
tokens): 60.1 / 44.0 ms (2026-11-11, v0.3.1). Rechecked on 2026-11-12 at
`bbca9b4` in the four-model session (`outputs/ab/v0.3.1-20261112.log`): 60.0 /
44.0 ms with 1 view, 69.3 / 53.6 with 2.

### Against vla.cpp's CPU engine and its ROCm backend

vla-hip: `bench/ab.sh` on 2026-11-09 at `fafd229` (v0.2.6's code), all four
models in one session against v0.2.5 (HIP graph p50, median of 3; phases eager with
`--phase`). vla.cpp: `bench/vlacpp.sh` on 2026-11-09 at `47685d4` (CPU
engine `vla-oracle --bench 5`, 16 threads; ROCm/HIP backend
`vla-oracle-rocm --bench 20`; means, median of 3 runs). It runs the LM, the
VL layers and the DiT as one graph, so its prefix and denoise come as one
time. Times in ms.

| case | views | tokens | vla.cpp CPU | vla.cpp ROCm | vla-hip BF16 | vla-hip int8 DiT | speedup vs CPU, BF16 / int8 | vs ROCm, BF16 / int8 |
|------|------:|-------:|------------:|-------------:|-------------:|-----------------:|----------------------------:|---------------------:|
| front | 2 | 148 | 547.9 | 210.1 | **69.0** | 53.5 | **7.9x** / 10.2x | **3.0x** / 3.9x |
| oneview | 1 | 82 | 355.7 | 175.8 | **60.1** | 44.0 | **5.9x** / 8.1x | **2.9x** / 4.0x |

| phase | CPU, 2 views | BF16 | int8 DiT | speedup | CPU, 1 view | BF16 | speedup |
|-------|-------------:|-----:|---------:|--------:|------------:|-----:|--------:|
| vision (24 ViT layers + 4 mergers) | 227.9 | 14.8 | 14.9 | 15.4x | 110.1 | 9.7 | 11.3x |
| prefix + denoise (16 LM layers, 4 VL layers, 4 steps x 32 DiT layers) | 319.2 | 53.6 | 37.9 | 6.0x | 245.6 | 50.5 | 4.9x |
| **sum of phases** | **547.1** | **68.4** | **52.8** | 8.0x | **355.7** | **60.2** | 5.9x |

vla-hip's prefix + denoise is 15.3 + 38.3 ms with 2 views (int8 DiT 15.4 +
22.5) and 12.4 + 38.1 ms with 1. One view halves the CPU's vision, but the
GPU's 40-action DiT stays at about 38.5 ms, so the speedup drops to 5.8x end
to end.
vla.cpp's ROCm backend takes 55.1 ms for vision and 154.5 for the rest with 2
views (27.7 and 147.8 with 1). Scored as the gate scores vla-hip, its arm
actions land at cos 0.9999259 / max|d| 2.3e-2 (2 views) and 0.9998534 /
1.9e-2 (1 view) from the CPU reference, the second below the gate's 0.9999;
vla-hip's at 0.9999989 / 1.8e-3 and 0.9999880 / 8.9e-3.

### How it runs

- Vision: weights packed at load; the patch embedding and every ViT GEMM run
  on `vk_gemm_packed_wide` (below) with the bias / residual / GELU
  epilogues; the 2D RoPE in the qkv GEMM's epilogue from 512 rows (2 views)
  up, where its waves of 64 x 64 outputs hold whole heads and the pair (d,
  d + 32) sits in one lane (`vk_gemm_packed_wide_rope2d`, the same bits as
  the separate kernel), else in place on q / k; attention in f32 (`vk_attn_f32`,
  below); the four mergers on packed weights with a GELU-erf kernel.
- Prefix: LM, VL self-attention, merger and DiT cross K/V weights are packed
  at load, in groups of four column tiles (`vk_pack_bf16_grp`, below). Blocks
  of 65-192 rows run on the mid-T GEMM (`vk_gemm_packed_mid_grp`, below),
  with non-temporal weight loads when one call takes all the rows; fewer
  rows on the weight-streaming GEMM; longer prompts split into even row
  blocks. Per-head q / k RMSNorm and the interleaved M-RoPE in one
  kernel; causal attention in f32; the deepstack rows are scatter-added after
  LM layers 0-2.
- Denoise: the DiT GEMMs take bias, residual add and GELU in the packed
  GEMM's epilogue (`vk_gemm_packed_ex`); the adaLN modulation of every (step,
  layer) is baked at load, the cross K/V once per inference; the embodiment
  MLPs run in f32 on the short-T rows kernel (staging X 1024 columns at a
  time, for the K = 3072 action-encoder layer), above 256 inputs on its
  lane-quad form (below), the Euler step in the last one's epilogue.
- The forward is one HIP graph per geometry (views, tokens), the last 8 of
  them kept. A geometry's first call runs eagerly once and then captures
  (about twice a call), later ones replay: alternating two prompt lengths
  (148 and 149 tokens, 2 views) takes 71.8 ms a call (p50), where keeping
  only the last graph recaptured on every switch (159 ms).

`vk_attn_f32` keeps vla.cpp's attention numerics (f32 scores, exact
two-pass softmax, f32 P.V; only the summation order differs): one block per
16 query rows and head, the q tile and score rows in LDS, bf16 out for the
next GEMM. A score work item takes two keys when there are enough, so each q
read from LDS serves both, and P.V reads two dims of v per float2 load. Head dims 48 / 64 / 128, causal or not.
Below 512 score work items, where those items would take one key each, an
item is two keys of one q row instead, with lane = row, so a half-wave
shares its keys; q and score rows are padded by 4 floats against bank
conflicts. Every score is the same sum, so the outputs are the same bits
(`vk_attn_f32_map` forces either mapping; `tests/test_kernels` compares them
on every shape the three models run). Per call (us, `--bench-attn-f32`
medians): the LM at 148 tokens 48.5 -> 37.3, the VL self-attention 77 -> 55,
the DiT's 41 queries over 41 / 20 keys 8.5-9 -> 7.4 and 7.1 -> 5.5,
VLA-JEPA's LM at 226 tokens 85-92 -> 72.5 and its DiT 8.5 -> 6.1 (40 keys)
and 8.0 -> 5.2 (32). The vision tower (256 keys, 512 items) keeps the
original items.

`vk_gemm_packed_mid` is for the rows between the T <= 64 weight-streaming
kernel and the tiled one. The packed kernel's block owns 16 columns over all
rows, so every block reloads all of X from L2 (465 MB per gate|up GEMM at
148 rows, for 50 MB of weights); the tiled kernel pads 148 rows to 192 or
256. Here a block of 8 waves owns 4 column tiles and all rows: X passes
through LDS 32 columns at a time (64 for the widest and longest-K shapes)
and feeds every wave, each wave streams its tile's packed weights 4 k16
tiles ahead, and the two waves of a tile take the even / odd k16 tiles.
Column tiles are K * 32 bytes apart, so with K a power of two blocks that
all start at k = 0 read the same offset of tiles 64 KB apart; there each
block starts at its own chunk (5-14% faster). At 148 rows on cold weights
(us):

| shape (N x K) | qkv 4096 x 2048 | o 2048 x 2048 | gate\|up 12288 x 2048 | down 2048 x 6144 | VL ff2 2048 x 8192 |
|---|---:|---:|---:|---:|---:|
| packed | 195 | 112 | 556 | 310 | 431 |
| mid | 103 | 55 | 309 | 152 | 229 |

It streams 145-180 GB/s, and its time is flat from 80 to 192 rows, so the
weights, not the WMMAs, set it. Stripped-down copies of the kernel on
gate|up: the weight loads alone stream 180-200 GB/s, X staging plus the
WMMAs alone take 218 us, and dropping the per-chunk barrier changes
nothing; a perfect overlap would leave about 280 us (309 now). A deeper
weight ring (8 tiles), a persistent grid looping over column groups and 8
column tiles without the K split (half the blocks; up to 1.6x slower) did
not help; 64-column chunks (half the barriers, 46 KB of LDS, 4 waves per
SIMD instead of 9) help only the widest and longest-K shapes. SmolVLA's
prefix runs it with 4 waves per tile and no K rotation
(`vk_gemm_bf16_packed_mid`), which is `vk_gemm_bf16_packed`'s summation, so
its outputs stay bitwise ([smolvla.md](smolvla.md)).

In `vk_pack_bf16`'s order the four column tiles of a block sit K * 32 bytes
apart, so each block streams four separate ranges. GR00T N1.7's prefix
weights use `vk_pack_bf16_grp` instead: the four tiles of a k16 step are
adjacent, a block streams one contiguous range, and every wave still takes
its k16 tiles in the same order, so the sums are unchanged (36 of 36 gate
outputs bitwise). A copy of the kernel that keeps only its weight loads (same
grid, waves, K rotation, ring and barriers) reads 214-233 GB/s from grouped
weights against 143-215 GB/s before, and 237 for a plain stream. The kernel
gains far less, because X staging and the WMMAs alone take about as long as
the weight read. On cold weights at 148 rows (us, before -> after): qkv
102 -> 95, o 53 -> 51, gate|up 306 -> 303, down 157 -> 150, VL ff2
230 -> 222, and 75 -> 63 for the cross K/V at 128 rows. In the model the
prefix phase drops by 0.4-0.6 ms.

When one call takes all the rows (`stream` in `vk_gemm_packed_mid_grp`),
each weight is read once, and the kernel loads it non-temporal
(`global_load_b128 ... slc dlc`). Per call in the engine (us, rocprofv3
medians, before -> after): at 148 rows qkv 106 -> 89, o 66 -> 64, gate|up
304 -> 283, down 164 -> 154; at 82 rows qkv 86 -> 77, gate|up 259 -> 232,
down 135 -> 126; VLA-JEPA's 160 rows alike. The sums are unchanged (52 of 52
gate outputs bitwise). It does not pay where the weights are read again soon
after: in the 226-row grid the second row block of a column group reads them
from L2 (non-temporal there: qkv 173 -> 190 us, gate|up 370 -> 385, down
243 -> 234), and SmolVLA's prefix reads them again for its rows past 128 (2
views 46.8 -> 47.9 ms), so neither uses it.

`vk_gemm_packed_wide` is for the ViT's 256 and 512 rows. A block of 4 waves
owns 32 or 64 rows and 128 or 256 columns, and each wave keeps its 2x2 to
4x4 output fragments in registers. X goes through LDS 64 columns at a time
(double buffered, one barrier per chunk); the packed weights go from memory
straight into a register ring two k16 tiles ahead, so LDS carries only the
activation fragments (the tiled kernel stages both operands). Operands are
in k order in both lane halves and every output sums k in order. Waves of
64x64 outputs win on qkv, 64x32 on fc1 and 32x32 where N = 1024. Per call
in the engine, 2 views (us):

| GEMM (N x K) | qkv 3072 x 1024 | o 1024 x 1024 | fc1 4096 x 1024, GELU | fc2 1024 x 4096 |
|---|---:|---:|---:|---:|
| tiled | 119 | 42 | 185 | 177 |
| wide | 92 | 36 | 141 | 119 |

That is 33 TFLOP/s over a layer's GEMMs (71% of the WMMA peak), against 25
for the tiled kernel, and it holds under sustained load (3000 calls on one
shape). With one view (256 rows) the margin is larger in those runs: 61 vs
92 us on fc1, 46 vs 76 on qkv. A third ring slot and 128-row waves spill to
scratch (3x and 1.5x slower); on fc1, 64x64 waves, 32-column chunks and
8-wave or 2-wave blocks were 8-28% slower.

With `xo = 1` the kernel keeps rocWMMA's lane order instead (X fragments
through `lds_v16x`, the weight loads swapping the lane halves' 16-byte
reads), and every output equals the tiled kernel's without the K rotation
bit for bit. On these shapes that costs 20-25% per GEMM: the 4
`v_permlanex16` per X fragment take VALU issue slots next to the WMMAs (qkv
116 vs 92 us, fc1 163 vs 141). It buys nothing measurable here: on 51 chunks
from 17 recorded LIBERO requests (3 noise seeds each; `bench/noise_floor.py
--replay 16`) the mean arm
max|delta| to vla.cpp is 2.9e-3 in k order, 3.0e-3 in rocWMMA's order and
3.0e-3 for the tiled kernel with the K rotation. SmolVLA's and pi0.5's
towers run with `xo = 1` and keep their earlier outputs bit for bit; on
SmolVLA, k order moved the actions twice as far from vla.cpp
([smolvla.md](smolvla.md#tried-and-dropped), [pi05.md](pi05.md)).

`k_gemm_f32_rows`, the f32 GEMM of the embodiment MLPs, gives each output
to one wave: lane l sums k = l, l + 32, ... in order, and a shuffle tree adds
the 32 lanes. That fixes the sums, but each load brings a lane 4 bytes of
weights, and with 40 rows the 8-row blocks read every weight 5 times: the
action encoder's 1536 x 3072 layer streamed 67 GB/s. Bigger row blocks are
slower on cold weights (16, 20 and 40 rows: 332, 469 and 575-1461 us against
281 at 1536 x 3072): fewer waves, and at 40 rows one LDS read per FMA. At
load, `vk_f32_pack_quad` stores each column's weights in 128-k blocks of
[lane][4], Wq[n][q][l][i] = W[n][128 q + l + 32 i], so one 16-byte load gives
a lane its next four k and a wave reads 512 contiguous bytes; X goes through
LDS in the same order. Each lane's FMA sequence and the shuffle tree stay the
rows kernel's, so `vk_gemm_f32q_epi` gives the same bits (`tests/test_kernels`
checks five epilogues, strided X and Y, and K that is not a multiple of 128).
A block of 8 waves takes 4 rows and 2 columns a wave (up to 8 rows: 1 row and
4 columns). Per call on cold weights at 40 rows (us, rows kernel -> lane-quad,
`tests/test_kernels --bench-f32rows T N K`): 1536 x 3072 281 -> 144-153,
1536 x 1536 105 -> 77-80, 1024 x 1024 78 -> 41-44, 132 x 1024 17.5 -> 11;
the state encoder's 1536 x 1024 at one row 87-91 -> 74-75. The 132-input
layer stays on the rows kernel (20 against 23 us).

### Ledger (front set, 2 views)

Totals are eager up to the HIP graph row; phases are eager (`--phase`).

| step | total | vision | prefix | denoise |
|------|------:|-------:|-------:|--------:|
| straight port: stream / tiled GEMMs, generic attention (eager) | 191 ms | 61.0 | 45.9 | 83.7 |
| packed weights for LM, VL self-attention, mergers, DiT | 150 ms | 59.8 | 33.3 | 56.0 |
| `vk_attn_f32` instead of score / softmax / P.V kernels | 100.4 ms | 25.7 | 28.3 | 45.7 |
| f32 rows GEMM for the action encoder (was the 8x8 tile, 635 us a call) | 92.7 ms | 23.6 | 28.1 | 40.3 |
| HIP graph; 16-row attention tiles for the DiT; fc2 on k-order 64x128 tiles | 92.6 ms | 24.7 | 28.2 | 39.5 |
| `vk_gemm_packed_mid` for the prefix | 82.4 ms | 24.5 | 18.1 | 39.6 |
| fc2 back on the default tiles (see below) | 81.3 ms | 23.3 | 18.1 | 39.7 |
| mid-T GEMM starts each block at its own chunk for power-of-two K | 80.2 ms | 23.1 | 17.2 | 39.6 |
| vision tower tiles picked on cold weights, K rotation also for K = 1024 | 78.5 ms | 21.6 | 17.6 | 39.7 |
| tiled GEMM epilogue: one store loop per output kind, no read of Y at beta = 0 (bitwise) | 77.2 ms | 20.1 | 17.3 | 39.6 |
| `vk_attn_f32`: two keys per score item, float2 v reads in p . v (bitwise) | 75.6 ms | 18.8 | 17.1 | 39.5 |
| ViT GEMMs on `vk_gemm_packed_wide` (packed weights straight to registers) | 72.6 ms | 15.5 | 17.2 | 39.5 |
| prefix weights in groups of 4 column tiles (`vk_pack_bf16_grp`, bitwise) | 72.5 ms | 15.5 | 16.9 | 39.6 |
| non-temporal weight loads in the mid-T GEMM when one call takes all the rows (bitwise) | 71.3 ms | 15.4 | 15.8 | 39.7 |
| embodiment MLPs on lane-quad f32 weights (16-byte loads, same sums; bitwise) | 70.4 ms | 15.3 | 15.6 | 38.9 |
| `vk_attn_f32` score items of two keys x one q row below 512 items: LM, VL self-attention, DiT (bitwise) | 69.9 ms | 15.3 | 15.5 | 38.8 |
| the ViT's 2D RoPE in its qkv GEMM's epilogue, 2 views and more (bitwise) | 69.5 ms | 14.9 | 15.4 | 38.8 |
| int8 DiT weights (opt-in `VLA_HIP_EXPERT_I8=1`) | 58.3 ms | 14.9 | 15.4 | 27.5 |
| v0.2.5 -> v0.2.6: the DiT's 41-row GEMMs on three row fragments instead of four (bitwise) | 69.0 ms | 14.8 | 15.3 | 38.3 |
| the same, int8 DiT | 53.5 ms | 14.9 | 15.4 | 22.5 |

The column-group row was measured on 2026-11-04 against `653398a`, the two
builds alternating (`bench/ab.sh -s gr00t`, median of 3). Totals went
72.98 -> 72.45 ms with 2 views, 61.81 -> 61.42 with int8 DiT, 63.70 -> 63.05
with 1 view and 51.82 -> 51.11 with 1 view and int8; the prefix phase went
17.30 -> 16.86 ms. Both builds ran about 0.4 ms slower that day than in the
session of the rows above. The non-temporal row ran on 2026-11-05 against
`d64f68f` (`bench/ab.sh -s gr00t,vlajepa`): 72.47 -> 71.30 ms with 2 views,
61.27 -> 60.09 with int8 DiT, 62.72 -> 61.77 with 1 view and 51.05 -> 50.06
with 1 view and int8; prefix 16.75 -> 15.82 ms. An earlier run of the same
kernels gave -1.00 / -1.14 / -1.16 / -1.23 ms. The lane-quad row ran on
2026-11-07 against `8aedf44` (`bench/ab.sh -s gr00t,vlajepa,gr00t-sonic`):
71.15 -> 70.38 ms with 2 views, 59.96 -> 59.32 with int8 DiT, 61.95 -> 60.93
with 1 view and 50.24 -> 49.30 with 1 view and int8; denoise 39.64 -> 38.92
ms (int8 28.51 -> 27.61). The GEAR-SONIC checkpoint (one view, 73 tokens)
went 61.63 -> 60.74 ms at 4 steps, 42.04 -> 41.56 at 2, 49.77 -> 48.84 with
int8 DiT and 53.14 -> 52.24 with int8 DiT FFN only. The attention row ran
the same day against `1607384`: 70.42 -> 69.94 ms with 2 views, 59.04 ->
58.62 with int8 DiT, 60.91 -> 60.69 with 1 view, 49.32 -> 49.31 with 1 view
and int8; prefix 15.87 -> 15.53 ms, denoise 38.90 -> 38.76; GEAR-SONIC
between -0.38 and +0.16 ms (60.50 -> 60.66 at 4 steps, 49.11 -> 48.73 with
int8 DiT). The RoPE row ran against `afa82ed` (`bench/ab.sh -s
smolvla,pi05,gr00t,vlajepa`): 69.92 -> 69.52 ms with 2 views, 58.78 -> 58.27
with int8 DiT, vision 15.27 -> 14.86 ms; 1 view keeps the separate kernel
(its 256 rows take 64 x 32 waves, which split a head): 60.78 / 60.71 ms.
SmolVLA's and pi0.5's towers have no 2D RoPE; with the wide kernel's new
arguments they stayed within -0.9 / +0.6 ms. The three-fragment row (v0.2.6)
ran on 2026-11-09 against v0.2.5 (`bench/ab.sh -s smolvla,pi05,gr00t,vlajepa`):
69.44 -> 69.03 ms with 2 views, 58.34 -> 53.48 with int8 DiT, 60.85 -> 60.25
with 1 view and 48.92 -> 44.13 with 1 view and int8; denoise 38.76 -> 38.32 ms
(int8 27.51 -> 22.50). The T <= 64 packed GEMM gave 41 rows four row
fragments (64 rows) and so four activation loads and MMAs per weight tile; with
three, `tests/test_kernels --bench-wq 41` takes int8 o 20.2 -> 14.7 us, down
65.8 -> 48.1, q|k|v 41.7 -> 37.2 and ff0 52.6 -> 47.6, and bf16 1-4% less. The
int8 path widens each byte in registers and was bound by that work next to the
loads ("What limited it" in [pi05.md](pi05.md#how-it-works)), so a quarter
fewer activation loads and MMAs per weight byte moves it most.

With one view the vision tower ran on the default 64x128 tiles (T = 256 is
below the T >= 512 rule), 25.3 ms for half the rows of two views; 64x64 BK
64 tiles took it to 15.4 ms (80.5 -> 70.2 ms in total), the wide GEMM from
14.3 to 9.7 ms (67.8 -> 63.2 ms). The HIP graph is worth under 1 ms: the GPU
stays busy through the ~1400 launches. Since 2026-11-11 the ViT's 1024-wide
outputs at up to 256 rows (the patch embedding, o and fc2) run waves of
64 x 16 outputs, 4 per block, instead of 32 x 32. Medians over the 24 layers
in the engine (rocprofv3, VLA-JEPA's oneview set, the same ViT): o 27.3 ->
23.2 us, fc2 85.7 -> 74.4, the patch embedding 48.8 -> 43.9; the ViT's wide
GEMMs 5.84 -> 5.42 ms an inference. Every k is summed from 0 in order in
any wave tile, so the outputs stay bitwise (52 of 52, and the 16 GEAR-SONIC
ones). Against `966ecd6` (`bench/ab.sh -s gr00t,vlajepa,gr00t-sonic`, median
of 3): 1 view 60.19 -> 60.07 ms (int8 DiT 44.13 -> 43.96), vision 9.77 ->
9.58 ms; GEAR-SONIC 59.87 -> 59.59 ms at 4 steps (int8 DiT 43.68 -> 43.48,
int8 DiT FFN only 48.24 -> 47.85), vision 9.82 -> 9.58; 2 views, whose 512
rows keep their tiles, within 0.3%. fc1 (4096 wide, GELU into bf16) keeps
64 x 32 waves: 69.0 us there against 79.1 for 32 x 64, though 32 x 64 was
14% faster in `tests/test_kernels` with f32 output on cold weights (92.8 ->
79.4 us), so the change was tried and left out of the model. At 512 rows
(2 views) the engine agrees with `tests/test_kernels`: fc2 116-118 us on
32 x 32 waves against 118-124 on 64 x 16, fc1 135-139 on 64 x 32 against
143-177 on the others; only the patch embedding, once an inference, gains
(76 -> 53 us).

Measured and not adopted:

- The ViT attention on fp16 WMMA (`vk_flash_attn_wide` at head dim 64, as
  VLA-JEPA runs it from v0.3.0): vision 14.8 -> 12.8 ms, 69.3 -> 67.1 ms end
  to end, and the gate passes, but on the recorded LIBERO requests (40 per
  suite, 3 noise draws) the arm actions moved further from vla.cpp's: mean
  max|delta| 2.61e-2 -> 3.17e-2 and 1 - cos 8.0e-5 -> 1.3e-4 on
  libero_spatial, 4.03e-3 -> 4.73e-3 and 9.2e-6 -> 1.3e-5 on libero_10
  (libero_goal 4.80e-3 -> 4.57e-3, 7.8e-6 -> 9.1e-6). Off by default;
  `VLA_HIP_VIT_FLASH=1` turns it on.
- The LM's SwiGLU in the gate|up GEMM's epilogue (2026-11-09). Bitwise only
  if a block computes the gate tiles and their up tiles with one K start,
  which holds here (the up columns sit 96 groups after the gate ones, 96 x 7
  = 0 mod 32 chunks): the block then streams two ranges 12288 columns apart,
  and the GEMM took 330 us against 282 + 18 for the GEMM and
  `k_silu_mul_bf16`. With the rows interleaved by 8 instead (one range, the
  sum order of some columns changes) it measured 69.3 -> 69.5 ms.
- The DiT's LayerNorm in the launch of the GEMM after it (2026-11-10,
  `perf/gr00t-ln-fold` branch), in the form above that cannot deadlock:
  blocks take tickets as they start, the first 41 normalize a row each with
  `k_ln_mod_bf16`'s code and never wait, the GEMM blocks request their first
  weight tile and then wait for the rows. Bitwise, but slower: 69.4 -> 69.6-69.8
  ms, int8 DiT 53.6-54.0 -> 55.0-55.3. The fused ff0 takes 93.3 us against
  4.4 + 87.3 us and the 2.4 us gap between them: the rows' ~4 us stay on the
  critical path, and one weight tile per wave covers little of it.
- Two column tiles per mid-T block for N <= 2048 (o, down; 32 blocks of 4
  tiles at 148 rows), with the K start still taken per 64 columns, so the
  sums are bitwise: prefix 15.4 -> 16.4 ms. Each block stages all the rows of
  X through LDS, so twice the blocks stage X twice as often.
- fc2 (K = 4096, N = 1024) on 64x128 BK 64 tiles summed in k order: 143 vs
  197 us a call on warm weights in `--bench-shape`, but 279 vs ~240 us in the
  engine, where its weights come cold from DRAM and the power-of-two row
  stride without the K rotation crowds the channels. Reverted after the
  mid-T round; time GEMM tile choices in the engine or on cold weights.
- Rotating fc2's K start on top of those tiles (`VLA_HIP_KROT=1`) was the
  fastest variant (80.8 vs 81.2 ms) but gave the worst gate statistics in
  two separate builds (mean arm max|delta| 5.7e-3 vs 3.8e-3 BF16). For the
  one-view tower's fc2 the rotation stayed off: 1.2 ms slower, cos 0.99999
  instead of 0.99996 on the one-view gate set.
- Vision attention in fp16 (`vk_flash_attn`, WMMA, as SmolVLA's tower):
  2.2 ms faster and the actions pass the gate, but the stage outputs move
  ~6x past the noise floor (1 - cos to vla.cpp 1.8e-4 vs 3.2e-5 after the
  merger, 2.9e-4 vs 4.9e-5 after the VL self-attention).
- Vision attention on WMMA with every f32 operand split into hi + lo fp16
  (hi.hi + hi.lo + lo.hi in f32; p scaled by 2^15 first so its lo parts stay
  normal): 1.5x faster (1.4 ms), 2-4x the error of an f32 FMA chain per dot
  product, 0.12% of the bf16 outputs differ from the f32 kernel's against
  0.027% between two f32 kernels. Enough to matter: on the one-view set its
  hidden states leave the f32 kernel's from layer 12 on (1 - cos 1.1e-3 at
  layer 15, against 2.2e-5 between two f32 attention kernels).
- V staged in LDS for the f32 kernel's p . v (bitwise identical): 220 vs
  172 us a call; the L1 already served the strided V reads.
- `vk_attn_f32` query tiles: 16 rows beat 8 and 32 for the vision tower
  (179 vs 181 / 199 us a layer) and a single 48-row tile for the DiT's 41
  queries (9.7 vs 13.8 us).
- The vision tower's attention (2 views, 256 keys, 127-131 us a layer, about
  2.9 ms an inference) on other work splits, all bitwise (2026-11-07): 32-row
  tiles, 1 / 4 / 8 / 16 / 32 keys a score item, 2 / 4 / 8 rows x 1 / 2 / 4
  dims a thread in p . v, DPP and `v_permlanex16` for the softmax's
  reductions, two rows a wave in the softmax, and lane = row score items:
  none below 126.7 us. Split by phase (early exits): scores 52 us, softmax
  21, p . v 56. The order that keeps the bits makes every 4 terms of a
  score or output `acc + fma(fma(fma(mul)))`, five dependent instructions,
  and the ISA carries 297 `s_delay_alu`: scores and p . v issue about half
  the VALU rate.
- Reading the next DiT GEMM's weights into the MALL ahead of it, while the
  DRAM idles (2026-11-07). Branches of a HIP graph do run side by side
  (two 517 us kernels on forked branches: 562 us), but each forked kernel
  added 3.8 us to the chain of 64 short kernels it ran next to, against the
  12-27 us a layer could gain. Extra blocks in the LayerNorm and attention
  kernels that read the first bytes of the next GEMM's weights: next to a
  compute-only kernel of 11-30 us they save 3.9 us per MB on that GEMM
  (2 MB: ff0 -7.8 us, o -7.5, qkv -14.7), and in the engine the GEMMs do
  speed up (1 MB ahead of ff0 86.6 -> 82.8 us, 1.5 MB ahead of o 24.0 ->
  18.0), but the 80 reading blocks reach about 120 GB/s, so the LayerNorm
  went 4.7 -> 8.7 us and the attention 6.5 -> 13.7: the denoise's kernel sum
  rose 0.5 ms. Over 7 sizes (0.1-4 MB) and 80 / 160 / 320 reading blocks the
  denoise stayed within +-0.2 ms, and 1-6 MB ahead of the LM's and VL
  self-attention's o GEMMs moved the prefix by -0.1 to +0.2 ms (those GEMMs
  are bound by X staging and WMMA as much as by the weights).
- More blocks for the prefix's 2048-column mid-T GEMMs (o, down, VL o / ff2:
  32 blocks of 4 column tiles on 40 CUs, 57-71% of the DRAM rate), both
  bitwise (2026-11-07, `--bench-wq`, us): blocks of 2 column tiles keeping
  the 4-tile group's K start are slower, as each stages all of X for half
  the tiles (o 52.8 -> 56.5, down 147.7 -> 164.1, VL ff2 209.9 -> 314.8);
  two 80-row blocks per 4-tile group (RF = 5, RH = 2) move o 50.6 -> 49.6,
  down 146.3 -> 140.8, VL ff2 211.4 -> 214.5, qkv 94.2 -> 111.7, and the
  prefix in the engine 15.48 -> 15.42 ms (median of 3).
- ViT GEMM tiles that load WMMA operands in k order (two 16-byte LDS reads,
  no lane-half swap, so the odd rows round differently): up to 6% faster on
  fc2 in short runs (128x64 tiles, 64x32 waves: 138 vs 147 us), but 20-35%
  slower than the tiles of the time under sustained load (5000 calls: fc1
  217-244 vs 162-174 us); end to end within 1%. The wide GEMM that replaced
  the tiles also reads k order but stages only X. Explicit register double buffering of
  the fragments, and the mid-T GEMM on 128 / 192-row slices (21-27 TFLOP/s on
  cold weights), gained nothing. In stripped-down tiled kernels the WMMAs with
  LDS staging alone run at 40-43 TFLOP/s; adding either the global loads or
  the LDS operand reads costs ~25%, both ~40%, with no single limiter.
- `--gelu-fp16` (ggml-cpu's fp16 GELU table) moves the actions away from
  vla.cpp (1 - cos 1.4e-3 vs 2.4e-4 at the straight port, on two crops of
  the front camera): vla.cpp's CPU GELU is the exact tanh form here.

### Gate

`tests/run_gate_gr00t.sh` runs the eight input sets of
`tests/gen_gr00t_gate.py` (the real scene and a crop of it, brightened,
flipped, swapped and noise views, two LIBERO tasks, one view, a prompt without
image slots) with BF16 and int8 DiT weights. The chunk is GR00T's raw
normalized [40][132] output; LIBERO reads dims 0-6. Arm dims 0-5 are checked
on all 40 steps (cos >= 0.9999, max|delta| <= 3e-2); the gripper (dim 6) by
sign on the steps where both sides sit at a mode (|value| >= 0.8): on these
inputs the model leaves 12-22 of the 40 steps between its modes, so those are
not capped as in the pi0.5 gate. The front set must match bitwise between the
graph and eager runs. Worst arm max|delta|: 8.9e-3 BF16 on the one-view set,
7.9e-3 int8 on the noise views (mean over the sets 4.1e-3 / 4.6e-3; 4.7e-3 /
5.9e-3 before the wide ViT GEMM).

Stage by stage (`VLA_HIP_GR00T_DUMP` writes what vla.cpp's
`VLA_GR00T_N17_DUMP` writes), the distance to vla.cpp at the straight port
equalled the distance between two vla-hip runs that differ only in GEMM
summation order (`VLA_HIP_GEMM_SKINNY=1`): 1 - cos 2.3e-6 vs 2.0e-6 at the
layer-5 vision tap, 3.8e-5 vs 3.2e-5 after the merger, 5.8e-5 vs 5.2e-5
after the VL self-attention. What is left is BF16 rounding noise amplified
through the layers, not a mismatch. The one-view set is the most sensitive:
permuting only GEMM summation orders moves its arm max|delta| between
2.4e-3 and 1.7e-2. The wide ViT GEMM is another such order: on those inputs
1 - cos to vla.cpp after the merger is 5.7e-5 / 4.4e-5 (views 0 / 1)
against 3.2e-5 / 4.1e-5 with the tiled kernel, while the two vla-hip builds
differ from each other by 3.7e-5 / 3.0e-5; at the layer-5 tap 2.4e-6 vs
2.3e-6.

### LIBERO closed loop

`bench/libero.sh` drives vla.cpp's LIBERO client
(`eval/client/run_sim_client_direct.py`) against `python/vla_hip_server.py`,
which serves vla-hip over vla.cpp's vla-server protocol
([python.md](python.md#vlacpps-server-protocol)). The settings are those of
vla.cpp's `eval/run_libero.sh` for gr00t_n1_7: libero_object, tasks 0-9 × 20
episodes, 16 actions replayed per chunk, env seed 42. An episode that hits
the 500-step limit fails. The server draws the noise from `--seed`.
`--oracle` puts vla.cpp's CPU engine behind the same server, so the vla.cpp
rows share the simulator, the renderer (MuJoCo through Mesa's EGL on the
Radeon 8060S) and the client with vla-hip's.

| engine | noise seed 0 | seed 1 | both |
|--------|-------------:|-------:|-----:|
| vla-hip BF16 | 190/200 | 196/200 | 386/400 (96.5%) |
| vla-hip int8 DiT | 193/200 | 196/200 | 389/400 (97.25%) |
| vla.cpp CPU, same harness | 193/200 | 194/200 | 387/400 (96.75%) |
| vla.cpp on an RTX 3090 (its `docs/benchmark/libero.md`, noise not seeded; MuJoCo 3.9.0 there, 2.3.2 in its `setup_libero.sh` and here) | | | 196/200 (98.0%) |

Two seeds of one engine differ by up to 6 episodes, more than the engines
differ from each other: at ~97% success the binomial spread over 200
episodes is about 2.4 episodes (1σ). Runs do not see the same initial
states: vla.cpp's `LiberoEnv` resets itself inside `step()` when an episode
succeeds and the client resets again for the next one, so episode e of a task
runs initial state e plus the number of successes before it (states 0, 2, 4
when every episode succeeds), and runs with different outcomes cover partly
different subsets of the task's 50 states. Of the 109 initial states all four
vla-hip runs ran, 10 failed in some run and 6 in one only. Task 0's initial
state 4 fails in five of the six runs, vla.cpp's included (the can slips out
of the gripper and the policy does not pick it up again within 500 steps);
no other state fails in more than three. Int8 DiT weights cost nothing
measurable here.

The other three suites use vrfai's per-suite checkpoints (`libero_spatial/`,
`libero_goal/`, `libero_10/` in `vrfai/gr00tn1d7-libero-gguf`, each with its
`dataset_statistics.json`; 2026-11-03) with the same settings. vla.cpp
publishes all four suites for GR00T N1.7:

| suite | vla-hip BF16, seed 0 / 1 | vla-hip int8 DiT, seed 0 / 1 | vla.cpp CPU, same harness, seed 0 / 1 | vla.cpp on an RTX 3090 |
|-------|-------------------------:|-----------------------------:|--------------------------------------:|-----------------------:|
| libero_spatial | 196 / 194 | 191 / 195 | 191 / 198 | 191/200 (95.5%) |
| libero_goal | 186 / 191 | 193 / 187 | 190 / 185 | 195/200 (97.5%) |
| libero_10 | 172 / 166 | 174 / 176 | 176 / 181 | 180/200 (90.0%) |

Over the four suites vla-hip BF16 averages 93.2% (int8 DiT 94.1%), vla.cpp's
CPU engine in the same harness 94.25% and vla.cpp's published runs 95.3%.
vla.cpp's two runs sit 0.21σ above, 0.55σ below and 1.32σ above the mean of
vla-hip's four (1σ = 2.4-4.9 episodes). On 40 requests recorded per suite,
3 noise draws each, the engines' arm actions differ by a median 3.2e-3 to
1.1e-2 (max|Δ|), 97-143× less than two noise draws of one engine; one
gripper sign differs in the 16 replayed steps of the 360 chunks. Of the
105 / 127 / 76 initial states all four vla-hip runs ran, 12 / 13 / 23 failed
in some run, 9 / 7 / 10 in one only and 0 / 1 / 3 in all four. The hard tasks are the same in every
run, vla.cpp's included: the black bowl on the ramekin (libero_spatial task
5, 17-19 of 20), the cream cheese in the bowl (libero_goal task 6, 15-18),
the two mugs on two plates and both moka pots on the stove (libero_10 tasks
4 and 8, 13-20).

The libero_spatial checkpoint is more sensitive to rounding than the others.
On the gate's input sets, with refs from `./vla-oracle` and each checkpoint,
libero_goal and libero_10 stay inside the gate bar everywhere (arm max|Δ| ≤
1.0e-2 BF16, ≤ 1.4e-2 int8), while libero_spatial passes 13 of its 16 arm
checks: the brightened views reach 3.7e-2 BF16 (cos 0.99990) and 5.2e-2
int8, the flipped ones 4.9e-2 int8. A summation-order change alone
(`VLA_HIP_MID_ROT=0`: the prefix GEMMs without the K rotation) moves the BF16
output on the brightened views by 4.1e-2, as far as vla.cpp is; the
libero_object checkpoint moves 2-7e-3 on the same inputs. The recorded
requests agree: the default build sits a mean 2.6e-2 from vla.cpp, the
rotation-free one 3.2e-2, and the two 2.4e-2 from each other, and the chunks
that deviate most (10 of 120 above 0.05) do so in all three comparisons. Its
closed-loop rates match vla.cpp's.

Six GR00T servers at once next to two vla.cpp CPU processes exceeded
amdgpu's resident system memory limit for SVM mappings (this machine leaves
~32 GB to the OS; `SVM mapping failed, exceeds resident system memory limit`
in the kernel log): the servers hung after their first request or segfaulted
in `libamdhip64`. Three at a time ran clean; the table's runs are those.

The client's tokenizer preset, `nvidia/Cosmos-Reason2-2B`, is gated.
`Qwen/Qwen3-VL-2B-Instruct` has the same vocabulary and a byte-identical
chat template (checked against the tokenizer files in
`vrfai/Cosmos-Reason2-2B-NVFP4`), and all 40 LIBERO instructions (four
suites) encode to the same ids with both, so these runs use it. 200 episodes take ~20 min with
vla-hip and ~40 min with vla.cpp's CPU engine on this machine. The same
harness runs pi0.5 ([pi05.md](pi05.md#libero-closed-loop)) and SmolVLA
([smolvla.md](smolvla.md#libero-closed-loop)) on all four suites. The
GR00T N1.7 latencies above use the libero_object checkpoint.

### Reference points

On the same work, VLA-HWBench measured the authors' PyTorch on this chip at
297 ms eager and 258 ms with torch.compile (vision 99.5 ms, prefill 49.8 ms,
24.2 ms per step, horizon 16), against vla-hip's 14.8 / 15.5 / 9.7 ms (6.9
with int8 DiT) per phase and step at horizon 40. VLA-HWBench's Thor run puts
FlashRT on a Jetson AGX Thor at 80.7 / 60.9 / 45.6 ms (FP16 / FP8 / NVFP4).
FlashRT has had a gfx1151 route for GR00T N1.7 since 2026-11-04 (its PR #248,
`groot_n17_rdna.py`, BF16 behind a PyTorch frontend). Its
`docs/deployment_amd_groot_n17.md` (main, 2026-12-07) reports 136.63 ms model
time with HIP graphs on this chip against 256.21 ms for Isaac-GR00T eager, on a
DROID workload: two cameras with two history frames each, horizon 40, four
steps. That is not vla-hip's two-view LIBERO case, so it is context, not a
matched pair; we have not rerun it. vla.cpp on this CPU (16 threads) takes
548 ms (vision 228 ms), and on this GPU through its ROCm backend 210 ms
(table above).

Left to the floor: the prefix (15.5 ms against 11.1) streams its weights at
130-190 GB/s instead of ~230. Its X staging and WMMAs alone take about as
long as the weight read and overlap with it only partly, so a faster weight
stream barely helps: the column-group layout lifts the weight loads alone to
214-233 GB/s but the prefix by only 0.4-0.6 ms. The
ViT GEMMs (9.4 ms against 6.7 of WMMA time) run at ~71% of WMMA, and the f32
vision attention (2.9 ms) runs on SIMT FMAs. In the BF16 denoise (38.8 ms
against 31.1) the DiT GEMMs stream 193-218 GB/s, 82-93% of the roof, 31.9 ms
in all (rocprofv3 kernel trace, 2026-11-07); the rest is the f32 attention
(1.3 ms), the 260 modulated LayerNorms (1.1 ms), the embodiment MLPs and
about 2.4 ms between its 934 kernels, while the DRAM mostly idles. The same
GEMMs read their weights 2.1-2.3x faster from the 32 MB MALL
(`tests/test_kernels --bench-wq` with `BENCH_COPIES=1`), but reading them
ahead in those gaps did not pay (measured and not adopted, above); the int8
GEMMs gain only 1.1-1.4x there,
bound by the int8 -> bf16 conversion rather than the DRAM. Folding each
LayerNorm into the next GEMM does not pay as it stands: every block of a DiT
GEMM needs all 41 normalized rows, so each would redo the row statistics
(for the 384 blocks of ff0 about 26 us of the GPU's FP32 rate) against the
~6.7 us the kernel and its gap cost. A bitwise form that pays would have
the GEMM's first 41 blocks normalize a row each (`k_ln_mod_bf16`'s code) and
publish it while the others load their weights, then wait for all 41 rows:
about 1.0-1.4 ms over an inference's 256 LayerNorms, estimated. Left for
later (2026-11-08), because a wait inside one kernel can deadlock: a block
that has started keeps its CU slot until it ends, and HIP promises neither
that all of a kernel's blocks are resident at once nor that they start in
`blockIdx` order, so waiting blocks can fill every slot while a normalizing
block has yet to start (likelier when other processes share the GPU);
normalizing blocks that go on to GEMM work wait as well, and hang once fewer
than 41 blocks fit. The form that cannot deadlock: each block takes its role
from an atomic ticket as it starts (rocPRIM's ordered block id), the first
41 tickets normalize and exit without waiting, and the rest wait only on
them (polling with `s_sleep`). What can still go wrong is correctness, not
progress: RDNA's L0 caches are not coherent across CUs, so the waiting side
needs acquire loads; the flags and the ticket counter need a reset on every
graph replay. Checks: `tests/bitwise.sh`, and long runs next to other GPU
load.

## VLA-JEPA (2 views, 226 tokens, 7 actions, 4 steps): 47.5 ms measured (46.1 with int8 DiT), 28 ms floor

![vla-jepa roofline](img/vla_jepa_roofline.svg)

Model: `vrfai/vla-jepa-libero` (`vla-jepa.gguf`, BF16, 4.25 GiB, arch
`vla_jepa`), a conversion of `lerobot/VLA-JEPA-LIBERO` without its V-JEPA
world model, which the actions do not use. vla.cpp runs it in
`src/models/vla_jepa.cpp`: GR00T N1.7's Qwen3-VL-2B vision tower and LM
layers, all 28 of them and no final norm, then a DiT-B head (16 layers, 768
wide, 12 heads x 64) for each of 4 flow steps over 40 rows: the state token,
32 learned future tokens and the 7 action tokens. Even layers cross-attend
to the LM's last hidden states at the prompt's 32 `<|embodied_action|>`
tokens (their K/V once per inference), odd layers self-attend. The output is
the normalized [7][7] chunk, which the client un-normalizes with LeRobot's
processor stats. 226 tokens is the client's prompt with 2 views: the Qwen3-VL
chat template around the images, the task, 24 `<|action_i|>` tokens and the
32 embodied ones.

vla-hip runs it on GR00T N1.7's path in `src/gr00t.c`, with the same
kernels, weight packing and HIP graph. What differs: config keys and tensor
names, the 32 conditioning rows gathered from the LM state where GR00T has
its VL layers, the future-token rows in the DiT, and plain f32 encoders
instead of embodiment slices.

| part | weights (BF16) | floor | measured, BF16 / int8 DiT | bound |
|------|---------------:|------:|--------------------------:|-------|
| vision (24 ViT layers + 4 mergers, 2 views) | 771 MiB | 8.1 ms | 12.6 / 12.6 ms | compute: ViT GEMMs as GR00T N1.7's, attention on fp16 WMMA |
| prefix (28 LM layers, DiT cross K/V) | 2.67 GiB | 15.7 ms | 27.1 / 27.0 ms | compute: the mid-T GEMMs at 22-31 TFLOP/s |
| denoise (4 steps x 16 DiT layers) | 200 MiB, read every step | 4.3 ms | 6.4 / 5.1 ms | DRAM (packed GEMMs at ~180 GB/s) |
| **total** | | **28.0 ms** | **47.5 / 46.1 ms** | |

Floor: `python3 bench/roofline/roofline.py vla-jepa.gguf --views 2` (GEMMs
and attention). Measured as for GR00T N1.7 (`bench/ab.sh -s vlajepa`).

### Against vla.cpp's CPU engine and its ROCm backend

vla-hip: `bench/ab.sh` on 2026-11-10 at `994d210` (v0.3.0's code), all four
models in one session against v0.2.6 (HIP graph p50, median of 3; phases
eager with `--phase`). vla.cpp:
`bench/vlacpp.sh` on 2026-11-09 at `47685d4` (CPU engine
`vla-oracle --bench 5`, 16 threads; ROCm/HIP backend
`vla-oracle-rocm --bench 20`; means, median of 3 runs). It times the LM and
the action head as separate graphs. Times in ms.

| case | views | tokens | vla.cpp CPU | vla.cpp ROCm | vla-hip BF16 | vla-hip int8 DiT | speedup vs CPU, BF16 / int8 | vs ROCm, BF16 / int8 |
|------|------:|-------:|------------:|-------------:|-------------:|-----------------:|----------------------------:|---------------------:|
| front | 2 | 226 | 544.4 | 164.5 | **48.7** | 47.2 | **11.2x** / 11.5x | **3.4x** / 3.5x |
| oneview | 1 | 160 | 256.2 | 126.7 | **34.9** | 33.5 | **7.3x** / 7.7x | **3.6x** / 3.8x |

| phase | CPU, 2 views | BF16 | int8 DiT | speedup | CPU, 1 view | BF16 | speedup |
|-------|-------------:|-----:|---------:|--------:|------------:|-----:|--------:|
| vision (24 ViT layers + 4 mergers) | 218.0 | 12.6 | 12.6 | 17.3x | 85.5 | 8.8 | 9.8x |
| prefix (28 LM layers) | 293.2 | 28.1 | 28.0 | 10.4x | 141.9 | 19.4 | 7.3x |
| denoise (4 steps x 16 DiT layers) | 32.4 | 6.4 | 5.0 | 5.1x | 28.7 | 6.4 | 4.5x |
| **sum of phases** | **543.6** | **47.1** | **45.7** | 11.5x | **256.1** | **34.5** | 7.4x |

- vla-hip's prefix phase also computes the DiT's cross-attention K/V
  (about 0.3 ms), which vla.cpp does in its head graph.
- The end-to-end rows (30 graph replays) and the phase rows (20 eager calls)
  are separate runs. Back to back on 2026-11-05 (one 256-row block, the build
  before the row split) the graph and eager totals agree within 0.6 ms
  (54.4 / 53.8 ms with 2 views): the GPU never idles, so the HIP graph saves
  nothing measurable here.
- Vision grows with the views on both sides (about 130 ms a view on the CPU,
  5 ms on the GPU) and gains the most. Prefix grows with the tokens. Denoise
  does not depend on the views and gains the least: on the GPU it streams
  200 MiB of DiT weights per step, on the CPU it is 6% of the time.
- vla.cpp's ROCm backend takes 54.3 / 85.9 / 23.6 ms for vision, prefix and
  denoise with 2 views (27.5 / 75.2 / 23.6 with 1). Scored as the gate scores
  vla-hip, its arm actions land at cos 0.9998754 / max|d| 4.0e-3 (2 views,
  below the gate's 0.9999) and 0.9999499 / 3.3e-3 (1 view) from the CPU
  reference; vla-hip's at 0.9999519 / 2.1e-3 and 0.9999671 / 1.9e-3.

### Ledger (front set, 2 views)

| step | total | vision | prefix | denoise |
|------|------:|-------:|-------:|--------:|
| on GR00T N1.7's path: 226 rows in two mid-T launches (128 + 98), so every LM weight is read twice | 61.8 ms | 15.5 | 38.6 | 6.8 |
| mid-T GEMM with 16 row fragments: all 226 rows in one block | 55.5 ms | 15.2 | 31.2 | 6.8 |
| the 226 rows as two 128-row blocks per column group in one grid (bitwise) | 53.3 ms | 15.6 | 30.3 | 6.9 |
| state / action encoders and decoder on lane-quad f32 weights (same sums; bitwise) | 52.7 ms | 15.0 | 29.5 | 6.7 |
| `vk_attn_f32` score items of two keys x one q row (LM at 226 tokens, DiT; bitwise) | 52.0 ms | 15.2 | 29.1 | 6.6 |
| the ViT's 2D RoPE in its qkv GEMM's epilogue (bitwise) | 51.7 ms | 14.7 | 29.0 | 6.6 |
| the LM's qkv GEMM in two calls of 2560 and 1536 columns, each column group in its place of the K rotation (bitwise) | 50.9 ms | 14.6 | 28.6 | 6.6 |
| int8 DiT weights (opt-in `VLA_HIP_EXPERT_I8=1`) | 49.7 ms | 14.7 | 28.3 | 5.3 |
| v0.2.5 -> v0.2.6: the DiT's 40-row GEMMs on three row fragments instead of four (bitwise) | 50.8 ms | 14.7 | 28.4 | 6.4 |
| v0.3.0: the ViT's attention on fp16 WMMA (`vk_flash_attn_wide`, f32 softmax; not bitwise, see [fp16 ViT attention](#fp16-vit-attention-v030)) | 48.7 ms | 12.6 | 28.1 | 6.4 |
| the LM's o and down (N = 2048) in 96 blocks of five fragments (RF 5, RH 3) instead of 64 of eight (bitwise) | 47.5 ms | 12.6 | 27.1 | 6.4 |

The first two builds ran on 2026-11-04 in one alternating run (`bench/ab.sh
-s vlajepa`, median of 3): int8 DiT 59.8 -> 53.7 ms; 1 view unchanged (39.3
-> 39.1 ms), its 160 rows already fit one block of 10 fragments. The
row-split build ran on 2026-11-05 against `0211d0f`, the 16-fragment one:
54.79 -> 53.25 ms, int8 DiT 53.35 -> 51.85, prefix 31.19 -> 30.32 ms, 1 view
unchanged (39.3 / 39.6 ms); all 52 gate outputs bitwise unchanged. Phases are
eager (`--phase`). Non-temporal weight loads in the mid-T GEMM (GR00T N1.7's
ledger) leave 2 views as they were, since their 226 rows run the two-block
grid (53.29 -> 53.00 ms, int8 DiT 51.74 -> 51.79, against `d64f68f`), and
take 1 view from 39.38 to 37.41 ms (int8 DiT 38.13 -> 36.17, prefix
22.19 -> 20.26). The lane-quad row ran on 2026-11-07 against `8aedf44`
(with GR00T N1.7's): 52.98 -> 52.68 ms, int8 DiT 51.85 -> 51.46, 1 view
37.67 -> 37.33 (int8 DiT 36.30 -> 35.89), denoise 6.82 -> 6.70 ms; the
encoders here take 7 rows, so they run one row a block. The attention row
ran the same day against `1607384`: 52.66 -> 52.03 ms, int8 DiT 51.53 ->
50.87, 1 view 37.35 -> 36.71 (int8 DiT 36.35 -> 35.34); prefix 29.63 ->
29.13 ms, denoise 6.72 -> 6.55. The RoPE row ran against `afa82ed` with
GR00T N1.7's: 51.98 -> 51.72 ms, int8 DiT 50.78 -> 50.54, vision 15.14 ->
14.66 ms; 1 view unchanged (36.78 / 36.66). The qkv row ran on 2026-11-09
against v0.2.3: 51.72 -> 50.94 ms, int8 DiT 50.42 -> 49.74, prefix 29.10 ->
28.63 ms; 1 view, whose 160 rows run one block a column group, unchanged
(36.67 / 36.75). The v0.2.4 release session, the same binary against v0.2.3
later that day with all four models, measured 51.82 -> 51.37 ms, int8 DiT
50.68 -> 49.86, prefix 29.31 -> 28.45 ms. The three-fragment row (GR00T
N1.7's ledger) ran on 2026-11-09 against v0.2.5 with all four models:
50.99 -> 50.78 ms, int8 DiT 49.80 -> 49.35, 1 view 36.84 -> 36.47 (int8 DiT
35.32 -> 35.04), denoise 6.57 -> 6.39 ms (int8 5.32 -> 5.04). The fp16
attention row ran on 2026-11-10 against v0.2.6 with all four models: 50.71 ->
48.69 ms, int8 DiT 49.28 -> 47.21, 1 view 36.50 -> 35.20 (int8 DiT 35.11 ->
33.80), vision 14.62 -> 12.58 ms (1 view 9.85 -> 8.76). The o / down row
ran on 2026-11-11 against `07a3011` (v0.3.0's code) with all four models:
48.75 -> 47.50 ms, int8 DiT 47.27 -> 46.10, prefix 28.21 -> 27.08 ms; 1
view, whose 160 rows do not take the 226-row grid, unchanged (35.29 /
35.35), and SmolVLA, pi0.5 and GR00T N1.7 within 0.5% on every case; the
headline figures above come from it. The ViT's 1024-wide GEMMs at 256 rows
on waves of 64 x 16 outputs (GR00T N1.7's ledger, bitwise) then took 1 view
from 35.41 to 34.94 ms (int8 DiT 34.19 -> 33.47), vision 8.59 -> 8.31 ms,
against `966ecd6`; 2 views keep their tiles (47.52 / 47.67 ms).

The mid-T GEMM's block keeps every row's accumulators in registers, 8 VGPRs
per 16 rows, up to 12 fragments (192 rows) in GR00T N1.7's prefix. One block
of 16 fragments (256 rows) read the LM weights once, but its 209 VGPRs leave
3 blocks per WGP, 60 on the GPU: qkv's 64 column groups need a second round
for 4 blocks, and o's and down's 32 leave WGPs half empty. On gate|up's K at
226 rows (us): 60 blocks 117 (30.4 TFLOP/s), 64 blocks 162 (23.4), 180 blocks
363 (29.3), 192 blocks 412 (27.6). Above 192 rows the kernel now runs two
128-row blocks per column group in one grid (`RH = 2`), adjacent in block
order, so both stream the same weights at the same time and the second read
comes from L2. Their K rotation follows the column group, so every sum keeps
its order: the outputs are bitwise those of the 256-row block, and a unit
test checks one call against the two row ranges called apart. At 226 rows on
cold weights (us per call, medians of 3 alternating runs):

| shape (N x K) | qkv 4096 x 2048 | o 2048 x 2048 | gate\|up 12288 x 2048 | down 2048 x 6144 | LM layer |
|---|---:|---:|---:|---:|---:|
| two launches (128 + 98 rows) | 172 | 90 | 561 | 264 | 1087 |
| wide (the ViT's GEMM) | 155 | 81 | 416 | 221 | 873 |
| one block of 16 fragments | 165 | 81 | 417 | 223 | 886 |
| two 128-row blocks in one grid | 162 | 79 | 388 | 219 | 848 |

qkv's 4096 columns then go in two calls, of 2560 and 1536 columns: its 128
blocks in one grid took 155 us, the two calls 82 + 56 (cold weights,
`tests/test_kernels --bench-wq 226 N 2048`; 3072 + 1024 took 140, 2048 + 2048
150). The second call starts at column group 40 and passes it to the kernel
(`grp0`), so every group keeps its place in the K rotation and its sums: a
unit test checks the two calls against one call on 4224 columns. In the model
the LM's mid-T GEMMs went from 24.14 to 23.42 ms an inference (rocprofv3).

o and down (N = 2048) have 32 column groups, so 64 blocks in the two-block
grid. A 128-row block's 20 KB of LDS lets 3 share a WGP: 60 run at once and
the last 4 take a second round. With K = 2048 at 226 rows (us, cold
weights): N = 1920 (60 blocks) 60.5, 2048 (64) 78.9, 2560 (80) 85.5, 3072
(96) 102.8. Since 2026-11-11 N = 2048 runs three 80-row blocks per column
group (RF 5, RH 3; 12.8 KB of LDS, 5 per WGP), 96 blocks in one round: o 79.4
-> 69.0 us, down 217.8 -> 191.6 (medians of 3 alternating runs). The K
rotation still follows the column group, and the K-split sum of an odd RF
goes one fragment a pass, so every sum keeps its order (52 of 52 outputs
bitwise). gate|up (384 blocks) and qkv's calls keep two 128-row blocks:
with five fragments gate|up took 374 -> 387 us and qkv 147 -> 165.

Measured and not adopted:

- Around the o / down change (2026-11-11, 226 rows, us per call, cold
  weights; all bitwise unless noted): X loaded two chunks ahead instead of
  one, unchanged (down 211 / 211); 160 blocks of three fragments (RF 3, RH 5)
  117 for o, as each row block streams the weights again from L2; the X
  tile without padding (16 KB, 4 blocks per WGP) 182 for o from bank
  conflicts, and with an XOR swizzle of its 16-column halves instead 105;
  X in one buffer (a barrier before and after each store) neutral for o and
  4% slower for qkv.
- The mid-T K loop (2026-11-11): the next chunk's LDS store overlapped with
  this chunk's WMMAs, gate|up 378 -> 417 us and o / qkv about 10% slower;
  full row blocks without the per-fragment predicate, A fragments loaded two
  ahead, 141 -> 189 VGPRs, o 62 -> 90 and down 188 -> 282. Two chunks per
  barrier need four X buffers (36 KB, one block per WGP), the cost the 64-k
  chunks already measured.
- Denoise, examined and left (rocprofv3, 2 views, 2026-11-11): the DiT's
  GEMMs take 4.75 ms of the 6.4 over 4 steps, about 176 GB/s against 235
  for 1 GB reads. Per call: ff1 (3072 x 768, GELU) 24.7 us (191 GB/s), self
  qkv (2304 x 768) 18.3 (196), ff2 (768 x 3072) 24.5 (192), o and the cross
  q (768 x 768) 8.0 (147). The 768-wide ones run 48 blocks, one 16-column
  tile each with its K split over 8 waves, summed in wave order; more blocks
  need another K split, which changes the sums. So at most about 1 ms is
  left, none of it bitwise. Tried on 2026-11-12 with `tests/test_kernels
  --bench-wq 40` (cold weights, T = 40; medians not needed, the spread was
  under 1%): 16 waves per block (KS 16, 512 threads) 24.6 -> 27.3 us for
  768 x 3072 and 24.6 -> 25.7 for 3072 x 768; four weight tiles in flight per
  wave (a ring of four register sets; the same sums) 24.4 -> 27.9 and 24.6 ->
  32.1; four waves per block 24.6 -> 28.1 and 24.6 -> 25.9. So the GEMMs are
  not limited by the waves in flight or by the prefetch depth, and the
  remaining ~15% below the DRAM figure would need a different split of the
  weights across blocks, which is the non-bitwise change above. The window of one eager inference is 47.2 ms
  for 44.3 of kernels: 973 launches leave 2.8 ms of gaps, about what the
  HIP graph replay also takes (47.5 ms).
- The LM's SwiGLU in the gate|up GEMM's epilogue, rows interleaved by 8
  (2026-11-10): 50.02 / 50.12 ms against 50.23 / 50.04 without, while the actions moved
  (front max|delta| 5.7e-2 between the two). At 226 rows the gate and up
  columns start the K rotation half a K apart, so no bitwise form shares X.
- Two column tiles per mid-T block for N <= 2048 (bitwise, as in GR00T
  N1.7's ledger): prefix 28.3 -> 31.6 ms.
- Half the X fragment loads (each LDS fragment feeding two WMMAs; wrong sums,
  timing only): 162 / 83 / 403 / 210 us against 163 / 82 / 414 / 221, so the
  LDS operand reads (two per WMMA) do not limit the 16-fragment block. Nor
  does their latency: fragment f + 1's loads ahead of fragment f's WMMA (two
  in flight in the ISA) changed nothing; another wave on the SIMD hides it.
- No branch per fragment (every fragment's WMMA, the LDS rows past T
  repeating row T - 1): no gain at 16 fragments, and at 10 (GR00T N1.7's 148
  rows) the compiler then hoisted every fragment's LDS loads and spilled (256
  VGPRs, 600 bytes of scratch per lane), 5x slower.
- Four 64-row blocks per column group: 1621 us a layer; 4 WMMAs per weight
  fragment do not carry its load.
- More 128-row blocks per WGP: 12 waves per SIMD (`__launch_bounds__`) spill
  100 bytes per lane, 3.5x slower.
- 64-k chunks for gate|up in the two-block grid (the rule up to 192 rows; not
  bitwise): 415 vs 388 us.
- Two 128-row blocks for GR00T N1.7's 148 rows (128 + 20): qkv 153 vs 95 us;
  the 20-row block streams all the weights for little work.
- Other blocks for 16 fragments (us per layer, 878 for the one then used): 2
  column tiles 1224, no K split 988, 8 column tiles without the K split 899
  (faster on qkv and gate|up, slower on o and down), a 2-deep weight ring
  882.
- The tiled GEMM (`vk_gemm_bf16_ldw`) at 226 rows: 13-23 TFLOP/s.
- SwiGLU in the gate|up GEMM. Gate and up columns cannot share a block
  bitwise: the K rotation follows the column group, gate group g and up group
  g + 96 start at different chunks, and a block's waves share one X stream.
  So a block did the gate group, parked its f32 sums, then the up group, and
  wrote bf16 silu(gate) * up: bitwise, but the stage got slower. Per LM
  layer, gate|up + `k_silu_mul_bf16` + down against the fused kernel + down
  (us, medians per call in one rocprofv3 trace each): 646 vs 705 at 226
  rows, 504 vs 655 at 160 (one view), 490 vs 642 at GR00T N1.7's 148, 405
  vs 433 at its 82. The fused kernel alone is within 10 us of gate|up +
  silu at 226 and 82 rows, where its half as many, twice as long blocks take
  as many rounds, and 81 us slower at 148-160, where the 10-fragment block
  fits 2 per WGP (LDS): 96 blocks in 3 double rounds against 192 in 5. The
  down GEMM after it took 15-41% longer at every size, presumably because
  its input no longer comes last into L2 (each of down's 32-64 blocks reads
  all of it). Two traps on the way: a loop over the two groups let the
  compiler make every epilogue row address before the loop (256 VGPRs,
  600-940 bytes of scratch per lane), and wrapping the shared body changed
  the code of the other mid-T instances (33 of 40 with the loop, reordered:
  qkv and o per call between 9% faster and 6% slower; a body function took
  the 226-row instance from 141 to 189 VGPRs).
- Non-temporal weight loads in the 226-row grid as well (us per call): qkv
  173 -> 190, gate|up 370 -> 385, o 87 -> 86, down 243 -> 234; 0.7% slower
  in all, as each column group's second row block reads the weights from L2.
- The 8 cross layers' K/V in one GEMM (2026-11-09): they all attend to the
  same 32 conditioning rows, so their [k|v] weights can sit side by side and
  one call write every layer's K/V (bitwise: the packed kernel's sums do not
  depend on the column tile). 303 us of kernels and 20 of gaps went to 274
  and 7, 0.04 ms an inference; against the qkv-split build, 50.97 -> 51.08 ms,
  int8 DiT 49.96 -> 49.66, within run to run.
- Two column tiles per wave in the two-block grid, sums in order (bitwise
  against the default at 226 rows and SmolVLA's 240; 2026-11-05, us per call,
  qkv / o / gate|up / down): with each wave on all 8 fragments, 202-234 VGPRs
  leave 6 waves per SIMD instead of 10, and the calls took 170 / 84 / 403 /
  224 against 161 / 78 / 382 / 215. With two row groups of 4 fragments per
  block (8 waves again, each weight fragment loaded by two of them) the LDS
  instructions fell 43% and the LDS-active cycles 39% (rocprofv3
  `SQC_LDS_IDX_ACTIVE` on gate|up: 15.1M to 9.2M a call, 1.6M of the
  default's in bank conflicts), and the calls took 163 / 82 / 420 / 225:
  fewer LDS reads again do not help, the second weight load costs more. A
  2- or 8-deep weight ring instead of 4: within 3% either way, as run to run.
  Under sustained gate|up calls (`BENCH_ITERS=20000 tests/test_kernels
  --bench-wq 226 12288 2048`) the GPU holds 2.26 GHz (2.18-2.36) at 88 W
  package power, below the ~117 W cap, so the gap to the floor is not power.

Left to the floor: the 226-row prefix GEMMs run at 23-29 TFLOP/s with the
weights read once (848 us a layer, against 465 at the WMMA peak and 428 for
the weight read). Even a full round of 60 blocks reaches only 30 TFLOP/s, and
neither the LDS operand reads nor their latency limit it; finer work units
that fill the GPU evenly without changing a sum's order would be the next
step.

### Gate

`tests/run_gate_vlajepa.sh` runs the eight input sets of
`tests/gen_vlajepa_gate.py`: GR00T N1.7's views and tasks with the client's
VLA-JEPA prompt, and an 8-dim state from N(0, 1), as the client's MEAN_STD
normalization leaves it. BF16 and int8 DiT weights. Arm dims 0-5 are checked
on all 7 steps (cos >= 0.9999, max|delta| <= 3e-2). The client clips the
gripper (dim 6) and snaps it at 0.5, so it is compared by side of 0.5 on the
steps where both sides sit at a mode (|value - 0.5| >= 0.3); up to 5 of the 7
steps sit in between on these inputs. Its values are not part of a cosine:
on front's second step the gripper is 0.81 in vla.cpp's BF16 reference, 0.41
with vla.cpp's F32 weights and 0.79 / 0.89 in the two builds of the ledger.
The front set must match bitwise between graph and eager runs. Worst arm
max|delta| outside noslots: 1.9e-3 BF16, 2.1e-3 int8 (seed1); mean over
those seven sets 1.3e-3 BF16, 1.5e-3 int8 (v0.3.0; v0.2.6, with the f32 ViT
attention: 3.2e-3 / 3.1e-3 on the brightened views, mean 2.0e-3 / 2.2e-3).

The distance to vla.cpp is BF16 rounding. vla.cpp with F32 weights
(`vla-oracle --config` on `{"runtime": {"weight_dtype": "f32"}}`) gives a
third point: on the seven sets with image slots the first build was at arm
cosine 0.99996-0.99999 (max|delta| 1.0-2.2e-3) from the BF16 reference and
0.99969-0.99999 (1.4-7.7e-3) from the F32 run, the BF16 reference
0.99982-0.99999 (0.9-5.4e-3) from the F32 run. noslots puts the image tokens
ahead of the chat template, a prompt the client never sends, and every BF16
run lands further out there: vla-hip 0.99991 (1.3e-2) and the BF16 reference
0.99993 (9.7e-3) from the F32 run, so the two are 0.99980 (1.8e-2) apart. Its
arm cosine bar is 0.9995.

### LIBERO closed loop

`ARCH=vla_jepa bench/libero.sh`, as for GR00T N1.7: vla.cpp's client with its
vla_jepa settings (`eval/run_libero.sh`: tasks 0-9 × 20 episodes per suite,
the whole 7-action chunk replayed, env seed 42), vla-hip behind
`python/vla_hip_server.py`, and vla.cpp's CPU engine behind the same server
(`--oracle`). One checkpoint serves all four suites. The client runs the
Qwen3-VL processor, which needs transformers >= 5.4 and with it torch >= 2.6
(transformers 5 treats an older torch as missing, with only a warning), so
its python is a copy of the LIBERO venv with those two upgraded and the other
models' venv is left as it was (commands in the header of `bench/libero.sh`);
it encodes the gate's front prompt to the same 226 ids.

| suite | vla-hip BF16, seed 0 / 1 | vla-hip int8 DiT, seed 0 / 1 | vla.cpp CPU, same harness, seed 0 / 1 | vla.cpp on an RTX 3090 |
|-------|-------------------------:|-----------------------------:|--------------------------------------:|-----------------------:|
| libero_object | 200 / 200 | 200 / 199 | 199 / 200 | 200/200 (100%) |
| libero_spatial | 197 / 196 | 198 / 199 | 198 | |
| libero_goal | 198 / 199 | 198 / 198 | 196 | |
| libero_10 | 189 / 191 | 191 / 192 | 187 | |

Over the four suites vla-hip BF16 averages 98.1% (int8 DiT 98.4%) and
vla.cpp's CPU engine 97.5% (seed 0); vla.cpp publishes libero_object only
for this model. vla.cpp's runs sit 1.5σ below and 0.5σ above (libero_object),
0.3σ above, 1.7σ below and 1.3σ below the mean of vla-hip's four runs, where
1σ is only 0.5-3.0 episodes at 95-100% success. The hard tasks are the same
in every run: both moka pots on the stove (libero_10 task 8, 14-18 of 20),
the white mug and the chocolate pudding (libero_10 task 6, 18-19) and the
black bowl on the stove (libero_spatial task 7, 19 in every run).

On 40 requests recorded per suite, 3 noise draws each (`bench/noise_floor.py
run`), the engines' arm actions differ by a median 0.9-1.3e-3 (max|Δ|, worst
3.3e-3), 12-14× less
than two noise draws of one engine (1.1-1.7e-2); GR00T N1.7's ratio is
97-143×, but VLA-JEPA's chunk moves little with the noise. No gripper value
crosses 0.5 between the engines in the 7 replayed steps of the 480 chunks
(`bench/noise_floor.py cmp --gripper-center 0.5 --replay 7`). A vla-hip run
took 36 min on libero_object and 62 min on libero_10, two at a time next to
one CPU run; the CPU runs 47-110 min.

### fp16 ViT attention (v0.3.0)

From v0.3.0 the ViT's attention runs on `vk_flash_attn_wide` (fp16 q / k / v
in LDS, WMMA, f32 online softmax) instead of the exact f32 `vk_attn_f32`. The
LIBERO runs above are of the earlier builds. On their recorded requests (40
per suite, 3 noise draws, `bench/noise_floor.py cmp --gripper-center 0.5
--replay 7`), arm dims, mean max|delta| / mean 1 - cos:

| suite | v0.2.6 vs vla.cpp | v0.3.0 vs vla.cpp | v0.3.0 vs v0.2.6 |
|-------|------------------:|------------------:|-----------------:|
| libero_object | 9.96e-4 / 1.2e-6 | 9.75e-4 / 1.2e-6 | 9.77e-4 / 9.6e-7 |
| libero_spatial | 1.44e-3 / 1.0e-6 | 1.58e-3 / 1.1e-6 | 1.48e-3 / 1.0e-6 |
| libero_goal | 1.07e-3 / 6.9e-7 | 1.08e-3 / 6.8e-7 | 1.04e-3 / 6.5e-7 |
| libero_10 | 1.09e-3 / 2.3e-6 | 1.00e-3 / 1.8e-6 | 1.02e-3 / 2.5e-6 |

The new build sits as far from vla.cpp as the old one and as far from the
old one as from vla.cpp, and no gripper value crosses 0.5 against vla.cpp in
the replayed steps of either. On the gate 12 of the 16 sets moved closer to
vla.cpp (front arm cos 0.9999519 -> 0.9999741, max|delta| 2.1e-3 -> 1.3e-3)
and noslots, the prompt the client never sends, a little further
(0.9997897 -> 0.9997383, bar 0.9995). `VLA_HIP_VIT_FLASH=0` restores the f32
kernel. GR00T N1.7 keeps it: there the same change moved the recorded
requests further from vla.cpp (its ledger).

The closed loop on v0.3.0's code (2026-11-10, `bench/libero.sh` as above,
seed 0, 200 episodes a suite, three runs at a time) lands inside the two
seeds of the earlier builds on every suite:

| suite | v0.3.0 BF16 | earlier BF16, seed 0 / 1 | v0.3.0 int8 DiT | earlier int8 DiT, seed 0 / 1 |
|-------|------------:|-------------------------:|----------------:|-----------------------------:|
| libero_object | 200 | 200 / 200 | 200 | 200 / 199 |
| libero_spatial | 197 | 197 / 196 | 199 | 198 / 199 |
| libero_goal | 197 | 198 / 199 | 198 | 198 / 198 |
| libero_10 | 189 | 189 / 191 | 189 | 191 / 192 |
| all four | 97.9% | 98.1% (mean) | 98.3% | 98.4% (mean) |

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
