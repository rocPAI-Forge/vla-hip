# X-VLA (2 views, 224 px, 50 tokens, 30 actions, 10 steps): 115.0 ms measured, 51.5 ms floor

X-VLA (`2toINF/X-VLA-Libero`, arch `xvla`) is a LIBERO policy: a DaViT vision
tower (Florence-2's, four stages of window and channel attention) on the main
view, a 12-layer BART encoder over the main view's 50 image tokens and the
50-token task text, and a 24-block DiT with full self-attention over 262 rows:
30 action tokens, 200 context rows (the encoder's output through `vlm_proj`
and the wrist view's DaViT tokens through `aux_proj`, unused aux slots
padded) and the domain's 32 soft prompts. Ten Euler steps produce a 30-step,
20-dim chunk (position, rotation 6D, gripper, then ten unused dims); the
engine applies the sigmoid to the gripper channels 9 and 19 as the checkpoint
does. Domain 3 is LIBERO's (`VLA_XVLA_DOMAIN` overrides it). One checkpoint
covers all four suites.

The engine is `src/xvla.c` and the X-VLA kernels at the end of
`kernels/vla_kernels.hip` (im2col for the stage convolutions, the window
gather / scatter, 32-channel group attention, the depthwise-conv residuals).
The weights are the GGUF Embodied.cpp's `scripts/convert_xvla_to_gguf.py`
writes from the Hugging Face checkpoint (`/home/amd/HF-MODELS/xvla-libero/xvla-libero.gguf`,
3.4 GB, F32). vla.cpp has no X-VLA model, so the numeric reference is
Embodied.cpp's CPU `xvla-parity` (commit `156bed1`) with its F32 weights
(`VLA_XVLA_F32_WEIGHTS=1`).

## Gate

`tests/run_gate_xvla.sh`, 8 input sets from `tests/gen_xvla_gate.py`: the
scene of `tests/data/front` resized to 224 px and a centre crop as the wrist
view, swapped views, a brightened pair, random pixels and one view, four
LIBERO instructions through the checkpoint's BART tokenizer (padded to 50
with id 1), a LIBERO-like state and N(0, 1) noise. Bars on the 10 real dims:
BF16 cos >= 0.99999 and max|delta| <= 1e-2, int8 DiT 0.99998 and 2e-2; graph
equal to eager in all 16 runs. On 2026-12-06, arm (position and rotation 6D,
dims 0-8) and gripper (dim 9, after the sigmoid) max|delta| against the F32
reference:

| set | BF16 arm | BF16 gripper | int8 DiT arm | int8 DiT gripper | Embodied.cpp BF16 arm | noise draw arm |
|-----|---------:|-------------:|-------------:|-----------------:|----------------------:|---------------:|
| front | 8.2e-4 | 2.4e-3 | 2.4e-3 | 8.2e-3 | 8.9e-4 | 6.9e-4 |
| state1 | 4.8e-4 | 2.9e-3 | 3.0e-3 | 3.9e-3 | 6.6e-4 | 7.3e-4 |
| bowl | 6.3e-4 | 9.3e-4 | 1.2e-3 | 2.3e-3 | 5.3e-4 | 8.3e-4 |
| drawer | 7.3e-4 | 1.7e-3 | 1.6e-3 | 2.6e-3 | 5.7e-4 | 8.3e-4 |
| swapviews | 5.0e-4 | 2.3e-3 | 2.0e-3 | 3.0e-3 | 5.4e-4 | 1.4e-3 |
| bright | 7.1e-4 | 2.0e-3 | 1.2e-3 | 4.0e-3 | 7.5e-4 | 4.3e-4 |
| randimg | 5.6e-4 | 2.1e-3 | 1.4e-3 | 5.7e-3 | 5.7e-4 | 1.2e-3 |
| oneview | 7.5e-4 | 4.9e-3 | 1.6e-3 | 9.8e-3 | 6.5e-4 | 7.6e-4 |

Worst cosine over the 10 dims: BF16 0.9999990, int8 0.9999948 (`vk_gemm_i8_wide`, below). "Embodied.cpp
BF16" is its own default path (`ref_bf16.f32`) against its F32 weights; vla-hip
BF16 lands as far from the reference as that. "Noise draw" is vla-hip BF16
on the same inputs with another noise (seed 12345) against its own output:
X-VLA's chunk barely moves with the noise, so this floor is small, the same
order as the BF16 distance, and int8's arm distance is 1.5-4x it. The
gripper is compared after the sigmoid. The client thresholds it at 0.5,
and the reference's gripper passes within 0.007 of that (front). Over the
8 x 30 steps BF16 never lands on the other side of 0.5 from it; int8 does
once, at that step (reference 0.4926, int8 0.5008).

The DiT's attention runs on `vk_flash_attn` (fp16 q / k / v on WMMA, f32
softmax). On the 8 sets it lands at the same distance as the f32 kernel
(worst 4.9e-3 against 4.7e-3, arm 4.8e-4 to 8.2e-4 against 5.1e-4 to 8.6e-4)
and saves 7.7 ms (`bench/ab.sh` p50 122.71 ms on `7912bff`, the first
measurement, the tree of `691fce6`, to 115.05; both sessions in `docs/perf/history.csv`);
`VLA_HIP_ATTN_F32=1` selects the f32 kernel, which passes
the gate too.

## Against Embodied.cpp's CPU engine

Front set, 2 views, 50 tokens, 30 actions, 10 steps. vla.cpp has no X-VLA,
and Embodied.cpp's HIP build of it was not timed here, so there is no ROCm
column. The CPU numbers are one `xvla-parity` predict each (8 threads, its
`min(cores, 8)`), median of 3 process runs on 2026-12-06
(`tests/gen_xvla_gate.py --ref GGUF --time front`). vla-hip's numbers are
p50s of 30 HIP-graph replays from `bench/ab.sh` (median of 3 runs, 15 s
idle), session `outputs/ab/xvla_2cd9acd.log` on 2026-12-06 (`2cd9acd`).
The BF16 outputs are those of `6a9ee74`, whose session gave 115.05 ms.

| engine | latency | vs vla-hip BF16 |
|--------|--------:|----------------:|
| Embodied.cpp CPU, BF16 weights | 2120.8 ms | 18.4x |
| Embodied.cpp CPU, F32 weights (the gate's reference) | 3061.1 ms | 26.6x |
| vla-hip BF16 | 115.02 ms (p95 118.01) | 1.0x |
| vla-hip int8 DiT | 122.07 ms (p95 125.41) | 0.94x |

vla-hip's eager phase split, events at the boundaries:

| phase | BF16 | int8 DiT |
|-------|-----:|---------:|
| vision (DaViT, 2 views) | 22.43 | 22.42 |
| prefix (BART encoder, projections) | 3.29 | 3.30 |
| denoise (24 blocks x 10 steps) | 89.81 | 96.93 |

int8 is `VLA_HIP_EXPERT_I8=1`, the DiT block GEMMs only, and it is slower
than BF16 here. The DiT runs 262 rows. The BF16 GEMMs take
`vk_gemm_packed_wide`, built for hundreds of rows. vla-hip's int8 kernel
before this model (`vk_gemm_packed_ex` on `vk_quant_pack_i8` weights) is the
short-row one, 192 rows at most, so each GEMM ran as two 131-row calls that
each streamed the weights: 192.50 ms (session `outputs/ab/xvla_6a9ee74.log`).
`vk_gemm_i8_wide` is the wide kernel on the int8 weights
(`k_gemm_bf16_wide` templated on the weight type; each byte becomes bf16(u -
128) exactly before the MMA and the row scale multiplies the sum): 122.07 ms.
It stays behind BF16 because at 262 rows the DiT GEMMs sit at the ridge, not
under the memory roof, and the byte-to-bf16 conversion takes VALU issue slots
from the WMMA loop that halving the weight bytes does not pay back. So int8
is not a speed option for X-VLA; BF16 is the default as for every model. The
bf16 instantiations of the templated kernel compile as before: against the
build before it, 204 of 212 outputs are bitwise equal, and the 8 that move are
X-VLA's int8 ones. All three sessions are in `docs/perf/history.csv`.

## Roofline

`bench/roofline/roofline.py` on the GGUF, 2 views: floor 51.52 ms (vision
8.63, prefix 1.64, denoise 41.25), so the measured 115.0 ms is 45% of
roofline. The DiT's four GEMMs per block are 37.3 ms of the denoise floor
(262 rows, arithmetic intensity 150-200, just under the ridge of gfx1151's
measured ceilings, so the model counts them memory-bound), attention 4.0 ms. Measured with `rocprofv3` (11 predicts minus
1, eager, before the switch to flash attention): the wide GEMMs 82.7 ms per
predict at about 20 TFLOP/s, f32 attention 19.5 ms (81 us per 262 x 262 x 16
head call; flash attention took 7.7 ms off), layernorm 4.4 ms (568 calls),
and the DaViT's own kernels (window and channel attention, depthwise convs,
im2col, GELU) 7.2 ms. Vision is 2.6x its floor: its first two stages run
3136 and 784 rows per view at 256 and 512 channels, GEMMs short in K. The
DiT GEMMs run at about half their floor's speed; that and vision are the
headroom.

## LIBERO

`ARCH=xvla bench/libero.sh` runs `python/xvla_libero.py`, the official
evaluator's protocol as Embodied.cpp's reference rollout
(`scripts/rollout_xvla_reference.py`) mirrors it:

- 256 px renders; the agent view rotated 180 degrees, the wrist view as
  rendered; both resized to 224 px with PIL bicubic on uint8.
- The state is [end-effector position, the controller orientation matrix's
  first two columns, 0] then ten zeros; domain 3.
- Absolute end-effector control (`use_delta = False` after 10 settling steps
  with the gripper at 0); each chunk row becomes [position, rotation 6D to
  axis-angle, +1 if gripper > 0.5 else -1]; the whole 30-step chunk is
  replayed.
- Step caps 220 / 280 / 300 / 520, env seed 42, init state = episode index.
  Ten tasks, 20 episodes each, 200 episodes per suite per run.

The initial noise is N(0, 1) [30][20] from torch's CPU generator, seeded with
the SHA256 hash of the observation that Embodied.cpp's client uses for X-VLA;
`--noise-seed N` mixes `0x9E3779B1 * N` into it, which gives the second seed.
`--oracle` serves the same client from Embodied.cpp's CPU engine
(`make xvla-oracle`, `tools/xvla_oracle.cpp`, `python/xvla_oracle.py`; its
default BF16 weights, the output of `xvla-parity` bit for bit), one run.

Embodied.cpp's own C++ LIBERO client sends `domain_id = 0` for X-VLA: nothing
in its LIBERO path sets the observation's `domain_id`. The checkpoint's
LIBERO domain is 3, which its reference rollout and this client use.

Runs of 2026-12-06, `outputs/libero/xvla_libero_<suite>_{bf16,bf16s1,i8,i8s1,oracle}`:
BF16 on `6a9ee74` (its outputs are bitwise those of this branch's head),
int8 on `2cd9acd` (`vk_gemm_i8_wide`).

Successes out of 200 per run:

| suite | BF16 s0 / s1 | int8 DiT s0 / s1 | Embodied.cpp CPU | Embodied.cpp published, C++ BF16 | official PyTorch (Embodied.cpp's archive) |
|-------|-------------:|-----------------:|-----------------:|------------------:|------------------:|
| libero_spatial | 192 / 193 | 194 / 190 | 191 | 96% | 100% |
| libero_object | 196 / 196 | 196 / 195 | 196 | 99% | 100% |
| libero_goal | 193 / 198 | 195 / 194 | 192 | 95% | 99% |
| libero_10 | 195 / 193 | 193 / 193 | 195 | 97% | 100% |
| all four | 776 / 780 of 800 | 778 / 772 | 774 | 96.75% | 99.75% |

The published columns are Embodied.cpp's `eval/XVLA_LIBERO_VALIDATION.md`:
its C++ BF16 engine at seed 42 and the official PyTorch policy in a seed-7
archive, 100 episodes per suite each (10 per task), not this harness. The
four vla-hip runs span 772 to 780 of 800 (96.5% to 97.5%), and Embodied.cpp's
CPU engine through the same client scores 774, inside that range. The failures sit on the
same tasks in every run, the CPU engine's included: libero_spatial task 4
(2 to 5 of 20 per run), libero_object task 5 (2 each), libero_10 task 3 (3
to 4). So the gap to the official PyTorch archive's 99.75% is not the
engine. It would be the harness or the sample: this client, this machine's
LIBERO and MuJoCo, seed 42 against 7, and 200 episodes against 100. It
matches Embodied.cpp's own C++ BF16 result (96.75%).

### Noise floor on recorded requests

`bench/noise_floor.py` on the first 40 requests of each suite's BF16 seed-0
run (`--record`, every 10th request), three noise draws each, against
Embodied.cpp's CPU (`--xvla-oracle`, BF16 weights) on the same image, text,
state and noise; arm dims 0 to 8 (position and rotation 6D) over the 30-step
chunk; int8 on `vk_gemm_i8_wide` (`2cd9acd`). Mean max|delta| (worst), and the distance between two noise draws of
the CPU engine:

| suite | BF16 vs CPU | int8 vs CPU | CPU, noise draw s0 vs s1 | ratio BF16 / int8 |
|-------|------------:|------------:|-------------------------:|------------------:|
| libero_spatial | 3.34e-4 (1.1e-3) | 1.10e-3 (1.9e-3) | 1.25e-3 | 3.7x / 1.1x |
| libero_object | 2.95e-4 (5.8e-4) | 9.87e-4 (2.6e-3) | 1.44e-3 | 4.9x / 1.5x |
| libero_goal | 3.68e-4 (1.1e-3) | 1.06e-3 (2.1e-3) | 1.36e-3 | 3.7x / 1.3x |
| libero_10 | 3.99e-4 (1.6e-3) | 1.01e-3 (3.5e-3) | 1.08e-3 | 2.7x / 1.1x |

The gripper (dim 9) lands on the other side of 0.5 from the CPU engine in
none of the 480 chunks, for BF16 or int8. As on the gate sets, X-VLA's chunk
moves little with the noise (about 1e-3), so the ratios are small next to
the other models' (XR0 14-21x). BF16 is a quarter to a third of a noise draw
from the CPU engine. int8 is about one noise draw from it, and its episodes
score as BF16's do.
