# Xiaomi-Robotics-0 (2 views, 256 px, 148 tokens, 30 actions, 5 steps): 84.5 ms measured, 56.4 ms floor

Xiaomi-Robotics-0 (`XiaomiRobotics/Xiaomi-Robotics-0-LIBERO`, arch `xr0`) is a
LIBERO policy: a Qwen3-VL-4B backbone (24-layer vision tower, 36 LM layers)
and a 16-layer DiT that cross-attends to LM layers 20-35. Five Euler steps
produce a 30-step, 32-dim chunk. The engine decodes `mean + std * a`. One
checkpoint covers all four suites.

The engine is `src/xr0.c`. Weights are `xr0.gguf` plus `xr0-mmproj.gguf`
beside it. vla.cpp has no XR0 model, so the numeric reference is Embodied.cpp's
CPU `xr0-parity` (commit `156bed1`). The gate is `tests/run_gate_xr0.sh`, 8
input sets: one synthetic (`front`) and seven recorded from the LIBERO runs
(`tests/gen_xr0_gate.py`: two each of spatial, object and goal, one of
libero_10). On 2026-11-20, over the eight, BF16 worst cosine 0.9999981 and
max|delta| 7.9e-3, int8 DiT 0.9999923 and 7.7e-3, graph equal to eager in
all 16 runs.

## Against Embodied.cpp's CPU engine

Front set, 2 views, 148 tokens, 30 actions, 5 steps. Embodied.cpp has no HIP
build of this model timed here, so there is no ROCm column. The CPU numbers
are one `xr0-parity` predict each, median of 3 runs on 2026-11-20.
vla-hip's numbers are p50s of 30 HIP-graph replays from `bench/ab.sh`
(median of 3 runs, 15 s idle), session `outputs/ab/20261124-141356.log` on
2026-11-24, a clean tree (`v0.3.4-29-g6e56c4f`; the first measurement, 85.85 / 79.23 ms
on `v0.3.4-15-g811cd39`, is in `docs/perf/history.csv`; the 1.4 ms between them is
the DiT launch cut XR1 brought, outputs bitwise).

| engine | latency | vs vla-hip BF16 |
|--------|--------:|----------------:|
| Embodied.cpp CPU | 1174.7 ms | 13.9x |
| vla-hip BF16 | 84.47 ms (p95 86.29) | 1.0x |
| vla-hip int8 DiT | 78.48 ms (p95 79.79) | 1.08x |

`xr0-parity` splits the same predicts into vision 301.3 ms and inference
(LM + DiT) 868.0 ms. vla-hip's eager phase split, events at the boundaries:

| phase | BF16 | int8 DiT |
|-------|-----:|---------:|
| vision | 14.83 | 14.84 |
| LM (prefix) | 46.12 | 46.84 |
| DiT (denoise) | 23.17 | 16.69 |

int8 is `VLA_HIP_EXPERT_I8=1`: the DiT GEMMs only. The LM stays BF16, which is
why the prefix phase does not move. Recorded in `docs/perf/history.csv`.

## Roofline

`bench/roofline/roofline.py` on the GGUF, 2 views, 20 text tokens (148 with
the image pads): floor 56.35 ms. The LM weight read is 35.36 ms of that, and
the measured prefix is 46.12 ms, 1.3x that floor. Vision is 14.83 against
8.17, the DiT 23.17 against 12.83. The gap is short GEMMs and f32 attention,
not a kernel that is far off the roof, so XR0's own pass did not change kernels
(the later launch cut shared with XR1 is the 1.4 ms above).

## LIBERO

`ARCH=xr0 bench/libero.sh` runs `python/xr0_libero.py`: 256 px, both cameras
rotated 180 degrees, relative control, replay 10 of the 30-step chunk, step
caps 220 / 280 / 300 / 520. Ten tasks, 20 episodes each, 200 episodes per
suite per run. The initial noise is torch Philox in bf16, hashed from the
observation; `--noise-seed N` mixes `0x9E3779B1 * N` into that hash, which
gives the second seed. This machine's torch is CPU-only, so the sequence is
not the CUDA Philox sequence behind the published rates. `--oracle` serves
the same client from Embodied.cpp's CPU `xr0-parity` (through
`tools/xr0_oracle.cpp`, `python/xr0_oracle.py`), one run. Runs of
2026-11-20, `outputs/libero/xr0_libero_<suite>_{bf16,bf16s1,i8,i8s1,oracle}`.

Successes out of 200 per run:

| suite | BF16 s0 / s1 | int8 DiT s0 / s1 | Embodied.cpp CPU | paper |
|-------|-------------:|-----------------:|-----------------:|------:|
| libero_object | 200 / 199 | 198 / 199 | 199 | 100% |
| libero_spatial | 197 / 198 | 197 / 195 | 196 | 98.8% |
| libero_goal | 198 / 196 | 195 / 196 | 195 | 98.8% |
| libero_10 | 190 / 189 | 188 / 189 | 193 | 97.2% |
| all four | 785 / 782 of 800 | 778 / 779 | 783 | 98.7% |

The paper column is Xiaomi's published LIBERO average (Embodied.cpp's
recount of the official protocol: CUDA noise, 500 episodes per suite). The
two BF16 seeds differ by 3 episodes of 800, as BF16 and int8 do, and the CPU
engine lands between them. The one suite where vla-hip trails is libero_10:
189 to 190 of 200 against the CPU engine's 193 and the paper's 97.2%
(194). Three or four episodes is about one binomial standard deviation of a
200-episode run at 95% (3.1); the noise floor below shows the engines
agreeing on the actions, so this is a result to repeat rather than explain.
The other suites are within three episodes of the paper and the CPU engine.

### Noise floor on recorded requests

`bench/noise_floor.py` on 35 to 40 requests recorded from each suite's run
(`--record`), three noise draws each, arm dims 0 to 5 over the 30-step chunk,
against Embodied.cpp's CPU on the same image, text, state and noise. Mean
max|delta| (worst), and the distance between two noise draws of the CPU
engine:

| suite | BF16 vs CPU | int8 vs CPU | CPU, noise draw s0 vs s1 | ratio BF16 / int8 |
|-------|------------:|------------:|-------------------------:|------------------:|
| libero_object | 2.43e-3 (6.5e-3) | 2.76e-3 (6.2e-3) | 3.42e-2 | 14x / 12x |
| libero_spatial | 2.49e-3 (5.1e-3) | 2.83e-3 (8.3e-3) | 5.11e-2 | 21x / 18x |
| libero_goal | 2.39e-3 (1.3e-2) | 3.16e-3 (3.6e-2) | 4.97e-2 | 21x / 16x |
| libero_10 | 2.09e-3 (4.1e-3) | 2.52e-3 (5.7e-3) | 3.51e-2 | 17x / 14x |

int8 against BF16 is 2.5e-3 to 3.0e-3 on average. The gripper (dim 6) crosses
0 against the CPU engine in one request of the first ten steps (libero_object,
BF16) and in none of the others. One int8 chunk in libero_goal reaches 3.6e-2,
just over the gate's 3e-2 bar; the mean is 3.2e-3, and the same suite's int8
episodes score the same as BF16's.
