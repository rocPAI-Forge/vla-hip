# TurboVLA (2 views, 256 px, 12 actions, one pass): 10.8 ms measured, 3.05 ms floor

TurboVLA (`vrfai/turbovla-libero-gguf`, arch `turbovla`) is a LIBERO policy
built from DINOv3 ViT-B/16 (two views at 256 px), BERT-base for the
instruction, six Grounding-DINO-style bi-attention fusion layers and a 3-layer
ACT decoder. It makes one forward pass per chunk (no denoising) and returns 12
normalized 7-dim actions. Its GGUF is F32 (822 MiB). int8 is not implemented in the
engine; nothing in the format rules it out, and it has not been measured.

The engine is `src/turbovla.c` (dispatch in `src/engine.c`). Its gate is
`tests/run_gate_turbovla.sh`, in `make test`.

## Against vla.cpp's CPU engine and its ROCm backend

Front set, 2 views, 8 text tokens, 12 actions. The vla.cpp columns come from one
`bench/vlacpp.sh` session (2026-11-18, vla.cpp `47685d4`; means of 5 CPU and 20
ROCm calls, median of 3 runs). vla-hip's numbers are p50s of 30 HIP-graph
replays from `bench/ab.sh` (median of 3 runs, 15 s idle before each), session
`outputs/ab/20261118-192241.log`.

| engine | latency | vs vla-hip BF16 |
|--------|--------:|----------------:|
| vla.cpp CPU (16 threads) | 123.0 ms | 11.4x |
| vla.cpp ROCm | 33.9 ms | 3.1x |
| vla-hip BF16 | 10.80 ms (p95 11.14) | 1.0x |
| vla-hip int8 | n/a (not implemented, not measured) | |

vla.cpp does not time TurboVLA's phases (its output reports `vision=0.00`), so
the split below is vla-hip's alone.

| phase (vla-hip BF16, eager, events at the boundaries) | ms |
|-------------------------------------------------------|---:|
| vision (DINOv3 x 2 views, 261 tokens each) | 6.11 |
| fusion (BERT and six fusion layers, text enhancers; the prefix phase) | 3.63 |
| decoder (ACT, 12 queries, relu/relu/tanh head) | 0.71 |

Recorded in `docs/perf/history.csv` (`bench/perf_history.py record`).

## Roofline

`bench/roofline/roofline.py` on the GGUF, 2 views: floor 3.05 ms (327 Hz):
vision 2.27 ms, fusion 0.66 ms, decoder 0.12 ms. The measured 10.8 ms is 28% of
that floor. The plan's target (under 10 ms, a policy rate above 100 Hz, in
[docs/new-models.md](new-models.md#1-turbovla)) is not met.

The gap is mostly the fusion GEMMs and their attention: they run in f32 (the
fusion projections, both bi-attention directions and the text enhancers).
A BF16 path for them is a recorded future optimization. It would change the
default outputs, so it belongs in a minor release with its own noise-floor
check.

## Gate

`tests/run_gate_turbovla.sh`: 8 input sets (`tests/data/turbovla_gate/`, with
vla.cpp's f32 CPU engine as the reference). The arm dims must have cosine
≥ 0.9999 and `max|delta|` ≤ 3e-2; the gripper is compared by sign at 0.05
(TurboVLA's gripper is not a 0/1 signal; the closest reference value is
0.076). Current result: arm cos ≥ 0.99991, `max|delta|` ≤ 4.6e-3, and
graph == eager bitwise.

The ROCm backend, run through the same `bench/vlacpp.sh` session as a sanity
check of vla.cpp itself, matches its CPU engine on these inputs to
cos 1.0000000, `max|delta|` 7.7e-7.

## LIBERO closed loop

`bench/libero.sh` with `ARCH=turbovla`: vla.cpp's client and settings, replay
12 (the whole chunk), BF16 weights. TurboVLA has no noise input, so each suite
runs once: two noise seeds do not apply. The vla.cpp CPU engine runs through
the same server (`--oracle`), with `CLIENT_THREADS=2`. Each suite is 10 tasks
x 20 episodes.

| suite | vla-hip BF16 | vla.cpp CPU, same harness | vla.cpp published (RTX 3090) |
|-------|-------------:|--------------------------:|-----------------------------:|
| libero_spatial | 196/200 (98.0%) | 198/200 (99.0%) | — |
| libero_object | 200/200 (100.0%) | 200/200 (100.0%) | 200/200 (100.0%) |
| libero_goal | 197/200 (98.5%) | 195/200 (97.5%) | — |
| libero_10 | 185/200 (92.5%) | 188/200 (94.0%) | — |

The published column is vla.cpp's LIBERO-Object run (`docs/benchmark/libero.md`
in vla.cpp, 2026-09-30, RTX 3090, replay 12); vla.cpp published no other
TurboVLA suite. The model card (`H-EmbodVis/TurboVLA`, the GGUF's README) gives
no LIBERO numbers. The one checkpoint is trained on all four suites, so each
suite's row comes from the same weights.

Logs: `outputs/libero/run_turbovla.log`, per-suite directories
`outputs/libero/turbovla_<suite>_bf16/` and `..._oracle/`.

## Noise floor on recorded requests

`bench/noise_floor.py` on the requests recorded in each suite
(`outputs/libero/turbovla_rec_<suite>/`, 40 per suite, 160 in all). The
reference is vla.cpp's CPU engine. `outputs/noise/turbovla_cmp.txt`:

| comparison | mean / worst max\|delta\| (arm dims 0-5) | mean 1 - cos |
|------------|-----------------------------------------:|-------------:|
| noise draw vs reference | 0 / 0 | 0 |
| vla-hip vs reference | 1.43e-3 / 4.09e-3 | 2.1e-6 |

The noise-draw row is zero because TurboVLA takes no noise: the two draws
produce bitwise-identical chunks (checked on every recorded request). The
noise-floor test therefore has no noise to compare against. What it can say:
vla-hip's arm actions sit within 4.1e-3 of vla.cpp's CPU actions on every
recorded chunk, and the gripper (sign at 0, first 12 steps of 160 chunks)
flips once.

Reproduce: `bench/noise_floor.py run` per suite with `--oracle` for the
reference and without it for vla-hip, then `cmp` (see the script's docstring).
