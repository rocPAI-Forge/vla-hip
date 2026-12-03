# VLA-Adapter (2 views, 224 px, 8 actions, one pass): 64.2 ms measured, 30.5 ms floor

VLA-Adapter (`vrfai/vla-adapter-libero-gguf`, arch `vla_adapter`) is a tiny-scale
VLA: a fused DINOv2 + SigLIP-SO400M vision tower, a projector into Qwen2.5-0.5B
with 64 action queries, and a 24-block Bridge-Attention head that reads every LM
layer's output. It makes one pass per chunk and returns 8 actions. Its GGUF is
BF16 (2.59 GiB). int8 is not implemented in the engine (the plan had it for the LM
and head; see [docs/new-models.md](new-models.md)), and it has not been measured.

The engine is `src/vla_adapter.c` (dispatch in `src/engine.c`). Its gate is
`tests/run_gate_vla_adapter.sh`, in `make test`.

**Four LIBERO suites are evaluated.** vrfai converts only the LIBERO-Object
finetune; Spatial, Goal and LIBERO-10 were converted locally from the upstream
Pro finetunes, with the same engine and the statistics key of each suite. The
conversion path and the statistics are in
[docs/new-models.md](new-models.md#the-other-libero-suites)
(Chinese: [docs/new-models-zh.md](new-models-zh.md)); the closed loop is in
[LIBERO closed loop](#libero-closed-loop) below.

## Against vla.cpp's CPU engine and its ROCm backend

Front set, 224 px, prompt of 48 tokens. The vla.cpp columns come from one
`bench/vlacpp.sh` session (2026-11-18, vla.cpp `47685d4`; means of 5 CPU and 20
ROCm calls, median of 3 runs). vla-hip's numbers are p50s of HIP-graph replays
from `bench/ab.sh` (median of 3 runs, 15 s idle before each), session
`outputs/ab/20261118-193210.log`.

| cameras | vla.cpp CPU | vla.cpp ROCm | vla-hip BF16 | vs CPU | vs ROCm |
|--------:|------------:|-------------:|-------------:|-------:|--------:|
| 2 | 935.9 ms | 153.8 ms | 64.19 ms (p95 65.25) | 14.6x | 2.4x |
| 1 | 480.7 ms | 83.7 ms | 39.51 ms (p95 40.08) | 12.2x | 2.1x |

The split, 2 views, eager with events at the phase boundaries (median of 3):

| phase | vla.cpp CPU | vla.cpp ROCm | vla-hip BF16 |
|-------|------------:|-------------:|-------------:|
| vision (both towers and the projector) | 565.7 ms | 90.5 ms | 33.46 ms |
| LM (Qwen2.5-0.5B, 24 layers; vla.cpp's "prefix+denoise" is LM and head together) | 370.2 ms | 63.4 ms | 23.57 ms |
| head (Bridge-Attention, 8 chunk rows) | — | — | 7.01 ms |

vla.cpp does not split the LM from the head, so its LM and head share one
column.

Recorded in `docs/perf/history.csv`.

## Roofline

`bench/roofline/roofline.py` on the GGUF, 2 views: floor 30.54 ms (32.7 Hz):
vision 16.90 ms, LM 11.17 ms, head 2.47 ms. The measured 64.2 ms is 48% of that
floor. The vision towers are the largest term in both the floor (16.9 of 30.5
ms) and the measurement (33.5 of 64.2 ms), so the next speed-up would start
there; the ledger does not yet break that phase down further.

## Gate

`tests/run_gate_vla_adapter.sh`: 8 input sets (`tests/data/vla_adapter_gate/`,
with vla.cpp's CPU engine as the reference). All seven dims are compared by
value, cosine ≥ 0.99997 and `max|delta|` ≤ 5.8e-3, with graph == eager bitwise.
The gripper is compared by value and not by sign: its reference values sit
between 0.005 and 0.05 in the gate sets, so a sign test would decide on noise.

vla.cpp's ROCm backend, run through the same `bench/vlacpp.sh` session on the
same inputs (1 view), gives cos 0.9999777 and `max|delta|` 3.1e-3 against its
CPU engine. `bench/vlacpp.sh` marks that PASS by its own check.

## LIBERO closed loop

`bench/libero.sh` with `ARCH=vla_adapter SUITE=libero_object`: vla.cpp's client
and settings, replay 8 (the whole chunk), BF16 weights. There is no noise input,
so the run is one pass, not two noise seeds. The vla.cpp CPU engine runs through
the same server (`--oracle`), with `CLIENT_THREADS=2`. 10 tasks x 20 episodes.

| suite | vla-hip BF16 | vla.cpp CPU, same harness | vla.cpp published (RTX 3090) |
|-------|-------------:|--------------------------:|-----------------------------:|
| libero_object | 195/200 (97.5%) | 196/200 (98.0%) | 191/200 (95.5%) |
| libero_spatial | 196/200 (98.0%) | 196/200 (98.0%) | |
| libero_goal | 195/200 (97.5%) | 195/200 (97.5%) | |
| libero_10 | 191/200 (95.5%) | 183/200 (91.5%) | |

vrfai publishes only the Object GGUF. The other three were converted from the
upstream Pro finetunes on 2026-11-18 (see
[docs/new-models.md](new-models.md#the-other-libero-suites)) and run on
2026-11-18/19 (`outputs/libero/run_vla_adapter_suites.log`). A forward of each
on the existing front set matches vla.cpp's CPU engine inside the gate bar.
vla.cpp published only its LIBERO-Object run for this model.

The published number is vla.cpp's LIBERO-Object run
(`docs/benchmark/libero.md` in vla.cpp, 2026-09-30, RTX 3090, replay 8).

Logs: `outputs/libero/run_vla_adapter.log` (Object) and
`outputs/libero/run_vla_adapter_suites.log` (Spatial, Goal, LIBERO-10). Per-suite
directories `outputs/libero/vla_adapter_<suite>_bf16/` and `..._oracle/`.

## Noise floor on recorded requests

`bench/noise_floor.py` on the 40 requests recorded in the LIBERO-Object run
(`outputs/libero/vla_adapter_rec_libero_object/`). The reference is vla.cpp's
CPU engine. `outputs/noise/vla_adapter_cmp.txt`:

| comparison | mean / worst max\|delta\| (arm dims 0-5) | mean 1 - cos |
|------------|-----------------------------------------:|-------------:|
| noise draw vs reference | 0 / 0 | 0 |
| vla-hip vs reference | 2.79e-3 / 4.47e-3 | 5.3e-6 |

As for TurboVLA, the noise draw is zero by construction: VLA-Adapter takes no
noise, and two draws give bitwise-identical chunks.

The gripper (dim 6) is reported separately, since its decision boundary is not
fixed by the gate. Over the 8 replayed steps of all 40 chunks:

- Across 0: 9 sign flips, all where the reference gripper is within 1.6e-3 of
  zero (168 of 320 steps have |gripper| < 0.01), so both engines call those
  steps 0. The largest gripper difference is 6.5e-3, the mean 7.9e-4.
- Across 0.5: no flips.

Reproduce: `bench/noise_floor.py run` with `--oracle` for the reference and
without it for vla-hip, then `cmp` with `--arm 0-5 --gripper-center 0.5 --replay 8`
(the script's docstring has the exact commands).
