# vla-hip

HIP inference engine for **Vision-Language-Action (VLA)** policies on **AMD GPUs**.
Same family as [h3-hip.c](https://github.com/alexhegit/h3-hip.c) and
[FoundationStereo-hip.c](https://github.com/alexhegit/FoundationStereo-hip.c):
one tree, ROCm-only, no ggml multi-backend.

Correctness oracle and GGUF packaging stay with
[VinRobotics/vla.cpp](https://github.com/VinRobotics/vla.cpp). This repo owns the
AMD path: residency, short-sequence GEMM/attention, and fused denoise steps.

Paper: [arXiv:2612.13120](https://arxiv.org/abs/2612.13120), *vla-hip:
Real-Time Vision-Language-Action Inference on an AMD APU with HIP Kernels and
Reference-Gated Numerics* (Alex He, Andy Luo); project page
[rocpai-forge.github.io/vla-hip](https://rocpai-forge.github.io/vla-hip/).

![LIBERO-10 task 3 on one Ryzen AI Max+ 395: pi0.5, SmolVLA and GR00T N1.7 on vla.cpp's CPU engine, vla-hip BF16 and vla-hip int8, with each engine's policy rate, GPU and CPU](docs/img/libero10_grid_t3.webp)

Three VLA models on one Strix Halo, in LIBERO's closed loop at 4× speed:
vla.cpp's CPU engine fills all 16 cores at 0.6-1.9 Hz, vla-hip runs on the
GPU at 7.5-21 Hz and keeps the CPU almost free
([more below](#on-the-robot-libero-10-against-the-clock); a 2.2 MB
[GIF](docs/img/libero10_grid_t3.gif) and a
[still](docs/img/libero10_grid_t3_hz.jpg) for slides).

## Releases

- **[v0.4.1](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.4.1)** (latest, 2026-12-09): documents, the paper and bench scripts; the engine is v0.4.0's, with its outputs bit for bit.
  - The technical report, [arXiv:2612.13120](https://arxiv.org/abs/2612.13120), in [paper/](paper/): its LaTeX source (v2, which corrects v1's description of FlashRT's ROCm backends), figures (`paper/figures.py`) and raw logs (`paper/data`), with the scripts behind them: `bench/ablation.sh` (the ablation ladder), `bench/energy.sh` (energy per inference from package power) and `bench/lerobot_baseline.py` (LeRobot's PyTorch on this GPU).
  - The G1 demo: questions and answers ([docs/g1-demo-faq.md](docs/g1-demo-faq.md)), notes on taking it from simulation to a physical robot ([docs/g1-real2sim2real.md](docs/g1-real2sim2real.md)), both also in Chinese, and how often to call the VLA (`bench/gr00t_sonic_hz.sh`).
  - The project is named vla-hip, at `rocPAI-Forge/vla-hip`; [NOTICE](NOTICE) lists third-party code and test data with their licences, and [CITATION.cff](CITATION.cff) cites the software and the report.
  - Checks: clean build and `make HIP_ARCH=gfx1151 test` pass; `tests/bitwise.sh` against a build of v0.4.0: 132 of 132 outputs bit for bit (LingBot-VA's recorded sessions are not on this machine and are skipped on both sides); a `bench/ab.sh` session of every set against v0.4.0, within 1.7% on all 31 cases, recorded in [docs/perf/history.csv](docs/perf/history.csv) (`v0.4.0-31-g83bc158`, 125 rows).
- **[v0.4.0](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.4.0)** (2026-12-06): eleven models, seven of them new since v0.3.4; v0.4.0-rc1's outputs bit for bit (all 196).
  - New since rc1: [X-VLA](docs/xvla.md) (DaViT vision, BART encoder, a 24-block soft-prompted DiT; gated against Embodied.cpp's CPU engine with F32 weights) and [LingBot-VLA-V2](docs/lingbot-vla2.md) (Qwen3-VL-4B with a 36-layer MoE action expert; gated against the upstream PyTorch policy), both behind the `vla_hip_*` API. With rc1's TurboVLA, VLA-Adapter, Xiaomi-Robotics-0, Xiaomi-Robotics-1 and LingBot-VA, the whole v0.4.0 batch of [docs/new-models.md](docs/new-models.md) is in.
  - Closed loops: X-VLA on LIBERO, 776 / 780 of 800 in BF16 over two seeds and 778 / 772 with int8 DiT, against 774 for Embodied.cpp's CPU engine in the same harness. LingBot-VLA-V2 on RoboTwin 2.0 `beat_block_hammer`, 10 of 10 seeds with the post-trained checkpoint, on the raw frames and on frames denoised by OIDN 2.5.1 on the GPU.
  - RoboTwin 2.0 on an AMD machine, [docs/robotwin.md](docs/robotwin.md) (Chinese: [docs/robotwin-zh.md](docs/robotwin-zh.md)): setup, a curobo stub, and denoising with OIDN 2.5.1's HIP device (`python/oidn_denoise.py`, `--denoise hip`), since sapien's own denoiser needs CUDA.
  - Where every GGUF comes from, [docs/gguf-provenance.md](docs/gguf-provenance.md): nine vrfai-published files (six models), and sixteen converted here from upstream checkpoints, with converter, command and sha256, kept as private Hugging Face copies.
  - Checks: clean build and `make HIP_ARCH=gfx1151 test` pass (every gate, int8 paths and LingBot-VA's three gates included); `tests/bitwise.sh` against a build of v0.4.0-rc1: 196 of 196 outputs bit for bit equal, 32 new (LingBot-VLA-V2's and X-VLA's sets, BF16 and int8); a `bench/ab.sh` session of every set and LingBot-VA recorded in [docs/perf/history.csv](docs/perf/history.csv) (`v0.4.0-rc1-22-gef16d78`, 129 rows), within 1% of the latency table below.
  - Not in v0.4.0: CDNA ports; vla.cpp rows for the models vla.cpp lacks; RoboTwin beyond one task and its published protocol.
- **v0.4.0-rc1** (pre-release, 2026-12-03): five new models in one checkpoint, each with its ledger and gate.
  - [TurboVLA](docs/turbovla.md), [VLA-Adapter](docs/vla-adapter.md), [Xiaomi-Robotics-0](docs/xr0.md) and [Xiaomi-Robotics-1](docs/xr1.md) behind the same `vla_hip_*` API (`engine.c` dispatches on `general.architecture`); [LingBot-VA](docs/lingbot-va.md), a world-action model on its own graph family (`lingbot-hip`, `liblingbot_hip.so`: transformer, VAE encoder and UMT5-XXL text encoder on the GPU, a Python closed loop, `python/lingbot_libero.py`).
  - Checks: clean build and `make HIP_ARCH=gfx1151 test` pass (every model's gate, LingBot-VA's transformer, VAE and text-encoder gates, int8 paths included); `tests/bitwise.sh` against a build of v0.3.4: the 52 outputs of the models v0.3.4 had (SmolVLA, pi0.5, GR00T N1.7, VLA-JEPA) are bit for bit equal, the other 144 of the 196 are new models; a `bench/ab.sh` session of every set recorded in [docs/perf/history.csv](docs/perf/history.csv) (`v0.3.4-60-gc145642`, 109 rows; LingBot-VA 5.77 s BF16 and 5.33 s int8 per predict with the cache full).
  - LIBERO closed loops as in the table above (LingBot-VA on LIBERO-10: 389/400 BF16 and 382/400 int8 over two seeds against the published 98.5%); Xiaomi-Robotics-1 on RoboCasa. X-VLA is not in this checkpoint.
  - Not in rc1: a vla.cpp comparison for LingBot-VA (vla.cpp has no engine for it), CDNA ports, and any model the batch did not finish.
- **[v0.3.4](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.3.4)** (2026-11-17): documents, demos and bench scripts; the engine is v0.3.1's, with its outputs bit for bit (all 52).
  - The G1 demo set up from scratch on a Strix Halo with one script, checked from a fresh clone ([docs/g1-demo.md](docs/g1-demo.md)), and its three engines side by side on one clock (`bench/gr00t_sonic_grid.py`, [above](#on-a-humanoid-gr00t-n17-drives-a-simulated-unitree-g1)).
  - The LIBERO-10 side-by-side videos re-recorded in real time, each panel with its policy rate, GPU and the engine's CPU cores; task 3 at the top of this page.
- **[v0.3.3](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.3.3)** (2026-11-16): a simulation demo; the engine is v0.3.1's, with its outputs bit for bit (all 52).
  - GR00T N1.7's G1 checkpoint drives a simulated Unitree G1 in real time through Isaac-GR00T's policy-server protocol, against vla.cpp's ROCm and CPU engines behind the same server ([above](#on-a-humanoid-gr00t-n17-drives-a-simulated-unitree-g1)).
  - `python/vla_hip_gr00t_server.py --oracle` serves vla.cpp's engine in vla-hip's place; its replies add the server's own time split.
  - `bench/gr00t_sonic_demo.sh` records the runs and builds the web page; the page is attached to the release.
- **[v0.3.2](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.3.2)** (2026-11-13): documents only; the engine is v0.3.1's, with its outputs bit for bit (all 52).
  - The LIBERO-10 side-by-side videos re-recorded on v0.3.1: vla-hip reaches LIBERO's success check 1.5-3.3× sooner than vla.cpp's CPU engine (pi0.5: 14-26 s against 47-71 s).
  - All four models remeasured in one `bench/ab.sh` session (2026-11-12), within run to run of the README's rows.
  - Every runtime switch the code reads is documented ([docs/smolvla.md](docs/smolvla.md#runtime-switches)), and the Chinese GEAR-SONIC page is in step with the English one.
- **[v0.3.1](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.3.1)** (2026-11-12)
  - VLA-JEPA 48.8 -> 47.5 ms with 2 views (int8 DiT 47.3 -> 46.1) against v0.3.0 in one session, from its LM's o and down in five-fragment row blocks.
  - One view: 35.4 -> 34.9 ms (int8 DiT 34.2 -> 33.5), from the ViT's 1024-wide GEMMs on waves of 64 x 16 outputs at up to 256 rows.
  - Both bit for bit with v0.3.0's outputs (all 52).
- **[v0.3.0](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.3.0)** (2026-11-10): VLA-JEPA 50.7 -> 48.7 ms with 2 views (int8 DiT 49.3 -> 47.2) against v0.2.6 in one session, from its ViT attention on fp16 WMMA with an f32 softmax.
  - A numeric change on VLA-JEPA's default path. Its gate passes (12 of 16 sets closer to vla.cpp), and on the recorded LIBERO requests its actions sit as far from vla.cpp as before.
  - LIBERO closed loop (seed 0, all four suites): 97.9% of episodes BF16 and 98.3% int8 DiT, inside the earlier builds' two seeds on every suite.
  - The other three models give v0.2.6's outputs bit for bit.
- **v0.2.6** (2026-11-09, not tagged separately; its code is in v0.3.0): GR00T N1.7 with int8 DiT 58.3 -> 53.5 ms with 2 views (BF16 69.4 -> 69.0), and VLA-JEPA 51.0 -> 50.8 ms, against v0.2.5 in one session. From its DiTs' 40-41-row GEMMs on three row fragments instead of four, with v0.2.5's outputs bit for bit (all 52).
- **[v0.2.5](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.2.5)** (2026-11-09): pi0.5 132.5 -> 130.0 ms (int8 expert 121.3 -> 117.3) against v0.2.4 in one session. From its expert's GeGLU and RoPE folded into the GEMM epilogues and two smaller kernel changes, with v0.2.4's outputs bit for bit (all 52). The first step of the [v0.2.x speed-up plan](docs/perf/targets-v0.2.x.md).
- **[v0.2.4](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.2.4)** (2026-11-09): VLA-JEPA 51.8 -> 51.4 ms with 2 views (int8 DiT 50.7 -> 49.9) against v0.2.3 in one session. From its LM's qkv GEMM in two calls, with v0.2.3's outputs bit for bit. vla.cpp synced to `47685d4`, and its ROCm backend timed next to its CPU engine on the same inputs (`bench/vlacpp.sh`).
- **[v0.2.3](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.2.3)** (2026-11-08): documents and tools: the 2026-11-08 performance report and `tools/canvas_export`, which renders it. The engine is v0.2.2's, built to the same binaries.
- **[v0.2.2](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.2.2)** (2026-11-08): GR00T N1.7 71.0 -> 69.5 ms with 2 views (int8 DiT 60.1 -> 58.2) and VLA-JEPA 52.8 -> 51.7 ms, against v0.2.1 in one session. From three kernel changes that keep v0.2.1's outputs bit for bit.
- **[v0.2.1](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.2.1)** (2026-11-06): documents, tests and bench scripts.
- **[v0.2.0](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.2.0)** (2026-11-06): VLA-JEPA (`vrfai/vla-jepa-libero`), 52.9 ms with 2 views, gated against vla.cpp's CPU engine like the other models, and 95-100% on the four LIBERO suites (vla.cpp's CPU engine 93.5-99.75% in the same harness). GR00T N1.7 on LIBERO 72.6 -> 71.3 ms. SmolVLA, pi0.5 and GR00T N1.7 give v0.1.1's outputs bit for bit.
- **[v0.1.1](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.1.1)**: opt-in `VLA_HIP_BLOCKING_SYNC=1` halves the CPU use while predicting.
- **[v0.1.0](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.1.0)**: the first release. SmolVLA, pi0.5 and GR00T N1.7 on gfx1151, gated against vla.cpp's CPU engine and checked in the LIBERO closed loop on all four suites.

## On the robot: LIBERO-10 against the clock

Each row is one model on one LIBERO-10 scene with one noise seed, run by
vla.cpp's CPU engine and by vla-hip in BF16 and with int8 expert weights on
the same Ryzen AI Max+ 395. The robot waits for every inference (timed per
request) and acts at 20 Hz; each clock stops at LIBERO's success check, and
the last line of a panel says whether the object is still in place 1.5 s
later. vla-hip gets there 1.5-3.2× sooner (pi0.5: 14-26 s against 46-69 s),
and int8 finishes within 2 s of BF16. Each panel's corner shows the policy
rate, 1 / the median inference time so far: pi0.5 0.6 Hz on vla.cpp's CPU
engine against 7.5 / 8.2 Hz on vla-hip BF16 / int8, SmolVLA 1.9 against
20 / 21 Hz, GR00T N1.7 1.8 against 14 / 18 Hz. The other corner shows the GPU
and the engine's CPU over the last 0.5 s: vla.cpp's CPU engine fills all 16
cores while it infers, vla-hip keeps under one core and runs on the GPU.
Recorded in real time on v0.3.3 (v0.3.1's engine, 2026-11-17). Shown
at 4× speed; the full-speed 1920×1080 videos are attached to the
[v0.3.3 release](https://github.com/rocPAI-Forge/vla-hip/releases/tag/v0.3.3)
([task 3](https://github.com/rocPAI-Forge/vla-hip/releases/download/v0.3.3/grid_libero10_t3_v0.3.3.mp4),
[task 5](https://github.com/rocPAI-Forge/vla-hip/releases/download/v0.3.3/grid_libero10_t5_v0.3.3.mp4),
[task 9](https://github.com/rocPAI-Forge/vla-hip/releases/download/v0.3.3/grid_libero10_t9_v0.3.3.mp4));
[how these are made](docs/python.md#side-by-side-libero-videos).

**Task 3:** put the black bowl in the bottom drawer of the cabinet and close it
(the video at the [top of this page](#vla-hipc)).

**Task 5:** pick up the book and place it in the back compartment of the caddy

![LIBERO-10 task 5: pi0.5, SmolVLA and GR00T N1.7 on vla.cpp CPU, vla-hip BF16 and vla-hip int8](docs/img/libero10_grid_t5.webp)

**Task 9:** put the yellow and white mug in the microwave and close it

![LIBERO-10 task 9: pi0.5, SmolVLA and GR00T N1.7 on vla.cpp CPU, vla-hip BF16 and vla-hip int8](docs/img/libero10_grid_t9.webp)

## On a humanoid: GR00T N1.7 drives a simulated Unitree G1

GR00T N1.7's GEAR-SONIC checkpoint drives a Unitree G1 in MuJoCo in real
time: the VLA at 5 Hz through NVIDIA Isaac-GR00T's policy-server protocol,
GEAR-SONIC's whole-body controller at 50 Hz and the robot at 1 kHz, each
process on its own cores of the Ryzen AI Max+ 395. Behind the same server
and the same scripted instructions (stand, squat, lunge, walk and turn
around), vla-hip answers in 63-64 ms and keeps two thirds of the GPU free at
46-49 W of package power, vla.cpp's ROCm backend takes 177 ms, 85% of the GPU
and 80 W, and its CPU engine 379-527 ms, so the robot often acts on a plan
that has run out. Over every recorded run, vla-hip's G1 fell in 0 of 8,
vla.cpp ROCm's in 1 of 4 and vla.cpp CPU's in 2 of 4. One session, the
three engines on one clock at 2x speed: each panel shows the policy rate and
round trip, the GPU, the engine's CPU cores and the package power, and how
old the controller's plan is
([full speed](https://github.com/rocPAI-Forge/vla-hip/releases/download/v0.3.3/g1_sonic_engines_v0.3.3.mp4),
[still](docs/img/g1_sonic_engines.jpg) at 27.5 s for slides):

![GR00T N1.7 driving a simulated G1, one session: vla-hip at 5 Hz and 63 ms on a third of the GPU, vla.cpp ROCm at 5 Hz and 178 ms on 88% of it, vla.cpp CPU at 1-1.5 Hz on a plan up to 780 ms old, fallen at 25 s](docs/img/g1_sonic_engines.webp)

A web page replays it, English and Chinese: the run in step with the GPU,
power and each process's CPU, the layered architecture with a timing chart,
the three engines side by side, the numbers
([download](https://github.com/rocPAI-Forge/vla-hip/releases/download/v0.3.3/vla-hip-g1-demo-v0.3.3.zip),
unzip and open `index.html`). To run it on a Strix Halo from scratch (about
30 minutes, one script): [docs/g1-demo.md](docs/g1-demo.md) (Chinese:
[docs/g1-demo-zh.md](docs/g1-demo-zh.md)); what it measures:
[docs/gr00t-sonic.md](docs/gr00t-sonic.md#simulation-demo-the-g1-through-the-protocol);
questions asked about it, answered with the measurements (how it works,
where its parts come from, what carries over to a real G1, GPU busy percent,
precision, how often to call the VLA, cameras): [docs/g1-demo-faq.md](docs/g1-demo-faq.md)
(Chinese: [docs/g1-demo-faq-zh.md](docs/g1-demo-faq-zh.md)); what it means
before a physical G1 (the camera exists only in simulation; images and
motion style; walk onset from rest): [docs/g1-real2sim2real.md](docs/g1-real2sim2real.md)
(Chinese: [docs/g1-real2sim2real-zh.md](docs/g1-real2sim2real-zh.md)).

## Scope

| Item | v0.4.0 |
|------|--------|
| Models (VLA, `vla_hip_*` API) | SmolVLA, pi0.5, GR00T N1.7 (and its GEAR-SONIC checkpoint), VLA-JEPA, TurboVLA, VLA-Adapter, Xiaomi-Robotics-0, Xiaomi-Robotics-1, LingBot-VLA-V2, X-VLA |
| Models (world-action, own graph family) | LingBot-VA (`lingbot-hip`, `liblingbot_hip.so`) |
| GPU ISAs | `gfx1151` (Strix Halo) with ROCm 7.2; CDNA (`gfx90a` / `gfx942`) planned, not built or tested |
| Weights | vrfai's GGUFs where they exist (`vrfai/smolvla-libero-gguf`, `vrfai/pi05-libero-gguf`, `vrfai/gr00tn1d7-libero-gguf`, `vrfai/vla-jepa-libero`, `vrfai/turbovla-libero-gguf`, `vrfai/vla-adapter-libero-gguf`); the others converted here from the upstream checkpoints with Embodied.cpp's, vla.cpp's or this repo's converter ([docs/gguf-provenance.md](docs/gguf-provenance.md)) |
| Precision | BF16; opt-in int8 (W8A16) action-expert / DiT weights |
| Gate | action cosine ≥ 0.9999 and `max\|delta\|` ≤ 3e-2 against vla.cpp's CPU engine, or where vla.cpp has no model against Embodied.cpp's CPU engine or the checkpoint's own PyTorch policy (`make HIP_ARCH=gfx1151 test`) |
| Interfaces | C API (`src/vla_hip.h`), `vla-hip` CLI, `libvla_hip.so`, Python binding, a server for vla.cpp's `vla-server` protocol, Isaac-GR00T's policy-server protocol |
| Closed loops | LIBERO (SmolVLA, pi0.5, GR00T N1.7, VLA-JEPA, TurboVLA, VLA-Adapter, Xiaomi-Robotics-0, X-VLA, LingBot-VA), RoboCasa (Xiaomi-Robotics-1), RoboTwin 2.0 (LingBot-VLA-V2; [docs/robotwin.md](docs/robotwin.md)), a MuJoCo Unitree G1 (GEAR-SONIC) |

Limits: one observation per call (no batching); pi0.5 launches its kernels
eagerly (a HIP graph would save at most ~0.5 ms there); LIBERO's success
check is a momentary position test ([docs/python.md](docs/python.md#side-by-side-libero-videos)).
WAM (world-action models) is a second graph family; do not share kernels with VLA.

## Status

SmolVLA, pi0.5, GR00T N1.7 and VLA-JEPA run end to end on gfx1151 and pass
the CPU numeric gate (cos >= 0.9999, max|delta| <= 3e-2 on the action chunk).
TurboVLA, VLA-Adapter, Xiaomi-Robotics-0 and Xiaomi-Robotics-1 pass their gates
too (v0.4.0-rc1; their
ledgers [docs/turbovla.md](docs/turbovla.md), [docs/vla-adapter.md](docs/vla-adapter.md),
[docs/xr0.md](docs/xr0.md) and [docs/xr1.md](docs/xr1.md)). LingBot-VLA-V2
(MoE action expert) passes its gate against the upstream PyTorch policy on the
foundation checkpoint, and its RoboTwin post-trained checkpoint runs a closed
loop on RoboTwin 2.0 `beat_block_hammer` (10 of 10 seeds on the clean config;
[docs/lingbot-vla2.md](docs/lingbot-vla2.md)). X-VLA (LIBERO
checkpoint, DaViT vision, BART encoder, 24-block DiT) passes its gate against
Embodied.cpp's CPU engine ([docs/xvla.md](docs/xvla.md)). LingBot-VA, a
world-action model on its own graph family (transformer, VAE encoder and UMT5 text
encoder on the GPU; `lingbot-hip`, `liblingbot_hip.so`), passes its gates and has a
ledger of its own, [docs/lingbot-va.md](docs/lingbot-va.md): 5.8 s per predict with the
cache full (41 to 45 s for the PyTorch reference on the CPU), no vla.cpp rows because
vla.cpp has no engine for it:

| model | cameras | vla.cpp CPU | vla.cpp ROCm | vla-hip BF16 | vla-hip int8 | speedup vs CPU, BF16 / int8 | vs ROCm, BF16 / int8 |
|-------|--------:|------------:|-------------:|-------------:|-------------:|----------------------------:|---------------------:|
| SmolVLA | 1 | 318.4 ms | 250.3 ms | 34.9 ms | 32.7 ms | 9.1x / 9.7x | 7.2x / 7.7x |
| SmolVLA | 2 | 511.2 ms | 378.5 ms | 46.8 ms | 44.4 ms | 10.9x / 11.5x | 8.1x / 8.5x |
| pi0.5 | 2 | 1585.6 ms | 375.9 ms | 130.0 ms | 117.3 ms | 12.2x / 13.5x | 2.9x / 3.2x |
| GR00T N1.7 | 2 | 547.9 ms | 210.1 ms | 69.0 ms | 53.5 ms | 7.9x / 10.2x | 3.0x / 3.9x |
| VLA-JEPA | 2 | 544.4 ms | 164.5 ms | 47.5 ms | 46.1 ms | 11.5x / 11.8x | 3.5x / 3.6x |
| TurboVLA | 2 | 123.0 ms | 33.9 ms | 10.8 ms | n/a | 11.4x / n/a | 3.1x / n/a |
| VLA-Adapter | 1 | 480.7 ms | 83.7 ms | 39.5 ms | n/a | 12.2x / n/a | 2.1x / n/a |
| VLA-Adapter | 2 | 935.9 ms | 153.8 ms | 64.2 ms | n/a | 14.6x / n/a | 2.4x / n/a |
| Xiaomi-Robotics-0 | 2 | 1174.7 ms | n/a | 84.5 ms | 78.5 ms | 13.9x / 15.0x | n/a |
| Xiaomi-Robotics-1 | 3 | 3089.2 ms | n/a | 135.1 ms | 121.1 ms | 22.9x / 25.5x | n/a |
| LingBot-VLA-V2 | 3 | 2964.9 ms | n/a | 356.6 ms | 305.5 ms | 8.3x / 9.7x | n/a |
| X-VLA | 2 | 2120.8 ms | n/a | 115.0 ms | 122.1 ms | 18.4x / 17.4x | n/a |

Xiaomi-Robotics-0's CPU column is Embodied.cpp's `xr0-parity` (vla.cpp has no
XR0 model; no ROCm number). Median of 3 single predicts on the gate set,
2026-11-20, Embodied.cpp `156bed1`. vla-hip is the p50 from `bench/ab.sh`
session `outputs/ab/20261124-141356.log` (clean tree, 2026-11-24). int8 there is the DiT only.
Xiaomi-Robotics-1's CPU column is the checkpoint's own PyTorch model in f32
(neither vla.cpp nor Embodied.cpp has it; its bf16 CPU time is 848.9 ms, 6.3x /
7.0x), median of 3 predicts on 3 views and 257 tokens, 2026-11-22; vla-hip is
session `outputs/ab/20261123-094441.log` (`bc947b7`, fp16 ViT and LM attention;
see `docs/xr1.md`).
LingBot-VLA-V2's CPU column is the upstream policy in bf16, its deployment
precision (neither vla.cpp nor Embodied.cpp has it), `sample_actions` on 3
views and 226 prefix rows, median of 3, 2026-12-05; vla-hip is session
`outputs/ab/lingbot_vla2_ff05eb5.log`, int8 the action expert (see
`docs/lingbot-vla2.md`).
X-VLA's CPU column is Embodied.cpp's `xvla-parity` with its default BF16 weights
(3061.1 ms with the F32 weights the gate scores against), median of 3 single
predicts on the gate's front set, 2026-12-06, Embodied.cpp `156bed1`; vla-hip is
session `outputs/ab/xvla_2cd9acd.log`. Its int8 DiT (`vk_gemm_i8_wide`) is
slower than BF16: at 262 rows the DiT GEMMs are not memory-bound, and the
byte-to-bf16 conversion costs more VALU time than halving the weight bytes
saves (`docs/xvla.md`).
int8 is not implemented for TurboVLA and VLA-Adapter in vla-hip: their int8 cells
are n/a because nothing was built or measured, not because the format or the
hardware rules it out (the plan and each model's status are in
[docs/new-models.md](docs/new-models.md#1-turbovla) and [docs/new-models.md](docs/new-models.md#2-vla-adapter)). Their vla.cpp columns and vla-hip
times come from the 2026-11-18 sessions (`bench/vlacpp.sh` on vla.cpp `47685d4`,
`bench/ab.sh` on `08b5c83`, medians of 3 runs). vla.cpp times TurboVLA's
phases not at all, and LM and head together for VLA-Adapter.

vla-hip int8 is the opt-in `VLA_HIP_EXPERT_I8=1`: int8 action-expert weights
for SmolVLA and pi0.5, int8 DiT weights for GR00T N1.7, VLA-JEPA, Xiaomi-Robotics-0, Xiaomi-Robotics-1 and X-VLA. vla.cpp
ROCm is vla.cpp's own GPU backend (ggml-hip), the same vla.cpp commit built
for gfx1151 with ROCm 7.2.1, on the same inputs; scored as the gate scores
vla-hip, its actions miss cos 0.9999 against the CPU reference on GR00T N1.7
with 1 view and VLA-JEPA with 2 views (0.99985, 0.99988), where vla-hip's
pass. The ledgers add the other camera counts and, where vla.cpp times its
phases, the split by phase.
SmolVLA, GR00T N1.7 and VLA-JEPA replay a HIP graph; pi0.5 launches its
kernels eagerly (no graph path yet). pi0.5 uses the GGUF's 10 denoise steps
and 50-action chunk; GR00T N1.7 (`vrfai/gr00tn1d7-libero-gguf`) its 4 steps
and 40-action chunk with the LIBERO chat-template prompt (148 tokens with 2
views); VLA-JEPA (`vrfai/vla-jepa-libero`) its 4 steps and 7-action chunk
with vla.cpp's client prompt (226 tokens with 2 views). The vla.cpp columns
come from one `bench/vlacpp.sh` session (2026-11-09, vla.cpp `47685d4`;
means of 5 CPU and 20 ROCm calls, median of 3 runs); vla.cpp's CPU times move
by up to ~25% between sessions and builds on this machine, with where its 16
threads land. vla-hip times are p50s
with no other process on `/dev/kfd` and the GPU idle for 15 s before each
run, median of 3 runs. Each model's row comes from the last release whose
code changed it, each session with all four models: SmolVLA from v0.2.4's
(2026-11-09, `3695357`, against v0.2.3), pi0.5 from v0.2.5's (`8a1c128`,
against v0.2.4), GR00T N1.7 from v0.2.6's (`fafd229`, against v0.2.5), VLA-JEPA
from v0.3.1's (2026-11-11, `966ecd6`, against v0.3.0). On 2026-11-12 the four
were measured again in one session on this code (`bbca9b4`, the same engine
as the v0.3.1 tag; `outputs/ab/v0.3.1-20261112.log`): SmolVLA 34.9 / 46.8 /
58.3 ms at 1 / 2 / 3 cameras (int8 32.8 / 44.5 / 56.1), pi0.5 129.6 / 117.2,
GR00T N1.7 69.3 / 53.6 with 2 views (1 view 60.0 / 44.0), VLA-JEPA 47.9 /
46.3 (1 view 35.1 / 33.6), each within run to run of its row. Every recorded
session: [docs/perf/history.md](docs/perf/history.md). The comparisons to
FlashRT, NVIDIA and VLA-HWBench below take SmolVLA and GR00T N1.7 from those
release sessions,
and pi0.5 from 2026-11-08 on v0.2.2's code (the same pi0.5 outputs), when its
other prompt lengths were measured. The report of 2026-11-08 puts that day's
session (v0.2.2's code) and these comparisons together:
[PDF](docs/perf/vla-hip-performance-2026-11-08-en.pdf) /
[HTML](docs/perf/vla-hip-performance-2026-11-08-en.html) (Chinese:
[PDF](docs/perf/vla-hip-performance-2026-11-08.pdf) /
[HTML](docs/perf/vla-hip-performance-2026-11-08.html)); the report of
2026-11-05: [PDF](docs/perf/vla-hip-performance-2026-11-05-en.pdf) /
[HTML](docs/perf/vla-hip-performance-2026-11-05-en.html).

On the NVIDIA-published pi0.5 shape (10 denoise steps, 10 actions, Thor's
13-token prompt) vla-hip is 124 ms BF16, FlashRT on the same gfx1151 219 ms,
and FlashRT FP8 on Jetson AGX Thor 40.7 ms:
[docs/pi05-comparison.md](docs/pi05-comparison.md).

[VLA-HWBench](https://arxiv.org/html/2610.34717v2) measured LeRobot's PyTorch
on a Ryzen AI Max+ PRO 395, the same chip. On the same work vla-hip runs pi0.5
in 152 ms vs VLA-HWBench's fastest 347 ms (LeRobot torch.compile, 10 actions,
200-token padded prompt). SmolVLA with 3 cameras and LeRobot's 48-token prompt takes
58.3 ms in vla-hip (56.1 ms with the int8 expert), 77.7 ms with torch.compile in
VLA-HWBench's Halo run and 66.4 ms in its best Thor run:
[docs/pi05-comparison.md](docs/pi05-comparison.md#vla-hwbench-lerobot-pytorch-on-the-same-chip),
[docs/smolvla.md](docs/smolvla.md#vs-lerobot-pytorch-on-the-same-chip-vla-hwbench).
For GR00T N1.7, VLA-HWBench measured the authors' PyTorch on this chip at
297 ms eager and 258 ms with torch.compile (horizon 16); vla-hip takes 69.0 ms
BF16 with the 40-action chunk (53.5 ms with int8 DiT weights), against 80.7 ms
for FlashRT FP16 on Jetson AGX Thor in VLA-HWBench's Thor run. FlashRT has no
GR00T N1.7 path for gfx1151, so there is no FlashRT number on this chip to
compare with:
[docs/roofline.md](docs/roofline.md#gr00t-n17-2-views-148-tokens-40-actions-4-steps-690-ms-measured-535-with-int8-dit-50-ms-floor).

BF16 is the default. Int8 expert weights are opt-in for all four models (for
GR00T N1.7 and VLA-JEPA the DiT GEMM weights): action error vs CPU is ~1.6×
BF16's for pi0.5, 1.5-1.7× for SmolVLA, ~1.4× for GR00T N1.7 and ~1.1× for
VLA-JEPA (all inside the gate bar); see [docs/pi05.md](docs/pi05.md#int8-expert-weights-opt-in-vla_hip_expert_i81)
and [docs/smolvla.md](docs/smolvla.md#kernel-choices).

LIBERO closed loop with vla.cpp's client and settings (`bench/libero.sh`;
vla-hip 2 noise seeds × 200 episodes per suite, vla.cpp's CPU engine through
the same server on this machine (1 seed for pi0.5 and SmolVLA, and for
VLA-JEPA outside libero_object), vla.cpp's published run one run of 200 on an
RTX 3090 (all four suites for GR00T N1.7, libero_object only for the
others); GR00T N1.7 runs each suite on its own vrfai checkpoint, VLA-JEPA and
TurboVLA all four on one. TurboVLA and VLA-Adapter take no noise input, so
each has one run per suite, not two seeds. VLA-Adapter's Spatial, Goal and
LIBERO-10 weights are the upstream Pro finetunes converted locally
([docs/new-models.md](docs/new-models.md#the-other-libero-suites)); vrfai
publishes only Object. The TurboVLA and VLA-Adapter rows come from
`bench/libero.sh` runs on 2026-11-17 to 19; for both, vla.cpp published only
its LIBERO-Object run. Xiaomi-Robotics-0 has two noise seeds like the first four models
(observation-hashed noise through torch Philox on this machine's CPU, not the
CUDA sequence behind the published rate; 2026-11-20). Its same-harness column
is Embodied.cpp's CPU `xr0-parity` through the same client (one run, 200
episodes), since vla.cpp has no XR0 model, and its published column is the
paper's rate). X-VLA likewise (2026-12-06): two seeds, the official evaluator's
absolute control and whole-chunk replay (`python/xvla_libero.py`), Embodied.cpp's
CPU engine through the same client as the same-harness column, and as published
column the official PyTorch policy in Embodied.cpp's archive (100 episodes per
suite, seed 7; Embodied.cpp's own C++ BF16 at seed 42 published 96.75% over the four,
vla-hip 96.5% to 97.5% over its four runs; [docs/xvla.md](docs/xvla.md#libero)). LingBot-VA's two seeds are 196 + 193 of 400 in BF16 and 192 + 190 in int8
(its checkpoint is LIBERO-10's only); neither vla.cpp nor Embodied.cpp has a LingBot-VA engine, so it has
no same-harness column, and its reference is the checkpoint's own PyTorch code on the CPU
([docs/lingbot-va.md](docs/lingbot-va.md#libero-10-int8-ffn-vla_hip_expert_i81-two-seeds)):

| model | suite | vla-hip BF16 | vla-hip int8 | vla.cpp CPU, same harness | vla.cpp published |
|-------|-------|-------------:|-------------:|--------------------------:|------------------:|
| GR00T N1.7 | libero_object | 96.5% | 97.25% | 96.75% | 98.0% |
| GR00T N1.7 | libero_spatial | 97.5% | 96.5% | 97.25% | 95.5% |
| GR00T N1.7 | libero_goal | 94.25% | 95.0% | 93.75% | 97.5% |
| GR00T N1.7 | libero_10 | 84.5% | 87.5% | 89.25% | 90.0% |
| pi0.5 | libero_object | 92.25% | 93.25% | 94.5% | 97.5% |
| pi0.5 | libero_spatial | 85.75% | 87.5% | 86.5% | |
| pi0.5 | libero_goal | 88.0% | 87.25% | 84.0% | |
| pi0.5 | libero_10 | 25.25% | 22.5% | 22.5% | |
| SmolVLA | libero_object | 86.75% | 87.5% | 89.0% | 89.5% |
| SmolVLA | libero_spatial | 63.75% | 63.5% | 66.0% | |
| SmolVLA | libero_goal | 76.0% | 75.5% | 74.0% | |
| SmolVLA | libero_10 | 43.25% | 45.25% | 38.0% | |
| VLA-JEPA | libero_object | 100.0% | 99.75% | 99.75% | 100.0% |
| VLA-JEPA | libero_spatial | 98.25% | 99.25% | 99.0% | |
| VLA-JEPA | libero_goal | 99.25% | 99.0% | 98.0% | |
| VLA-JEPA | libero_10 | 95.0% | 95.75% | 93.5% | |
| TurboVLA | libero_object | 100.0% | n/a | 100.0% | 100.0% |
| TurboVLA | libero_spatial | 98.0% | n/a | 99.0% | |
| TurboVLA | libero_goal | 98.5% | n/a | 97.5% | |
| TurboVLA | libero_10 | 92.5% | n/a | 94.0% | |
| VLA-Adapter | libero_object | 97.5% | n/a | 98.0% | 95.5% |
| VLA-Adapter | libero_spatial | 98.0% | n/a | 98.0% | |
| VLA-Adapter | libero_goal | 97.5% | n/a | 97.5% | |
| VLA-Adapter | libero_10 | 95.5% | n/a | 91.5% | |
| Xiaomi-Robotics-0 | libero_object | 99.75% | 99.25% | 99.5% | 100% |
| Xiaomi-Robotics-0 | libero_spatial | 98.75% | 98.0% | 98.0% | 98.8% |
| Xiaomi-Robotics-0 | libero_goal | 98.5% | 97.75% | 97.5% | 98.8% |
| Xiaomi-Robotics-0 | libero_10 | 94.75% | 94.25% | 96.5% | 97.2% |
| X-VLA | libero_object | 98.0% | 97.75% | 98.0% | 100% |
| X-VLA | libero_spatial | 96.25% | 96.0% | 95.5% | 100% |
| X-VLA | libero_goal | 97.75% | 97.25% | 96.0% | 99% |
| X-VLA | libero_10 | 97.0% | 96.5% | 97.5% | 100% |
| LingBot-VA | libero_10 | 97.25% | 95.5% | n/a | 98.5% |

n/a in these tables means not measured, and each cell has its own reason:
TurboVLA's and VLA-Adapter's int8 are not implemented (above); XR0's, XR1's,
LingBot-VLA-V2's and X-VLA's ROCm columns are not timed here (vla.cpp has no build of those models, and Embodied.cpp's
HIP builds of XR0 and X-VLA were not timed); LingBot-VA has no vla.cpp engine, and the released
checkpoint is for LIBERO-10 only, so its other three suites are not run. A blank
"vla.cpp published" cell means vla.cpp did not publish that suite.

Int8 weights cost nothing measurable, two noise seeds of one engine differ
by as much as the engines do, and on requests recorded in the libero_spatial,
libero_goal and libero_10 runs of the first three models the two engines' arm
actions differ about 100-250× less than a noise seed changes them (VLA-JEPA,
whose chunk moves little with the noise: 12-14× on all four suites;
Xiaomi-Robotics-0: 14-21× for BF16 and 12-18× for int8 on all four suites,
against Embodied.cpp's CPU; X-VLA, whose chunk moves about 1e-3 with the noise:
2.7-4.9× for BF16 and 1.1-1.5× for int8):
[GR00T N1.7](docs/roofline.md#libero-closed-loop),
[pi0.5](docs/pi05.md#libero-closed-loop), [SmolVLA](docs/smolvla.md#libero-closed-loop),
[VLA-JEPA](docs/roofline.md#libero-closed-loop-1), [X-VLA](docs/xvla.md#noise-floor-on-recorded-requests).

Xiaomi-Robotics-1 has no LIBERO checkpoint; its closed loop is RoboCasa v0.2
(24 kitchen tasks, Xiaomi's checkpoint and client through
`python/xr1_server.py`, `bench/xr1_robocasa.sh`). A quarter of the published
protocol's seeds (25 episodes per task, 600 a run), two noise seeds, against
the published 74.2% of 2400 episodes on PyTorch; there is no same-harness
CPU column, since the PyTorch model takes 3 s a step here:

| model | benchmark | vla-hip BF16 | vla-hip int8 | published |
|-------|-----------|-------------:|-------------:|----------:|
| Xiaomi-Robotics-1 | RoboCasa v0.2, 24 tasks, seed 0 | 72.3% | 73.0% | 74.2% |
| Xiaomi-Robotics-1 | RoboCasa v0.2, 24 tasks, seed 1 | 70.5% | 69.3% | |

The 2.9-point gap to the published rate is 1.6 standard errors of a
600-episode run; the sample does not separate them
([docs/xr1.md](docs/xr1.md#results)). On 50 recorded real requests the arm
actions differ from the PyTorch f32 model by 2.0e-3 (BF16) and 2.7e-3 (int8)
on average, a noise draw by 1.6e-1: 80x and 59x.

- Architecture and workflow as of 2026-11-05 (layers, load and predict flow, the four models' data flow, evaluation and simulation, review notes; in Chinese): [PDF](docs/architecture/vla-hip-architecture-2026-11-05.pdf) / [HTML](docs/architecture/vla-hip-architecture-2026-11-05.html); it and the performance reports are Cursor canvases in `docs/canvas`, rendered with `tools/canvas_export/export.sh`
- Performance history: every recorded `bench/ab.sh` session and vla.cpp's CPU and ROCm numbers (`bench/vlacpp.sh`), one row per number in `docs/perf/history.csv` (other platforms in `docs/perf/external.csv`): [docs/perf/history.md](docs/perf/history.md)
- v0.2.x speed-up plan, one model per patch release, with estimated targets and progress (in Chinese): [docs/perf/targets-v0.2.x.md](docs/perf/targets-v0.2.x.md)
- SmolVLA per-phase breakdown (vision / prefix / denoise, GPU vs CPU): [docs/smolvla.md](docs/smolvla.md#phase-breakdown)
- pi0.5 ledger: [docs/pi05.md](docs/pi05.md)
- TurboVLA ledger (latency against vla.cpp, roofline, gate, LIBERO, noise floor): [docs/turbovla.md](docs/turbovla.md)
- VLA-Adapter ledger (the same, on LIBERO-Object): [docs/vla-adapter.md](docs/vla-adapter.md)
- Xiaomi-Robotics-0 ledger (latency against Embodied.cpp's CPU `xr0-parity`, roofline, gate, LIBERO): [docs/xr0.md](docs/xr0.md)
- Xiaomi-Robotics-1 ledger (latency against its PyTorch model on the CPU, the 256-row GEMM cliff, roofline, gate, RoboCasa closed loop): [docs/xr1.md](docs/xr1.md)
- LingBot-VLA-V2 ledger (latency against the upstream PyTorch policy on the CPU, the gate's noise floors, roofline; RoboTwin closed loop on `beat_block_hammer`, 10 of 10 clean seeds with the post-trained checkpoint, one task only): [docs/lingbot-vla2.md](docs/lingbot-vla2.md)
- X-VLA ledger (latency against Embodied.cpp's CPU `xvla-parity`, the gate's noise floor, why int8 is slower at 262 rows, roofline, LIBERO): [docs/xvla.md](docs/xvla.md)
- RoboTwin 2.0 on an AMD machine (setup, the curobo stub, denoising with OIDN 2.5.1 on HIP since sapien's own denoiser needs CUDA, questions): [docs/robotwin.md](docs/robotwin.md) (Chinese: [docs/robotwin-zh.md](docs/robotwin-zh.md))
- Where every GGUF comes from (vrfai-published, or converted here from upstream checkpoints: converter, command, sha256, the private Hugging Face copies): [docs/gguf-provenance.md](docs/gguf-provenance.md)
- LingBot-VA, the first world-action model (the transformer, VAE encoder and UMT5 text encoder on the GPU: 5.8 s per predict with the cache full, 5.3 s with int8 FFN, against 41 to 45 s for the PyTorch reference on CPU; LIBERO-10 389/400 over two seeds in BF16, 382/400 in int8; no vla.cpp support, so no vla.cpp rows): [docs/lingbot-va.md](docs/lingbot-va.md)
- pi0.5 vs FlashRT and NVIDIA (protocol, same-shape table, phase split): [docs/pi05-comparison.md](docs/pi05-comparison.md)
- pi0.5 frame cache (denoise-only calls on the last prefix, opt-in): [docs/pi05.md](docs/pi05.md#frame-cache-prefix-reuse)
- Runtime switches, the environment variables of every model (int8 weights, tile and attention overrides, bench-only step and chunk counts): [docs/smolvla.md](docs/smolvla.md#runtime-switches)
- Python binding (`python/vla_hip.py`, `libvla_hip.so`) and FlashRT's asynchronous runners driving vla-hip: [docs/python.md](docs/python.md)
- CPU use while predicting, two cores by default and one with `VLA_HIP_BLOCKING_SYNC=1` (same outputs, p50 within 1% on an idle CPU; HIP graphs do not change it; the other core is a polling thread of the ROCm runtime): [docs/pi05-comparison.md](docs/pi05-comparison.md#graph-capture)
- Measured gfx1151 ceilings, per-op rooflines of the four models and the GR00T N1.7 and VLA-JEPA ledgers: [docs/roofline.md](docs/roofline.md)
- VLA-JEPA on GR00T N1.7's path: shapes, ledger, gate and its noise floor against vla.cpp with F32 weights, LIBERO closed loop: [docs/roofline.md](docs/roofline.md#vla-jepa-2-views-226-tokens-7-actions-4-steps-475-ms-measured-461-with-int8-dit-28-ms-floor)
- GR00T N1.7's GEAR-SONIC checkpoint (Unitree G1), on its own: download, conversion, gate, the Isaac-GR00T policy server, a MuJoCo demo of the G1 driven through it, and the GEAR-SONIC closed-loop tests on this APU: [docs/gr00t-sonic.md](docs/gr00t-sonic.md) (Chinese: [docs/gr00t-sonic-zh.md](docs/gr00t-sonic-zh.md))
- The G1 demo set up from scratch on a Strix Halo, one script from a fresh clone to its web page (`bench/gr00t_sonic_demo_setup.sh`): [docs/g1-demo.md](docs/g1-demo.md) (Chinese: [docs/g1-demo-zh.md](docs/g1-demo-zh.md))
- The G1 demo's questions and answers, each with a one-line answer, the details and the source: [docs/g1-demo-faq.md](docs/g1-demo-faq.md) (Chinese: [docs/g1-demo-faq-zh.md](docs/g1-demo-faq-zh.md))
- The G1 demo's real2sim2real notes: where the camera and the training images come from, how the image changes the motions, walk onset from rest, the potential issues and the guidance for a physical G1: [docs/g1-real2sim2real.md](docs/g1-real2sim2real.md) (Chinese: [docs/g1-real2sim2real-zh.md](docs/g1-real2sim2real-zh.md))
- LIBERO closed loop through vla.cpp's client (`python/vla_hip_server.py`, `bench/libero.sh`): [docs/roofline.md](docs/roofline.md#libero-closed-loop), [docs/python.md](docs/python.md#vlacpps-server-protocol)
- Side-by-side LIBERO videos, three models on vla.cpp CPU / vla-hip BF16 / int8 on the wall clock (`bench/libero_video/`): [docs/python.md](docs/python.md#side-by-side-libero-videos)

```bash
make HIP_ARCH=gfx1151 -j$(nproc) vla-hip
./vla-hip --gguf smolvla-libero.gguf --inputs tests/data/front --out actions.f32
make HIP_ARCH=gfx1151 test     # kernel checks + gate (needs vla.cpp ref data)
./bench/bench.sh
bench/ab.sh -s smolvla ./vla-hip                 # latencies as the ledgers measure them
bench/ab.sh -s gr00t /tmp/before/vla-hip ./vla-hip  # alternating A/B of two builds
bench/ab.sh -w 3600 -s pi05 ./vla-hip            # wait for other /dev/kfd users before each run
make HIP_ARCH=gfx1151 vla-oracle vla-oracle-rocm && bench/vlacpp.sh  # vla.cpp's CPU engine and ROCm backend, same inputs
tests/bitwise.sh /tmp/new /tmp/ref               # 52 gate outputs vs another build's
bench/libero_video/run_scene.sh pi05 3 12 bf16   # one LIBERO scene, timed per request, for the videos
```

`bench/ab.sh` runs each case 3 times with the GPU idle for 15 s before each
run and reports medians; its sets cover every latency the docs quote. By
default it flags a run that started while another process had `/dev/kfd`
open; with `-w SECS` each run waits until no other process has it open and
the 15 s pass with none arriving, and the script gives up after SECS.
Neither sees CPU-only jobs such as vla.cpp's CPU engine, which share the
memory bandwidth on this APU, so stop those first. A change that is not bitwise also gets
`bench/noise_floor.py`, which compares engines on LIBERO requests recorded with
`python/vla_hip_server.py --record` ([docs/python.md](docs/python.md#vlacpps-server-protocol)).

Inputs are a directory of raw files: `image<i>.rgb` (u8 HWC), `tokens.i32`,
`state.f32`, `noise.f32`. Design notes, the performance ledger and runtime
switches are in [docs/smolvla.md](docs/smolvla.md).

## License

Apache License 2.0 ([LICENSE](LICENSE)), as vla.cpp. Third-party code and test data it includes, and their licences, are listed in [NOTICE](NOTICE); to cite the software, see [CITATION.cff](CITATION.cff).
