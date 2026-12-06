# arXiv technical report: outline (draft, not for main until publication)

Target: arXiv technical report first (January 2027), released the same day as
the public repository. Then a systems paper for IROS 2027 (deadline
2027-03-01) or RA-L with the IROS option, built on the report with the
missing experiments of section 9.

## Working title

vla-hip: Real-Time Vision-Language-Action Inference on an AMD APU with
Hand-Written HIP Kernels and Reference-Gated Numerics

(Alternatives: "Eleven VLA Policies on One Laptop-Class AMD APU"; "Closing
the AMD Gap for Robot Foundation-Model Inference".)

## One-paragraph pitch

Robot foundation policies (VLAs) are deployed on small, power-limited
computers next to the robot, and their latency decides the control rate.
Optimized VLA inference exists for NVIDIA (TensorRT, FlashRT) and for CPUs
(vla.cpp, Embodied.cpp), but on AMD hardware only generic compilation exists:
VLA-HWBench (arXiv 2610.34717) measures on the same Ryzen AI Max+ 395 class
and finds no fused kernels or low-bit paths there, and the vision stage
missing the matrix units. vla-hip is a single HIP engine that runs eleven
VLA and world-action models on gfx1151 (Strix Halo). Each model is gated
against an independent CPU reference (action cosine >= 0.9999), every
release is checked bit for bit against the last one, and every model is run
in simulated closed loops, where its success matches the reference engine's.
It is 8 to 25x faster than the CPU references, 2 to 3.9x faster than
vla.cpp's own ROCm backend, keeps the CPU almost idle, and runs SmolVLA,
GR00T N1.7 and pi0.5 at 7.5 to 21 Hz.

## Contributions (as the paper will claim them)

1. A HIP inference engine covering eleven models across four action
   generators (flow-matching action experts, DiTs over LM K/V, a one-pass
   ACT decoder and bridge-attention head, a world-action model with video
   diffusion), on one shared set of kernels: packed BF16 GEMMs on WMMA for
   short sequences, fused attention, adaRMS / modulation folded into
   epilogues, HIP graph capture of the whole denoise loop, resident prefix
   KV, and opt-in W8A16 for the action expert.
2. A correctness methodology for robot-critical inference: a numeric gate
   per model against an independent reference (vla.cpp CPU, Embodied.cpp
   CPU, or the checkpoint's PyTorch), graph == eager bitwise, bit-for-bit
   release regression (228 outputs), and a noise-floor test that compares
   engine differences with the spread of the policy's own sampling noise.
3. Measurements on one APU: per-phase latency and rooflines of every model,
   against CPU engines and vla.cpp's ROCm backend, and an analysis of where
   the time goes after optimization (vision vs prefix vs denoise; the
   memory-bound denoise; GEMM row cliffs such as XR1's 256-row case and
   X-VLA's int8 slowdown at 262 rows).
4. Closed-loop evidence that speed does not cost success: LIBERO (four
   suites, 200 episodes each, vla-hip next to the reference engine in the
   same harness) for eight VLA models and LIBERO-10 for LingBot-VA, RoboCasa for XR1,
   RoboTwin 2.0 for LingBot-VLA-V2, a MuJoCo Unitree G1 for GEAR-SONIC; and
   LIBERO against the wall clock, where the faster engine reaches the goal
   1.5 to 3.2x sooner.

## Sections and their sources

1. Introduction: deployment problem, the AMD gap (VLA-HWBench), summary of
   results (README tables), contributions.
2. Background and related work: VLA families and their action generators;
   inference runtimes (TensorRT, FlashRT and its ROCm port, vla.cpp,
   Embodied.cpp, LeRobot compile); benchmarks (VLA-HWBench); NPU work
   (SmolVLA on XDNA 2, arXiv 2612.04387); AMD APU characteristics (unified
   LPDDR5X, 40 CUs, WMMA, MALL).
3. Platform and workload characterization: gfx1151 ceilings
   (docs/roofline.md, measured), the shapes of one VLA call (prefix once,
   short denoise steps), why small-row GEMMs dominate.
4. Engine design (docs/smolvla.md, docs/pi05.md, docs/roofline.md, model
   ledgers): residency, weight packing, GEMM tiling for 10 to 300 rows,
   attention variants (prefix, joint expert attention, cross-attention to LM
   K/V), fused epilogues, HIP graphs, int8 expert weights, per-model
   specifics in a table (vision tower, LM, action head, steps, chunk).
5. Correctness methodology (AGENTS.md, tests/, docs/*#gate, bench/noise_floor.py):
   gates, bars and why they sit there (bf16 vs fp32 policy spread), graph ==
   eager, bitwise regression, noise floor on recorded requests.
6. Evaluation: latency (README table; docs/perf/history.csv session
   v0.4.0-rc1-22-gef16d78), phase split, rooflines, CPU use, energy if
   measured; comparison with vla.cpp CPU and ROCm, Embodied.cpp CPU,
   PyTorch on CPU, FlashRT HIP on this machine and Thor numbers
   (docs/perf/external.csv).
7. Closed loop: LIBERO tables (README; docs/roofline.md#libero-closed-loop;
   docs/xvla.md; docs/xr0.md), RoboCasa (docs/xr1.md), RoboTwin
   (docs/lingbot-vla2.md, docs/robotwin.md), G1 (docs/gr00t-sonic.md),
   LIBERO against the clock (docs/python.md#side-by-side-libero-videos).
8. Lessons: what made the biggest difference per model (from the ledgers'
   step tables), what did not help (int8 at large row counts), what the APU
   needs (memory bandwidth for denoise, matrix throughput for vision).
9. Limitations and future work: one ISA; CDNA ports; simulated robots only;
   OIDN colour-only denoising in RoboTwin; RoboTwin one task.

## Figures and tables (planned)

- Fig. 1: policy rate of three models on vla.cpp CPU vs vla-hip, with a
  frame of the LIBERO side-by-side video (docs/img/libero10_grid_t3.webp).
- Fig. 2: engine architecture (docs/architecture canvas).
- Fig. 3: per-model phase split, stacked bars (history.csv phase rows).
- Fig. 4: rooflines (docs/img/*_roofline.svg).
- Table 1: the eleven models (structure, weights, reference, gate).
- Table 2: end-to-end latency and speedups (README table, refreshed from the
  v0.4.0 session).
- Table 3: gate results and noise floors.
- Table 4: closed-loop success, vla-hip BF16 / int8 vs reference engine vs
  published.

## Experiments still needed (section 9 of the plan)

1. PyTorch on ROCm with torch.compile on this machine for at least pi0.5,
   GR00T N1.7 and SmolVLA (the baseline reviewers will ask for; VLA-HWBench
   gives numbers on the same platform to cross-check).
2. Ablations on two or three models: HIP graph off, fusion off, int8 off,
   WMMA attention off; each from existing switches (docs/smolvla.md#runtime-switches)
   where possible.
3. Energy per inference (package power while predicting), CPU vs GPU.
4. Cross-platform context: Jetson AGX Thor numbers from published sources
   (FlashRT, VLA-HWBench) in docs/perf/external.csv.
5. Optional, needed for CoRL rather than IROS: one real-robot run.

## Timeline

- Week 1-2 (Dec 2026): experiments 1-3; figure data.
- Week 3-4: writing; internal review.
- January 2027: arXiv and public repository on the same day.
- By 2027-03-01: IROS / RA-L version with the full evaluation.

## Policies to check before submitting

- Each venue's anonymity rules for preprints and code links.
- Each venue's policy on LLM-assisted writing and code (RSS 2027's call
  states one); describe the tooling honestly in the paper.
