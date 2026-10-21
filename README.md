# vla-hip.c

HIP inference engine for **Vision-Language-Action (VLA)** policies on **AMD GPUs**.
Same family as [h3-hip.c](https://github.com/alexhegit/h3-hip.c) and
[FoundationStereo-hip.c](https://github.com/alexhegit/FoundationStereo-hip.c):
one tree, ROCm-only, no ggml multi-backend.

Correctness oracle and GGUF packaging stay with
[VinRobotics/vla.cpp](https://github.com/VinRobotics/vla.cpp). This repo owns the
AMD path: residency, short-sequence GEMM/attention, and fused denoise steps.

## Target (v0)

| Item | Choice |
|------|--------|
| First model | SmolVLA (SigLIP + small LM + flow-matching) |
| GPU ISAs | `gfx1151` (Strix Halo), then CDNA as needed |
| Weights | vla.cpp / `vrfai` GGUF as input |
| Gate | action cosine / `max\|delta\|` vs `vla-cli` CPU |

WAM (world-action models) is a second graph family; do not share kernels with VLA.

## Status

SmolVLA runs end to end on gfx1151 and passes the CPU numeric gate
(cos >= 0.9999, max|delta| <= 3e-2 on the action chunk):

| cameras | HIP (graph, p50) | vla.cpp CPU (mean) | speedup |
|---------|------------------|--------------------|---------|
| 1 | 45.7 ms | 315.7 ms | 6.9x |
| 2 | 62.9 ms | 552.7 ms | 8.8x |

CPU times vary by up to ~15% between sessions on this machine. Over the
measured range the speedup is 5.8-6.9x for 1 camera and 8.0-8.9x for 2.

Per-phase breakdown (vision / prefix / denoise, GPU vs CPU): [docs/smolvla.md](docs/smolvla.md#phase-breakdown).

```bash
make HIP_ARCH=gfx1151 -j$(nproc) vla-hip
./vla-hip --gguf smolvla-libero.gguf --inputs tests/data/front --out actions.f32
make HIP_ARCH=gfx1151 test     # kernel checks + gate (needs vla.cpp ref data)
./bench/bench.sh
```

Inputs are a directory of raw files: `image<i>.rgb` (u8 HWC), `tokens.i32`,
`state.f32`, `noise.f32`. Design notes, the performance ledger and runtime
switches are in [docs/smolvla.md](docs/smolvla.md).
