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

Scaffold only. Build, kernels, and first SmolVLA forward are next.
