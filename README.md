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

SmolVLA and pi0.5 run end to end on gfx1151 and pass the CPU numeric gate
(cos >= 0.9999, max|delta| <= 3e-2 on the action chunk):

| model | cameras | HIP p50 | vla.cpp CPU | speedup |
|-------|---------|---------|-------------|---------|
| SmolVLA | 1 | 36.2 ms | 267.7 ms | 7.4x |
| SmolVLA | 2 | 48.8 ms | 548.4 ms | 11.2x |
| SmolVLA, int8 expert weights (`VLA_HIP_EXPERT_I8=1`) | 2 | 46.4 ms | 548.4 ms | 11.8x |
| pi0.5 | 2 | 145 ms | 1783 ms | 12.3x |
| pi0.5, int8 expert weights (`VLA_HIP_EXPERT_I8=1`) | 2 | 132 ms | 1783 ms | 13.5x |

SmolVLA replays a HIP graph; pi0.5 launches its kernels eagerly (no graph
path yet). pi0.5 uses the GGUF's 10 denoise steps and 50-action chunk. CPU
times vary by up to ~15% between sessions on this machine.

On the NVIDIA-published pi0.5 shape (10 denoise steps, 10 actions, Thor's
13-token prompt) vla-hip is 134 ms BF16, FlashRT on the same gfx1151 219 ms,
and FlashRT FP8 on Jetson AGX Thor 40.7 ms:
[docs/pi05-comparison.md](docs/pi05-comparison.md).

[VLA-HWBench](https://arxiv.org/html/2610.34717v2) measured LeRobot's PyTorch
on a Ryzen AI Max+ PRO 395, the same chip. On the same work vla-hip runs pi0.5
in 165 ms vs VLA-HWBench's fastest 347 ms (LeRobot torch.compile, 10 actions,
200-token padded prompt). SmolVLA with 3 cameras and LeRobot's 48-token prompt takes
60.8 ms in vla-hip (58.6 ms with the int8 expert), 77.7 ms with torch.compile in
VLA-HWBench's Halo run and 66.4 ms in its best Thor run:
[docs/pi05-comparison.md](docs/pi05-comparison.md#vla-hwbench-lerobot-pytorch-on-the-same-chip),
[docs/smolvla.md](docs/smolvla.md#vs-lerobot-pytorch-on-the-same-chip-vla-hwbench).

BF16 is the default. Int8 expert weights are opt-in for both models: action
error vs CPU is ~1.6× BF16's for pi0.5 and 1.5-1.7× for SmolVLA (both inside
the gate bar), and closed-loop task success (e.g. LIBERO) is not yet
evaluated; see [docs/pi05.md](docs/pi05.md#int8-expert-weights-opt-in-vla_hip_expert_i81)
and [docs/smolvla.md](docs/smolvla.md#kernel-choices).

- SmolVLA per-phase breakdown (vision / prefix / denoise, GPU vs CPU): [docs/smolvla.md](docs/smolvla.md#phase-breakdown)
- pi0.5 ledger: [docs/pi05.md](docs/pi05.md)
- pi0.5 vs FlashRT and NVIDIA (protocol, same-shape table, phase split): [docs/pi05-comparison.md](docs/pi05-comparison.md)
- pi0.5 frame cache (denoise-only calls on the last prefix, opt-in): [docs/pi05.md](docs/pi05.md#frame-cache-prefix-reuse)
- Python binding (`python/vla_hip.py`, `libvla_hip.so`) and FlashRT's asynchronous runners driving vla-hip: [docs/python.md](docs/python.md)
- Measured gfx1151 ceilings and per-op roofline of both models: [docs/roofline.md](docs/roofline.md)

```bash
make HIP_ARCH=gfx1151 -j$(nproc) vla-hip
./vla-hip --gguf smolvla-libero.gguf --inputs tests/data/front --out actions.f32
make HIP_ARCH=gfx1151 test     # kernel checks + gate (needs vla.cpp ref data)
./bench/bench.sh
```

Inputs are a directory of raw files: `image<i>.rgb` (u8 HWC), `tokens.i32`,
`state.f32`, `noise.f32`. Design notes, the performance ledger and runtime
switches are in [docs/smolvla.md](docs/smolvla.md).
