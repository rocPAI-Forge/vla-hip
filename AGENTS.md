# AGENTS.md — vla-hip.c

HIP inference engine for Vision-Language-Action policies on AMD GPUs.
Sibling of h3-hip.c and FoundationStereo-hip.c: one tree, ROCm-only.

Correctness oracle and GGUF packaging live in
[VinRobotics/vla.cpp](https://github.com/VinRobotics/vla.cpp). Do not vendor
ggml or chase a multi-backend runtime here.

## Scope

- **Models:** SmolVLA, pi0.5 (`pi05` GGUF arch), GR00T N1.7 (`gr00t_n1_7`,
  `vrfai/gr00tn1d7-libero-gguf`; oracle `src/models/gr00tn1d7.cpp`) and
  VLA-JEPA (`vla_jepa`, `vrfai/vla-jepa-libero`; oracle
  `src/models/vla_jepa.cpp`; runs on GR00T N1.7's path in `src/gr00t.c`). Same
  `vla_hip_*` API; `engine.c` dispatches on `general.architecture`.
- **GPU ISAs:** `gfx1151` (Strix Halo) first; CDNA (`gfx90a` / `gfx942`) when needed.
- **Weights:** consume vla.cpp / `vrfai` GGUF; do not invent a parallel format.
- **Numeric gate:** action cosine and `max|delta|` against `vla-cli` CPU on the
  same image, text, state, and seed.
- **WAM:** second graph family later. Do not share kernels with VLA.

## Build

`HIP_ARCH` is required on every build except `make clean` (same rule as
h3-hip.c):

```bash
make HIP_ARCH=gfx1151 -j$(nproc)
make HIP_ARCH=gfx1151 test   # kernel unit checks + numeric gate vs vla.cpp CPU
make clean
```

Any numeric change must keep `tests/run_gate.sh` (SmolVLA: BF16 and int8
expert, graph == eager bitwise, cos / max|delta| vs `ref.f32`),
`tests/run_gate_pi05.sh` (pi05: 8 input sets, BF16 and int8 expert, gripper
compared by sign; see `docs/pi05.md#gate`), `tests/run_gate_gr00t.sh`
(GR00T N1.7: 8 input sets, BF16 and int8 DiT, arm dims on all 40 steps,
gripper by sign, graph == eager bitwise) and `tests/run_gate_vlajepa.sh`
(VLA-JEPA: 8 input sets, BF16 and int8 DiT, arm dims on all 7 steps, gripper
by side of 0.5, graph == eager bitwise) passing. Performance ledgers:
`docs/smolvla.md`, `docs/pi05.md`, GR00T N1.7 and VLA-JEPA in
`docs/roofline.md`.

A change claimed bitwise must give the same 52 outputs as the build before it
(`tests/bitwise.sh OUT REF`). One that is not also needs the noise-floor check
on recorded LIBERO requests (`bench/noise_floor.py`): new as far from vla.cpp
as old, and as far from old as from vla.cpp. Latencies for the ledgers come
from `bench/ab.sh` (alternating A/B, 15 s idle, median of 3) on a quiet
machine: `-w SECS` waits for other `/dev/kfd` users to leave; stop CPU-heavy
jobs such as vla.cpp's CPU engine by hand, since they share the memory
bandwidth.

After changing arch, always `make clean` before rebuilding.

## Layout (planned)

| Path | Role |
|------|------|
| `kernels/` | HIP device kernels (GEMM helpers, short SDPA, fused denoise) |
| `src/` | host load / predict / CLI |
| `tests/` | numeric gates vs vla.cpp CPU, bitwise check against another build |
| `python/` | ctypes binding over `libvla_hip.so`, pi0.5 tokenizer, FlashRT runtime adapter, vla.cpp `vla-server` protocol server |
| `docs/` | performance ledgers and design notes |
| `bench/` | reproduce scripts (latency A/B, roofline, LIBERO closed loop, noise floor on recorded requests) |

## Key constraints

- Small-batch VLA: prefix once, then many short denoise steps. Keep prefix KV
  resident; do not round-trip activations to the host between steps.
- RDNA (`gfx1151`) uses wave32 / rocWMMA; CDNA uses wave64 / MFMA. Select at
  compile time via `HIP_ARCH`.
- Action outputs are robot-critical. Prefer matching the vla.cpp CPU reference
  within the project's fidelity bar over speculative speed-ups.
- Default path is BF16. Opt-in `VLA_HIP_EXPERT_I8=1` is W8A16 on the
  action-expert GEMM weights only (pi0.5, SmolVLA, the DiTs of GR00T N1.7 and
  VLA-JEPA; activations stay BF16); see `docs/pi05.md`, `docs/smolvla.md`,
  `docs/roofline.md`. That is not FoldQuant or BitVLA.
- FoldQuant integer sites and BitVLA ternary kernels remain out of scope for
  v0.

## Reference

- Local oracle tree: `/home/amd/Repo/vla.cpp`
- Published GGUFs: https://huggingface.co/vrfai
- HIP style reference: `/home/amd/Repo/h3-hip.c`
